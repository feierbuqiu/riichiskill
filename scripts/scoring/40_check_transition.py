"""CORE-2 第四部分：小局转移函数的全量核对（2009–2024 年全部对局）。

对小局表里每一局：用“这一局的起始状态 + 这一局的实际结果”经 riichiskill.scoring.transition.next_kyoku 推出下一局的起始状态，
与小局表里下一局的起始状态逐字段比较（局数、本场、供托、亲家、四家点数）；对每个对局的最后一局，推出的“对局结束”及终局点数、名次
与 games 表的 pts0..3、rank0..3 逐一比较；倒数第二局之前推出“对局结束”也算不符。
有差异就分类，每类记数量并留前几个例子。同时统计各条规则分支被用到的次数（规则证据）。
用法：python -I -B 40_check_transition.py --catalog <目录> --out-dir <结果目录> [--years 2009-2024] [--procs 6]
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from dataclasses import replace

from riichiskill.scoring.transition import (TENHOU, GameEnd, KyokuResult, KyokuState, Rules, next_kyoku, ranks_of,
                                            rules_for_game)

COLS = ["game_id", "kyoku", "rule_type", "round_no", "honba", "sticks", "dealer", "pts0", "pts1", "pts2", "pts3",
        "result_kind", "winner_mask", "delta0", "delta1", "delta2", "delta3", "tenpai_mask", "riichi_seats"]
BATCH = 200_000
MAX_EXAMPLES = 3
FIELDS = ("round_no", "honba", "sticks", "dealer", "points")


def bucket(r: int) -> str:
    return "东" if r < 4 else ("南1-3" if r < 7 else ("南4" if r == 7 else ("西1-3" if r < 11 else "西4")))


def process_game(rows, games, rules_fn, st):
    """rows: 一个对局的小局表行（元组，顺序同 COLS）。st: 统计字典。rules_fn(对局编号) 给出这个对局适用的规则。"""
    gid = rows[0][0]
    rules = rules_fn(gid)
    n = len(rows)
    st["games"] += 1
    st["hands"] += n
    g = games.get(gid)
    for i, r in enumerate(rows):
        (_, _k, rt, rno, honba, sticks, dealer, p0, p1, p2, p3, kind, wmask, d0, d1, d2, d3, tmask, riichi) = r
        state = KyokuState(rno, honba, sticks, dealer, (p0, p1, p2, p3))
        winners = tuple(s for s in range(4) if (wmask >> s) & 1)
        res = KyokuResult(kind=kind, delta=(d0, d1, d2, d3), riichi=tuple(riichi), winners=winners,
                          dealer_tenpai=bool((tmask >> dealer) & 1))
        out = next_kyoku(state, res, rules)
        scope = "main" if rt == 169 else "other"
        last = i == n - 1
        b = bucket(rno)
        if not last:
            nx = rows[i + 1]
            exp = KyokuState(nx[3], nx[4], nx[5], nx[6], (nx[7], nx[8], nx[9], nx[10]))
            if isinstance(out, GameEnd):
                key = ("提前结束(推出结束但实际继续)", kind, b, out.reason)
                st["bad"][key] += 1
                st["bad_scope"][(scope, key)] += 1
                st["bad_ym"][(key, gid[:6])] += 1
                if len(st["ex"][key]) < MAX_EXAMPLES:
                    st["ex"][key].append({"game_id": gid, "kyoku": i, "state": state.__dict__, "result": {"kind": kind, "winners": winners, "delta": [d0, d1, d2, d3], "riichi": list(riichi), "dealer_tenpai": res.dealer_tenpai},
                                          "predicted": f"end:{out.reason}", "actual": exp.__dict__})
            else:
                diff = tuple(f for f in FIELDS if getattr(out, f) != getattr(exp, f))
                st["ok_next" if not diff else "bad_next_n"] += 1
                if diff:
                    key = ("下一局起始状态不符", kind, b, ",".join(diff))
                    st["bad"][key] += 1
                    st["bad_scope"][(scope, key)] += 1
                    st["bad_ym"][(key, gid[:6])] += 1
                    if len(st["ex"][key]) < MAX_EXAMPLES:
                        st["ex"][key].append({"game_id": gid, "kyoku": i, "state": state.__dict__, "result": {"kind": kind, "winners": winners, "delta": [d0, d1, d2, d3], "riichi": list(riichi), "dealer_tenpai": res.dealer_tenpai},
                                              "predicted": out.__dict__, "actual": exp.__dict__})
            st["branch"][(b, kind, "continue", "same_round" if exp.round_no == rno else "next_round")] += 1
        else:
            if g is None:
                st["bad"][("games 表里没有这个对局", kind, b, "")] += 1
                continue
            fin_pts, fin_ranks = g
            if isinstance(out, GameEnd):
                st["end_reason"][(b, kind, out.reason)] += 1
                d = []
                if tuple(out.points) != fin_pts:
                    d.append("终局点数")
                if tuple(out.ranks) != fin_ranks:
                    d.append("名次")
                if d:
                    key = ("终局点数或名次不符", kind, b, ",".join(d))
                    st["bad"][key] += 1
                    st["bad_scope"][(scope, key)] += 1
                    st["bad_ym"][(key, gid[:6])] += 1
                    if len(st["ex"][key]) < MAX_EXAMPLES:
                        st["ex"][key].append({"game_id": gid, "kyoku": i, "state": state.__dict__, "result": {"kind": kind, "winners": winners, "delta": [d0, d1, d2, d3], "riichi": list(riichi)},
                                              "predicted": {"points": list(out.points), "ranks": list(out.ranks), "reason": out.reason},
                                              "actual": {"points": list(fin_pts), "ranks": list(fin_ranks)}})
                else:
                    st["ok_end"] += 1
            else:
                key = ("推出继续但实际已结束", kind, b, "")
                st["bad"][key] += 1
                st["bad_scope"][(scope, key)] += 1
                st["bad_ym"][(key, gid[:6])] += 1
                if len(st["ex"][key]) < MAX_EXAMPLES:
                    st["ex"][key].append({"game_id": gid, "kyoku": i, "state": state.__dict__, "result": {"kind": kind, "winners": winners, "delta": [d0, d1, d2, d3], "riichi": list(riichi), "dealer_tenpai": res.dealer_tenpai},
                                          "predicted": out.__dict__, "actual": {"points": list(fin_pts), "ranks": list(fin_ranks)}})
        # 规则证据：边界情形
        pts_after = [p0 + d0, p1 + d1, p2 + d2, p3 + d3]
        for s in riichi:
            pts_after[s] -= 1000
        mn = min(pts_after)
        top = max(pts_after)
        exact_end = last
        if mn == 0:
            st["ev"][("飞的边界：有人恰好 0 点", "对局结束" if exact_end else "对局继续")] += 1
        if mn < 0:
            st["ev"][("飞：有人低于 0 点", "对局结束" if exact_end else "对局继续")] += 1
        left_sticks = (0 if kind == "agari" else sticks + len(riichi))
        if rno == 7 and left_sticks > 0 and top < 30000 <= top + 1000 * left_sticks and mn >= 0:
            cont = (dealer in winners) if kind == "agari" else (bool((tmask >> dealer) & 1) if kind in ("exhaust", "nm") else True)
            if not cont:
                st["ev"][("南四局亲家下庄：一位没到 30000 但加上剩余供托到了", "对局结束" if exact_end else "对局继续")] += 1


def parse_overrides(spec: str) -> dict:
    """“字段=值,字段=值”（值为 true、false 或整数）→ 覆盖 Rules 字段的字典；空串表示不覆盖。只用于对照实验。"""
    kw = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        k, v = part.split("=")
        kw[k.strip()] = (v.strip().lower() == "true") if v.strip().lower() in ("true", "false") else int(v)
    Rules(**kw)          # 字段名校验
    return kw


def make_rules_fn(spec: str, era: bool):
    """每个对局取规则：era 为真时按开局时间取早期规则，否则一律用现行规则；再叠加命令行覆盖项。"""
    ov = parse_overrides(spec)
    cache: dict = {}

    def fn(gid: str) -> Rules:
        base = rules_for_game(gid) if era else TENHOU
        r = cache.get(base)
        if r is None:
            r = cache[base] = replace(base, **ov) if ov else base
        return r
    return fn


def check_year(job):
    year, catalog, rules_spec, era = job
    t0 = time.time()
    games = {}
    gt = pq.read_table(os.path.join(catalog, "games", f"{year}.parquet"),
                       columns=["game_id", "pts0", "pts1", "pts2", "pts3", "rank0", "rank1", "rank2", "rank3"])
    ids = gt.column("game_id").to_pylist()
    pts = [gt.column(f"pts{i}").to_pylist() for i in range(4)]
    rks = [gt.column(f"rank{i}").to_pylist() for i in range(4)]
    for j, gid in enumerate(ids):
        games[gid] = ((pts[0][j], pts[1][j], pts[2][j], pts[3][j]), (rks[0][j], rks[1][j], rks[2][j], rks[3][j]))
    del gt, ids, pts, rks
    st = {"games": 0, "hands": 0, "ok_next": 0, "bad_next_n": 0, "ok_end": 0, "bad": Counter(), "bad_scope": Counter(), "bad_ym": Counter(),
          "ex": defaultdict(list), "branch": Counter(), "end_reason": Counter(), "ev": Counter()}
    rules_fn = make_rules_fn(rules_spec, era)
    pf = pq.ParquetFile(os.path.join(catalog, "kyoku", f"{year}.parquet"))
    cur_gid, cur_rows, seen = None, [], set()
    for batch in pf.iter_batches(batch_size=BATCH, columns=COLS):
        cols = [batch.column(i).to_pylist() for i in range(len(COLS))]
        for row in zip(*cols):
            if row[0] != cur_gid:
                if cur_rows:
                    process_game(cur_rows, games, rules_fn, st)
                    seen.add(cur_gid)
                if row[0] in seen:
                    st["bad"][("对局的小局行不连续", "", "", "")] += 1
                cur_gid, cur_rows = row[0], []
            cur_rows.append(row)
    if cur_rows:
        process_game(cur_rows, games, rules_fn, st)
    st["year"] = year
    st["seconds"] = round(time.time() - t0, 1)
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--years", default="2009-2024")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tag", default="transition")
    ap.add_argument("--rules", default="", help="覆盖 Rules 字段，例如 west_end_on_any_hand=true,target=30000；只用于对照实验")
    ap.add_argument("--no-era", action="store_true", help="所有对局都用现行规则（不按开局时间取早期规则）")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    years = [y for y in range(lo, hi + 1) if 2009 <= y <= 2024]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"transition check start {time.strftime('%Y-%m-%d %H:%M:%S')} years={years[0]}-{years[-1]}", flush=True)
    results = []
    with mp.Pool(min(a.procs, 6)) as pool:
        for r in pool.imap_unordered(check_year, [(y, a.catalog, a.rules, not a.no_era) for y in reversed(years)]):
            results.append(r)
            print(f"[{r['year']}] games={r['games']} hands={r['hands']} ok_next={r['ok_next']} ok_end={r['ok_end']} "
                  f"bad={sum(r['bad'].values())} ({r['seconds']}s)", flush=True)
    results.sort(key=lambda r: r["year"])
    tot = Counter()
    bad: Counter = Counter()
    bad_scope: Counter = Counter()
    bad_ym: Counter = Counter()
    ex: dict = {}
    branch: Counter = Counter()
    end_reason: Counter = Counter()
    ev: Counter = Counter()
    for r in results:
        for k in ("games", "hands", "ok_next", "ok_end"):
            tot[k] += r[k]
        bad.update(r["bad"])
        bad_scope.update(r["bad_scope"])
        bad_ym.update(r["bad_ym"])
        branch.update(r["branch"])
        end_reason.update(r["end_reason"])
        ev.update(r["ev"])
        for k, v in r["ex"].items():
            ex.setdefault(k, []).extend(v)
    with open(os.path.join(a.out_dir, f"{a.tag}_by_year.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "games", "hands", "next_state_ok", "game_end_ok", "violations"])
        for r in results:
            w.writerow([r["year"], r["games"], r["hands"], r["ok_next"], r["ok_end"], sum(r["bad"].values())])
        w.writerow(["total", tot["games"], tot["hands"], tot["ok_next"], tot["ok_end"], sum(bad.values())])
    with open(os.path.join(a.out_dir, f"{a.tag}_mismatch_classes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["类型", "结果种类", "局数段", "细节", "数量", "其中规则类型 169", "其中其他规则类型", "例子对局编号", "例子小局序号"])
        for k, v in sorted(bad.items(), key=lambda kv: -kv[1]):
            e = ex.get(k, [{}])[0] if k in ex else {}
            w.writerow([*k, v, bad_scope.get(("main", k), 0), bad_scope.get(("other", k), 0), e.get("game_id", ""), e.get("kyoku", "")])
    with open(os.path.join(a.out_dir, f"{a.tag}_mismatch_by_month.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["类型", "结果种类", "局数段", "细节", "年月", "数量"])
        for (k, ym), v in sorted(bad_ym.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            w.writerow([*k, ym, v])
    with open(os.path.join(a.out_dir, f"{a.tag}_mismatch_examples.json"), "w", encoding="utf-8") as f:
        json.dump([{"class": list(k), "count": bad[k], "examples": ex.get(k, [])} for k in sorted(bad, key=lambda k: -bad[k])],
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out_dir, f"{a.tag}_branches.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["局数段", "结果种类", "去向", "数量"])
        for (b, kind, how, nxt), v in sorted(branch.items()):
            w.writerow([b, kind, f"{how}:{nxt}", v])
        for (b, kind, reason), v in sorted(end_reason.items()):
            w.writerow([b, kind, f"对局结束:{reason}", v])
    with open(os.path.join(a.out_dir, f"{a.tag}_boundary_evidence.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["情形", "实际", "数量"])
        for (name, how), v in sorted(ev.items()):
            w.writerow([name, how, v])
    print(f"TOTAL games={tot['games']} hands={tot['hands']} next_state_ok={tot['ok_next']} game_end_ok={tot['ok_end']} "
          f"violations={sum(bad.values())} classes={len(bad)} elapsed={time.time() - t0:.1f}s", flush=True)
    for k, v in sorted(bad.items(), key=lambda kv: -kv[1])[:30]:
        e = ex.get(k, [{}])[0]
        print("  class", k, v, e.get("game_id", ""), e.get("kyoku", ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
