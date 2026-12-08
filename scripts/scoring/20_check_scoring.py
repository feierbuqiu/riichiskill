"""CORE-2 第二部分：对 2009–2024 年全部和了（hora 表）用 riichiskill.scoring.points 重算点数变动，与表里的 delta0..3 逐条比较。

同时核对“这手牌的点数”（hora.points）与 win_points 的结果，以及 limit_level 与重算出的基本点档位是否一致。
有差异就分类（自摸/荣和、有无包牌、第几个和了者、役满倍数、有无本场与供托），每类记数量并留前几个例子。
输入只用 hora 表里的列；双响的第二个和了者（seq ≥ 1）不拿本场与供托，按规则传 0、0。
用法：python -I -B 20_check_scoring.py --catalog <目录> --out-dir <结果目录> [--years 2009-2024] [--procs 6]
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

from riichiskill.scoring.points import base_points, score_win, win_points, yakuman_multiple

COLS = ["game_id", "kyoku", "seq", "dealer", "honba", "sticks", "winner", "loser", "is_tsumo", "pao", "fu", "points",
        "limit_level", "han", "yakuman_ids", "delta0", "delta1", "delta2", "delta3"]
BATCH = 200_000
MAX_EXAMPLES = 4


def tier_of(base: int) -> int:
    """基本点对应的 limit_level：0 无，1 满贯，2 跳满，3 倍满，4 三倍满，5 役满。"""
    if base >= 8000:
        return 5
    if base >= 6000:
        return 4
    if base >= 4000:
        return 3
    if base >= 3000:
        return 2
    if base >= 2000:
        return 1
    return 0


def check_year(job):
    year, catalog = job
    t0 = time.time()
    pf = pq.ParquetFile(os.path.join(catalog, "hora", f"{year}.parquet"))
    n = n_bad_delta = n_bad_points = n_bad_tier = 0
    classes: Counter = Counter()
    examples: dict = defaultdict(list)
    evidence: Counter = Counter()
    for batch in pf.iter_batches(batch_size=BATCH, columns=COLS):
        cols = [batch.column(i).to_pylist() for i in range(len(COLS))]
        for (gid, kyoku, seq, dealer, honba, sticks, winner, loser, is_tsumo, pao, fu, points, limit_level, han,
             yk_ids, d0, d1, d2, d3) in zip(*cols):
            n += 1
            ym = yakuman_multiple(yk_ids) if yk_ids else 0
            if ym == 0 and han >= 13:
                ym_kind = "kazoe"
            else:
                ym_kind = "yakuman" if ym else "normal"
            if seq == 0:
                h, s = honba, sticks
            else:
                h, s = 0, 0           # 双响的第二个和了者：不拿本场和供托
            calc = score_win(han=han, fu=fu, yakuman=ym, winner=winner, dealer=dealer, is_tsumo=is_tsumo, loser=loser,
                             honba=h, sticks=s, pao=pao)
            actual = (d0, d1, d2, d3)
            pts_calc = win_points(han=han, fu=fu, yakuman=ym, winner=winner, dealer=dealer, is_tsumo=is_tsumo)
            tier_calc = tier_of(base_points(han, fu, ym))
            bad_d = calc != actual
            bad_p = pts_calc != points
            bad_t = tier_calc != limit_level
            # 规则证据：核对通过的条数
            b = fu * (1 << (han + 2)) if 1 <= han <= 4 and ym == 0 else 0
            if 1900 <= b < 2000:
                evidence[("no_kiriage_base_1920_(30fu4han,60fu3han)", f"han{han}_fu{fu}", "rows")] += 1
                evidence[("no_kiriage_base_1920_(30fu4han,60fu3han)", f"han{han}_fu{fu}", "match")] += (not bad_d)
            if han >= 11 and ym == 0:
                evidence[("kazoe_and_high_han", f"han{min(han, 13)}", "rows")] += 1
                evidence[("kazoe_and_high_han", f"han{min(han, 13)}", "match")] += (not bad_d)
            if ym:
                evidence[("yakuman_multiple", f"x{ym}_ids{len(set(yk_ids))}", "rows")] += 1
                evidence[("yakuman_multiple", f"x{ym}_ids{len(set(yk_ids))}", "match")] += (not bad_d)
            if seq > 0:
                evidence[("double_ron_second_winner", "no_honba_no_sticks", "rows")] += 1
                evidence[("double_ron_second_winner", "no_honba_no_sticks", "match")] += (not bad_d)
            if pao is not None:
                key = ("tsumo" if is_tsumo else "ron") + ("_dealer_wins" if winner == dealer else "_child_wins") \
                      + ("_honba" if honba > 0 else "_nohonba")
                evidence[("pao", key, "rows")] += 1
                evidence[("pao", key, "match")] += (not bad_d)
            if bad_d or bad_p or bad_t:
                n_bad_delta += bad_d
                n_bad_points += bad_p
                n_bad_tier += bad_t
                key = ("tsumo" if is_tsumo else "ron", "pao" if pao is not None else "nopao", f"seq{min(seq, 1)}",
                       ym_kind, "honba" if honba > 0 else "nohonba", "sticks" if sticks > 0 else "nosticks",
                       "delta_diff" if bad_d else "delta_ok", "points_diff" if bad_p else "points_ok",
                       "tier_diff" if bad_t else "tier_ok")
                classes[key] += 1
                if len(examples[key]) < MAX_EXAMPLES:
                    examples[key].append({
                        "game_id": gid, "kyoku": kyoku, "seq": seq, "dealer": dealer, "honba": honba, "sticks": sticks,
                        "winner": winner, "loser": loser, "is_tsumo": is_tsumo, "pao": pao, "fu": fu, "han": han,
                        "yakuman_ids": list(yk_ids), "limit_level": limit_level, "points": points, "pts_calc": pts_calc,
                        "actual_delta": list(actual), "calc_delta": list(calc)})
    return {"year": year, "rows": n, "bad_delta": n_bad_delta, "bad_points": n_bad_points, "bad_tier": n_bad_tier,
            "classes": [[list(k), v] for k, v in classes.items()],
            "examples": [[list(k), v] for k, v in examples.items()],
            "evidence": [[list(k), v] for k, v in evidence.items()], "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--years", default="2009-2024")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    years = [y for y in range(lo, hi + 1) if 2009 <= y <= 2024]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"scoring check start {time.strftime('%Y-%m-%d %H:%M:%S')} years={years[0]}-{years[-1]}", flush=True)
    results = []
    with mp.Pool(min(a.procs, 6)) as pool:
        for r in pool.imap_unordered(check_year, [(y, a.catalog) for y in reversed(years)]):
            results.append(r)
            print(f"[{r['year']}] rows={r['rows']} bad_delta={r['bad_delta']} bad_points={r['bad_points']} "
                  f"bad_tier={r['bad_tier']} ({r['seconds']}s)", flush=True)
    results.sort(key=lambda r: r["year"])
    with open(os.path.join(a.out_dir, "scoring_by_year.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "hora_rows", "delta_mismatch", "points_mismatch", "limit_level_mismatch"])
        for r in results:
            w.writerow([r["year"], r["rows"], r["bad_delta"], r["bad_points"], r["bad_tier"]])
        w.writerow(["total", sum(r["rows"] for r in results), sum(r["bad_delta"] for r in results),
                    sum(r["bad_points"] for r in results), sum(r["bad_tier"] for r in results)])
    classes: Counter = Counter()
    examples: dict = {}
    evidence: Counter = Counter()
    for r in results:
        for k, v in r["classes"]:
            classes[tuple(k)] += v
        for k, ex in r["examples"]:
            examples.setdefault(tuple(k), []).extend(ex)
        for k, v in r["evidence"]:
            evidence[tuple(k)] += v
    with open(os.path.join(a.out_dir, "scoring_mismatch_classes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tsumo_or_ron", "pao", "seq", "yakuman_kind", "honba", "sticks", "delta", "points", "tier", "count",
                    "example_game_id", "example_kyoku"])
        for k, v in sorted(classes.items(), key=lambda kv: -kv[1]):
            ex = examples[k][0]
            w.writerow([*k, v, ex["game_id"], ex["kyoku"]])
    with open(os.path.join(a.out_dir, "scoring_mismatch_examples.json"), "w", encoding="utf-8") as f:
        json.dump([{"class": list(k), "count": classes[k], "examples": examples[k][:MAX_EXAMPLES]}
                   for k in sorted(classes, key=lambda k: -classes[k])], f, ensure_ascii=False, indent=1)
    topics = sorted({(k[0], k[1]) for k in evidence})
    with open(os.path.join(a.out_dir, "scoring_rule_evidence.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["topic", "key", "rows", "matched"])
        for t, key in topics:
            w.writerow([t, key, evidence[(t, key, "rows")], evidence[(t, key, "match")]])
    tot = sum(r["rows"] for r in results)
    print(f"TOTAL rows={tot} delta_mismatch={sum(r['bad_delta'] for r in results)} "
          f"points_mismatch={sum(r['bad_points'] for r in results)} tier_mismatch={sum(r['bad_tier'] for r in results)} "
          f"classes={len(classes)}  elapsed={time.time() - t0:.1f}s", flush=True)
    for k, v in sorted(classes.items(), key=lambda kv: -kv[1])[:25]:
        print("  class", k, v, examples[k][0]["game_id"], examples[k][0]["kyoku"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
