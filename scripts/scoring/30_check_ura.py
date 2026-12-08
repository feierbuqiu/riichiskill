"""CORE-2 第三部分的整体核对：只依赖目录库（hora 表）。

一、全量：对 2009–2024 年全部立直和了，实际的里宝番数 han_ura 应当等于“用表里的里宝指示牌和手牌（门内的牌加副露，赤五按五算）
    按 riichiskill.scoring.ura.ura_han_of 数出来的番数”。报告不一致的数量。役满手牌不列役，han_ura 记为 0，单列不比较。
    同时核对里宝指示牌的枚数等于宝牌指示牌的枚数；非立直的和了不带里宝指示牌。
二、抽样（每 SAMPLE_EVERY 个和了取一个，双响按整手牌取）：把这手牌当作“里宝还没翻”，用 enumerate_ura（未见牌计数粗略地取
    136 枚里扣掉和了者自己的 14 枚和已翻的宝牌指示牌）枚举，核对：概率之和为 1；实际发生的里宝番数在枚举结果里；
    该结果对应的四家点数变动等于牌谱里的 delta（双响时是两个和了者的合计）。
用法：python -I -B 30_check_ura.py --catalog <目录> --out-dir <结果目录> [--years 2009-2024] [--procs 6]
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

from riichiskill.scoring.ura import UraWinner, enumerate_ura, hand_counts34, meld_tiles34, ura_han_of
from riichiskill.tiles import FIVE_34, RED_37, total_counts37, to34

COLS = ["game_id", "kyoku", "seq", "dealer", "winner", "loser", "is_tsumo", "pao", "honba", "sticks", "fu", "han",
        "han_ura", "yakuman_ids", "riichi", "dora_ind_t37", "ura_ind_t37", "hand_t37", "meld_codes",
        "delta0", "delta1", "delta2", "delta3"]
BATCH = 100_000
SAMPLE_EVERY = 40
MAX_EXAMPLES = 4
# 即使为 0 也写进结果表的计数项
COUNT_KEYS = ["hora_rows", "non_riichi_rows", "non_riichi_with_ura_indicators", "non_riichi_with_han_ura", "riichi_rows",
              "riichi_yakuman_rows_skipped", "riichi_compared_rows", "hand_count_not_14_plus_kans", "indicator_count_differs",
              "han_ura_match", "han_ura_mismatch", "sample_rows", "sample_single", "sample_double_ron",
              "sample_skipped_unseen_lt_k", "sample_prob_sum_bad", "sample_actual_not_in_support", "sample_delta_match",
              "sample_delta_mismatch"] + [f"match_ura_k{k}" for k in range(1, 7)]


def rows_with_next(pf):
    """逐行产出 (这一行, 下一行或 None)。"""
    prev = None
    for batch in pf.iter_batches(batch_size=BATCH, columns=COLS):
        cols = [batch.column(i).to_pylist() for i in range(len(COLS))]
        for row in zip(*cols):
            if prev is not None:
                yield prev, row
            prev = row
    if prev is not None:
        yield prev, None


def unseen_estimate(hand_t37, melds, dora_ind_t37):
    """粗略的未见牌：136 枚里扣掉和了者门内的牌（按 37 种精确扣）、副露里的牌（只知道牌种，先扣非赤五、再扣赤五）、
    已翻开的宝牌指示牌（按 37 种精确扣）。不扣别家的牌与河里的牌（这里不知道），所以只用来检验枚举函数的自洽，
    不用来估计真实概率。扣到负数时记为 0。"""
    u = total_counts37(True)
    for t in hand_t37:
        u[t] -= 1
    for m in melds:
        for t34 in meld_tiles34(m):
            if u[t34] > 0:
                u[t34] -= 1
            elif t34 in FIVE_34:
                u[RED_37[FIVE_34.index(t34)]] -= 1
    for t in dora_ind_t37:
        u[t] -= 1
    return [max(0, c) for c in u]


def check_year(job):
    year, catalog, with_sample = job
    t0 = time.time()
    pf = pq.ParquetFile(os.path.join(catalog, "hora", f"{year}.parquet"))
    st = Counter({k: 0 for k in COUNT_KEYS})
    ex: dict = defaultdict(list)
    for row, nxt in rows_with_next(pf):
        (gid, kyoku, seq, dealer, winner, loser, is_tsumo, pao, honba, sticks, fu, han, han_ura, yk, riichi,
         dora_ind, ura_ind, hand_t37, melds, d0, d1, d2, d3) = row
        st["hora_rows"] += 1
        if not riichi:
            st["non_riichi_rows"] += 1
            if ura_ind:
                st["non_riichi_with_ura_indicators"] += 1
            if han_ura:
                st["non_riichi_with_han_ura"] += 1
            continue
        st["riichi_rows"] += 1
        if yk:
            st["riichi_yakuman_rows_skipped"] += 1
            continue
        st["riichi_compared_rows"] += 1
        h = hand_counts34(hand_t37, melds)
        if sum(h) != 14 + sum(1 for m in melds if (m & 0x1C) == 0 or (m & 0x10)):
            st["hand_count_not_14_plus_kans"] += 1
        calc = ura_han_of(h, ura_ind)
        if len(ura_ind) != len(dora_ind):
            st["indicator_count_differs"] += 1
        if calc != han_ura:
            st["han_ura_mismatch"] += 1
            key = ("han_ura 不符", f"实际{han_ura}", f"算得{calc}")
            st["_class_" + "|".join(key)] += 1
            if len(ex[key]) < MAX_EXAMPLES:
                ex[key].append({"game_id": gid, "kyoku": kyoku, "seq": seq, "han_ura": han_ura, "calc": calc,
                                "ura_ind": list(ura_ind), "dora_ind": list(dora_ind), "hand": list(hand_t37), "melds": list(melds)})
        else:
            st["han_ura_match"] += 1
            st[f"match_ura_k{len(ura_ind)}"] += 1
        # ---- 抽样枚举
        if with_sample and seq == 0 and (st["hora_rows"] % SAMPLE_EVERY == 0):
            pair = nxt is not None and nxt[0] == gid and nxt[1] == kyoku and nxt[2] == 1
            rows = [row] + ([nxt] if pair else [])
            if any(r[13] for r in rows):             # 役满手牌不参加
                continue
            k = len(ura_ind)
            ws = []
            tot_delta = [0, 0, 0, 0]
            u = unseen_estimate(hand_t37, melds, dora_ind)
            for j, r in enumerate(rows):
                (g2, k2, s2, dl2, w2, l2, ts2, pao2, hb2, st2, fu2, han2, hu2, yk2, rc2, di2, ui2, ht2, ml2, e0, e1, e2, e3) = r
                ws.append(UraWinner(winner=w2, hand34=hand_counts34(ht2, ml2), han_without_ura=han2 - hu2, fu=fu2,
                                    pao=pao2, riichi=bool(rc2)))
                for i, e in enumerate((e0, e1, e2, e3)):
                    tot_delta[i] += e
                if j == 1:                            # 双响的第二个和了者的牌也不在未见牌里
                    for t in ht2:
                        u[t] = max(0, u[t] - 1)
            if sum(u) < k:
                st["sample_skipped_unseen_lt_k"] += 1
                continue
            outs = enumerate_ura(ws, k=k, unseen37=u, dealer=dealer, is_tsumo=is_tsumo, loser=loser,
                                 honba=honba, sticks=sticks, exact=False)
            st["sample_rows"] += 1
            st["sample_double_ron" if pair else "sample_single"] += 1
            if abs(sum(o.prob for o in outs) - 1.0) > 1e-9:
                st["sample_prob_sum_bad"] += 1
            actual = tuple(r[12] if r[14] else 0 for r in rows)
            hit = [o for o in outs if o.ura_han == actual]
            if not hit:
                st["sample_actual_not_in_support"] += 1
                # 粗略未见牌可能让某个实际结果概率为 0（比如实际里宝指示牌其实在别家手里被我们扣掉）：只记数，不算错
                continue
            if tuple(hit[0].delta) != tuple(tot_delta):
                st["sample_delta_mismatch"] += 1
                key = ("枚举点数变动不符", "双响" if pair else "单家", "")
                if len(ex[key]) < MAX_EXAMPLES:
                    ex[key].append({"game_id": gid, "kyoku": kyoku, "actual": tot_delta, "enum": list(hit[0].delta)})
            else:
                st["sample_delta_match"] += 1
    st["year"] = year
    return {"year": year, "stats": dict(st), "examples": [[list(k), v] for k, v in ex.items()],
            "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--years", default="2009-2024")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--no-sample", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    years = [y for y in range(lo, hi + 1) if 2009 <= y <= 2024]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    print(f"ura check start {time.strftime('%Y-%m-%d %H:%M:%S')} years={years[0]}-{years[-1]}", flush=True)
    results = []
    with mp.Pool(min(a.procs, 6)) as pool:
        for r in pool.imap_unordered(check_year, [(y, a.catalog, not a.no_sample) for y in reversed(years)]):
            results.append(r)
            s = r["stats"]
            print(f"[{r['year']}] riichi_compared={s.get('riichi_compared_rows', 0)} mismatch={s.get('han_ura_mismatch', 0)} "
                  f"sample={s.get('sample_rows', 0)} sample_delta_mismatch={s.get('sample_delta_mismatch', 0)} ({r['seconds']}s)", flush=True)
    results.sort(key=lambda r: r["year"])
    tot: Counter = Counter()
    for r in results:
        for k, v in r["stats"].items():
            if k != "year":
                tot[k] += v
    with open(os.path.join(a.out_dir, "ura_check_by_year.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "hora_rows", "riichi_rows", "riichi_yakuman_skipped", "compared", "han_ura_match", "han_ura_mismatch",
                    "indicator_count_differs", "sample_rows", "sample_delta_mismatch"])
        for r in results:
            s = r["stats"]
            w.writerow([r["year"], s.get("hora_rows", 0), s.get("riichi_rows", 0), s.get("riichi_yakuman_rows_skipped", 0),
                        s.get("riichi_compared_rows", 0), s.get("han_ura_match", 0), s.get("han_ura_mismatch", 0),
                        s.get("indicator_count_differs", 0), s.get("sample_rows", 0), s.get("sample_delta_mismatch", 0)])
        w.writerow(["total", tot["hora_rows"], tot["riichi_rows"], tot["riichi_yakuman_rows_skipped"], tot["riichi_compared_rows"],
                    tot["han_ura_match"], tot["han_ura_mismatch"], tot["indicator_count_differs"], tot["sample_rows"],
                    tot["sample_delta_mismatch"]])
    with open(os.path.join(a.out_dir, "ura_check_totals.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "count"])
        for k in sorted(tot):
            if not k.startswith("_class_"):
                w.writerow([k, tot[k]])
    with open(os.path.join(a.out_dir, "ura_check_mismatch_classes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "count"])
        for k in sorted(tot):
            if k.startswith("_class_"):
                w.writerow([k[7:], tot[k]])
    ex: dict = {}
    for r in results:
        for k, v in r["examples"]:
            ex.setdefault(tuple(k), []).extend(v)
    with open(os.path.join(a.out_dir, "ura_check_mismatch_examples.json"), "w", encoding="utf-8") as f:
        json.dump([{"class": list(k), "examples": v[:MAX_EXAMPLES]} for k, v in ex.items()], f, ensure_ascii=False, indent=1)
    print("TOTAL " + " ".join(f"{k}={tot[k]}" for k in sorted(tot) if not k.startswith("_class_")), flush=True)
    print(f"elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
