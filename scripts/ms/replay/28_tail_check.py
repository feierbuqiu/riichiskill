#!/usr/bin/env python
"""MS-2 第四步的补充：给细分层校准里 |z| 最大的 格子×牌 配上精确的泊松尾部概率。

z = (O − E) / sqrt(V) 的正态近似在期望个数 E 只有几到几十时偏差很大：泊松分布右偏，上尾比正态重得多
（E = 16.5、O = 38 时 z = 5.57，正态尾概率 1.3e-8，而泊松上尾 P(X ≥ 38) 约 4e-6）。本脚本读 23_calibration_fine.py report 写出的
calib_fine_top.csv（每个集合与处理方式各 |z| 最大的 40 个 格子×牌）和 calib_fine_z_summary.csv（每个集合、处理方式、节点类别里
V ≥ 5 的 格子×牌 个数，即多重比较的族大小），对每一行算：
  p_normal_two_sided    正态近似的双侧尾概率
  p_poisson_two_sided   泊松(E) 的双侧尾概率：O ≥ E 取 2·P(X ≥ O)，O < E 取 2·P(X ≤ O)，上限 1
                        （实际的 O 是泊松二项，方差 V ≤ E，所以泊松尾是真实尾概率的上界）
  family_size           同一集合、处理方式、节点类别里 V ≥ 5 的 格子×牌 个数
  p_poisson_bonferroni  min(1, p_poisson_two_sided × family_size)
  significant_5pct      p_poisson_bonferroni < 0.05
输出 results/ms2/calib_fine_top_poisson.csv（--fmt B 时写在 results/ms2/format_b/）。结果里只有计数与概率。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

from scipy import stats

from riichiskill.ms.replay import common as CM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=["A", "B"], default="A")
    a = ap.parse_args()
    d = CM.RESULTS if a.fmt == "A" else os.path.join(CM.RESULTS, "format_b")
    fam = {}
    with open(os.path.join(d, "calib_fine_z_summary.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fam[(r["set"], r["variant"], r["node_kind"])] = int(r["n_cell_tile_V_ge_5"])
    rows = []
    with open(os.path.join(d, "calib_fine_top.csv"), encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for r in rd:
            O, E, V, z = float(r["O"]), float(r["E"]), float(r["V"]), float(r["z"])
            pn = math.erfc(abs(z) / math.sqrt(2.0))
            if O >= E:
                pp = min(1.0, 2.0 * float(stats.poisson.sf(O - 1, E)))
            else:
                pp = min(1.0, 2.0 * float(stats.poisson.cdf(O, E)))
            n_fam = fam.get((r["set"], r["variant"], r["node_kind"]), 0)
            pb = min(1.0, pp * n_fam) if n_fam else float("nan")
            rows.append([r["set"], r["variant"], r["node_kind"], r["turn"], r["seat_vs_dealer"], r["drawer_state"], r["other_riichi"],
                         r["tile"], int(O), f"{E:.2f}", f"{V:.2f}", f"{z:.3f}", f"{pn:.3g}", f"{pp:.3g}", n_fam, f"{pb:.3g}",
                         1 if pb < 0.05 else 0])
    out = os.path.join(d, "calib_fine_top_poisson.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "variant", "node_kind", "turn", "seat_vs_dealer", "drawer_state", "other_riichi", "tile", "O", "E", "V", "z",
                    "p_normal_two_sided", "p_poisson_two_sided", "family_size", "p_poisson_bonferroni", "significant_5pct"])
        w.writerows(rows)
    print(f"写出 {os.path.basename(out)}：{len(rows)} 行")
    # 屏幕上：最终处理方式下 ALL 与 TENHOU 的前几行
    for s in ("ALL", "TENHOU"):
        sel = [r for r in rows if r[0] == s and r[1] == "excl_designated_first_draw_and_open_dora_corrected" and r[2] != "ura" or
               (r[0] == s and r[1] == "excl_designated_first_draw_and_open_dora_corrected" and a.fmt == "A")]
        print(s, "最终处理方式下 |z| 最大的 6 行（kind, turn, seat, state, others, tile, O, E, z, p_normal, p_poisson, family, p_bonf）")
        for r in sel[:6]:
            print("  ", r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[11], r[12], r[13], r[14], r[15])
    n_sig = {}
    for r in rows:
        if r[1] == "excl_designated_first_draw_and_open_dora_corrected" and r[0] in ("ALL", "TENHOU"):
            n_sig[(r[0], r[2])] = n_sig.get((r[0], r[2]), 0) + r[16]
    print("最终处理方式下前 40 行里泊松尾部 + Bonferroni 仍显著的个数：", dict(sorted(n_sig.items())))


if __name__ == "__main__":
    sys.exit(main())
