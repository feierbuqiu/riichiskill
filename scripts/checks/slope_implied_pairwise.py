# -*- coding: utf-8 -*-
"""2026-12-08：天凤 2025 封存盲测里，单账号区间覆盖达标而两人把握偏高，两件事是不是同一个原因。
只读两张已有的汇总表，不碰任何对局数据：
  results/sealed_th/test3_interval_calib.csv   每格的校准斜率 b（未来成绩对后验均值的回归斜率）
  results/sealed_th/test3_pairwise_calib.csv   每格里预测把握 ≥ 0.70 的配对：平均预测把握 p、实际排对的比例
斜率 b < 1 表示一年后两人的差距平均只有预测的 b 倍。把预测差距乘 b，预测把握 p 变成 Φ(b·Φ⁻¹(p))。
本脚本逐格算这个数，与实际比例并排写进 results/sealed_th/slope_implied_pairwise.csv。
用平均预测把握代入是近似（各配对的把握并不相同）。只用标准库。"""
import csv
import os
from statistics import NormalDist

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "sealed_th")
N = NormalDist()
slope = {}
for x in csv.DictReader(open(os.path.join(ROOT, "test3_interval_calib.csv"), encoding="utf-8-sig")):
    if x["model"] == "corr_eb":
        slope[(x["metric"], x["min_hist"], x["min_fut"], x["target"])] = float(x["slope"])
rows = []
for x in csv.DictReader(open(os.path.join(ROOT, "test3_pairwise_calib.csv"), encoding="utf-8-sig")):
    if x["bin"] != "pred_ge_0.70":
        continue
    k = (x["metric"], x["min_hist"], x["min_fut"], x["target"])
    b, p, a = slope[k], float(x["pred_prob"]), float(x["actual_win"])
    imp = N.cdf(b * N.inv_cdf(p))
    rows.append(dict(metric=k[0], min_hist=k[1], min_fut=k[2], target=k[3], n_pairs=x["n_pairs"], predicted=p, slope=b,
                     implied_by_slope=round(imp, 4), observed=a, gap_predicted_minus_observed=round(p - a, 4),
                     gap_explained_by_slope=round(p - imp, 4), share_explained=round((p - imp) / (p - a), 3)))
out = os.path.join(ROOT, "slope_implied_pairwise.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for tg in ("uncorrected_real", "corrected_referee"):
    r = [x for x in rows if x["target"] == tg]
    print(tg, "cells", len(r),
          "predicted %.3f-%.3f" % (min(x["predicted"] for x in r), max(x["predicted"] for x in r)),
          "implied %.3f-%.3f" % (min(x["implied_by_slope"] for x in r), max(x["implied_by_slope"] for x in r)),
          "observed %.3f-%.3f" % (min(x["observed"] for x in r), max(x["observed"] for x in r)),
          "share explained %.2f-%.2f" % (min(x["share_explained"] for x in r), max(x["share_explained"] for x in r)))
for x in rows:
    print(x)
