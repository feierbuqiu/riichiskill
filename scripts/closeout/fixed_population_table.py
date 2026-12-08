# -*- coding: utf-8 -*-
"""阶段一收尾（2026-12-07）：固定同一批人时，两人比较的平均把握达到 c 需要多少个半庄。
公式：可靠度 R = V / (V + s2 / N)；随机两人的平均把握 = 1/2 + arctan(sqrt(R / (1 - R))) / pi。
反解：N = s2 * k^2 / V，k = tan((c - 1/2) * pi)。
V 是这批人真实水平的方差，s2 是同一个账号内部单个半庄成绩的方差。V 固定时，牌运修正省下的半庄数恰好等于 s2 的比。
数字出处：王座之间 s2 见 ~/riichiskill/ms/runs/ind4/params_product.json（原始 23,329、修正后 12,064），V 取约 1,000 个半庄一档的人群 14.057
（results/ind4/step5_throne.csv）。玉之间 2026-12-08 起用重建的终局成绩、截到 2024-08-19，全部参数在终局成绩上重估（IND-FINAL）：
s2 原始 17,285.71、旧格式修正 10,324.37、完整信息修正 9,333.31（~/riichiskill/ms/runs/ind1/s2_jade_final.json），V = 25.287（results/ind4/step5_jade_complete_main.csv）。
与论文表 15、图 12（results/paper/fig12_fixed_population.csv）用的是同一组数。单位：按房间升降规则计的每半庄得分。
输出 results/closeout/fixed_population_needed_hanchan.csv（2026-12-08 起末尾另有天凤凤凰桌的六行，论文 7.8 节用平均顺位那两行）。只用标准库。"""
import os
import csv
import math

ROWS = [
    ("玉之间", 25.287, [("原始成绩（终局）", 17285.71), ("旧格式牌运修正（终局）", 10324.37), ("完整信息牌运修正（终局）", 9333.31)]),
    ("王座之间", 14.057, [("原始成绩", 23329.0), ("牌运修正", 12064.0)]),
]
CONF = (0.80, 0.85, 0.90, 0.95)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "closeout", "fixed_population_needed_hanchan.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["room", "true_variance_V", "record", "within_account_variance_s2", "ratio_to_raw", "posterior_sd_at_1000"] + [f"hanchan_for_{int(c * 100)}pct" for c in CONF] + ["avg_confidence_at_1000", "avg_confidence_at_2000"])
    for room, V, recs in ROWS:
        raw = recs[0][1]
        for name, s2 in recs:
            # 第一次达到目标的整数局数：向上取整（2026-12-07 起；此前按最近整数取，20 格里 9 格少一局）
            need = [math.ceil(s2 * math.tan((c - 0.5) * math.pi) ** 2 / V - 1e-9) for c in CONF]
            conf = []
            for N in (1000, 2000):
                R = V / (V + s2 / N)
                conf.append(round(0.5 + math.atan(math.sqrt(R / (1 - R))) / math.pi, 4))
            psd = math.sqrt(1.0 / (1.0 / V + 1000.0 / s2))
            w.writerow([room, V, name, s2, round(raw / s2, 3), round(psd, 2)] + need + conf)
    # 天凤凤凰桌（2026-12-08 加）：2023–2024 年打满 1,000 局的账号，数字取自 results/acc/acc1_reliability_and_variance.csv。
    # 那张表的真实水平标准差只留 4 位小数，这里由 1,000 局处的可靠度 R 反推 V = s2_cor / 1000 × R / (1 − R)（R 用修正后成绩的 REML 拟合）。
    acc1 = os.path.join(os.path.dirname(out), "..", "acc", "acc1_reliability_and_variance.csv")
    names = {"avg_rank": "天凤凤凰桌（平均顺位）", "7dan_pt": "天凤凤凰桌（七段配分）", "10dan_pt": "天凤凤凰桌（十段配分）"}
    for x in csv.DictReader(open(acc1, encoding="utf-8-sig")):
        if x["period"] != "2023_2024_L5" or x["min_games"] != "1000":
            continue
        R, s2c, s2r = float(x["reml_reliability_at_N_corr"]), float(x["s2_corr"]), float(x["s2_raw"])
        V = s2c / 1000.0 * R / (1.0 - R)
        for name, s2 in (("原始成绩", s2r), ("牌运修正", s2c)):
            need = [math.ceil(s2 * math.tan((c - 0.5) * math.pi) ** 2 / V - 1e-9) for c in CONF]
            conf = []
            for N in (1000, 2000):
                Rn = V / (V + s2 / N)
                conf.append(round(0.5 + math.atan(math.sqrt(Rn / (1 - Rn))) / math.pi, 4))
            psd = math.sqrt(1.0 / (1.0 / V + 1000.0 / s2))
            w.writerow([names[x["metric"]], round(V, 8), name, s2, round(s2r / s2, 3), round(psd, 4)] + need + conf)
print(open(out, encoding="utf-8").read())
