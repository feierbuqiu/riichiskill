"""MS-5 第一步第 2 项：把“MS-4 完整修正 → 装作旧格式（估出的系数）”的方差比差距，按事先定的次序拆成各项（读 20_step1.py 写的 ladder.csv）。

次序（每一步只改一件事，各步的差相加等于总差）
  0  MS-4 完整修正，结果量取真实终局成绩
  1  同一个完整修正，结果量改取截断成绩                                   （结果量的变化，与旧格式无关）
  2  南四局及以后的节点改为系数 0（其余完整，含开杠之后与里宝）            （事先规则；对截断成绩这一步是改善）
  3  再去掉开杠之后的节点                                                  （旧格式看不到杠宝牌指示牌）
  4  再去掉里宝                                                            （旧格式没有里宝）
  5  系数改为 A 通道上估出的（变体 C，13 个）
输出 results/ms5/step1/loss_chain.csv，并把文字表写进 progress/MS-5.txt。
"""
import csv
import sys

from riichiskill.ms.luck import b5common as C

OUT = C.results_dir("step1")
LABELS = [
    "MS-4 完整修正（结果量取真实终局成绩）",
    "完整修正，结果量取截断成绩",
    "单独去掉南四局及以后的节点（其余完整，含开杠之后与里宝）",
    "南四局及以后不算，再去掉开杠之后的节点（里宝照算）",
    "再去掉南四局及以后的节点（装作旧格式，系数全取 1）",
    "装作旧格式，估出的系数（变体 C）",
]
LEVELS = ["0 完整修正·真实终局", "1 完整修正·截断成绩", "2 南四局及以后=0", "3 再去开杠之后", "4 再去里宝（事先定的做法）", "5 估出的系数（变体 C）"]
STEPS = ["结果量改取截断成绩", "南四局及以后改为系数 0", "开杠之后的节点不算", "没有里宝", "估出的系数代替 1 与 0"]
SCOPES = ("王座之间 全部", "玉之间 A")
SCORINGS = ("玉之间规则", "王座之间规则", "平均顺位")


def main():
    rows = list(csv.reader(open(OUT / "ladder.csv", encoding="utf-8")))[1:]
    val = {(r[0], r[1], r[2]): (float(r[3]), float(r[4])) for r in rows}
    out_rows = []
    lines = ["【第一步·损失分解（方差比；每步只改一件事，各步的差相加等于总差；括号内为该行的标准误）】"]
    for sc in SCORINGS:
        for scope in SCOPES:
            v = [val[(scope, sc, lab)] for lab in LABELS]
            d = [v[i + 1][0] - v[i][0] for i in range(5)]
            tot = v[5][0] - v[0][0]
            lines.append(f"  {sc}，{scope}：" + "；".join(f"{lv} {a:.4f} ({b:.4f})" for lv, (a, b) in zip(LEVELS, v)))
            lines.append("    各步的差：" + "；".join(f"{nm} {x:+.4f}" for nm, x in zip(STEPS, d)) + f"；合计 {tot:+.4f}")
            out_rows.append([sc, scope] + [x for a, b in v for x in (a, b)] + d + [tot])
    header = ["计分", "范围"] + [f"{lv}{suf}" for lv in LEVELS for suf in ("", "·标准误")] + ["差：" + s for s in STEPS] + ["总差"]
    with open(OUT / "loss_chain.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out_rows)
    C.note("\n" + "\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
