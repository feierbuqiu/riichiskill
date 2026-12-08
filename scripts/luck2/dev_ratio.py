"""开发用的快速指标：某一级的摸牌项（或指示牌、配牌项）在“训练期年份里的验证集对局”上的每小局效用方差比（平均顺位尺度，β = 1 与 β 拟合）。

用法：run.sh dev_ratio.py --tag L1_main_val [--years 2020-2022] [--cat draw] [--set main]
输入：corr/<tag>_<年>.npz（50_apply.py / 51_apply3.py --pass val 的输出）与 VAL-2 的 G 值表。
这个数只用来挑配置、对照各级，不替代 60_stats.py 的完整表。
"""
import argparse

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2 import gtab as GT

W = np.array([1.0, 2.0, 3.0, 4.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--years", default="2020-2022")
    ap.add_argument("--cat", default="draw")
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    g = C.SETS[a.set]["G"]
    su2 = suL2 = suL = 0.0
    n = 0
    for y in range(lo, hi + 1):
        z = np.load(C.run_dir("corr") / f"{a.tag}_{y}.npz")
        rows = z["rows"]
        gt = GT.g_tables(y, g)
        u = (gt["m_end"][rows].astype(np.float64) - gt["m_start"][rows].astype(np.float64))
        us = (u * W).sum(-1)                              # (n, 4) 每个座位的平均顺位尺度效用
        Ls = (z[a.cat].astype(np.float64) * W).sum(-1)
        su2 += float((us * us).sum())
        suL += float((us * Ls).sum())
        suL2 += float((Ls * Ls).sum())
        n += us.size
    r1 = (su2 - 2 * suL + suL2) / su2
    beta = suL / suL2
    rb = (su2 - 2 * beta * suL + beta * beta * suL2) / su2
    print(f"{a.tag} {a.cat} 年份 {lo}-{hi}，小局座位数 {n}：每小局效用方差比 β=1 {r1:.4f}，β 拟合 {rb:.4f}（β = {beta:.3f}）")
    C.note(f"dev_ratio {a.tag} {a.cat} {lo}-{hi}: β=1 {r1:.4f}, β拟合 {rb:.4f}, β={beta:.3f}", progress=False)


if __name__ == "__main__":
    main()
