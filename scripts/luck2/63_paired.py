"""VAL-3a：两个评价结果标签的方差比之差，配对的 100 块刀切标准误（同一批对局、同一组块，所以比各自的标准误之差小得多）。

用法：run.sh 63_paired.py --set main --pairs L0:L1,L1:L2,L2:L3 [--years 2023,2024] [--tag-suffix eval] [--prefix ""]
  每一对 a:b 读 corr/<a>_<集合>_<后缀>_<年>.npz 与 corr/<b>_...（β = 1，不做缩放，所以各对之间可直接比较），
  输出 b 的方差比 − a 的方差比（负数 = b 更低），类别：摸牌、节点四类合计、五类合计（平均顺位）。
  --prefix 给定时标签是 <前缀><名字>_<集合>_<后缀>（学习曲线的标签是 LC_<名字>_main_eval，用 --prefix LC_ --years 2023）。
输出：results/luck_big/summary/paired_<集合>[_<前缀>].csv 并打印；文件已存在时保留其中不在本次 --pairs 里的行（旧级别的评价结果文件删掉以后仍留着旧行），本次的行覆盖同名的旧行。
"""
import argparse
import csv

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2 import stats as S


def blocks(tag: str, set_name: str, years: list) -> dict:
    cfg = C.SETS[set_name]
    betas1 = {(c, m): 1.0 for c in S.CATS for m in S.W}
    res = S.evaluate(tag, years, cfg["G"], "all", betas1)
    return res["acc"]


def jk(a: np.ndarray, base: np.ndarray) -> np.ndarray:
    """逐块去掉一块后的方差比 (NB,)。"""
    out = np.empty(S.NB)
    for i in range(S.NB):
        m = np.ones(S.NB, bool)
        m[i] = False
        out[i] = S.BlockAcc.var(a[m]) / S.BlockAcc.var(base[m])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--years", default=None)
    ap.add_argument("--tag-suffix", default="eval")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    years = [int(x) for x in a.years.split(",")] if a.years else list(cfg["eval"])
    keys = [("摸牌", "draw"), ("节点四类合计", "nodes"), ("五类合计", "total")]
    cache = {}
    rows = []
    for pr in a.pairs.split(","):
        ta, tb = pr.split(":")
        for t in (ta, tb):
            if t not in cache:
                cache[t] = blocks(f"{a.prefix}{t}_{a.set}_{a.tag_suffix}", a.set, years)
        A, B = cache[ta], cache[tb]
        for name, c in keys:
            raw = A.d[("平均顺位", "raw")]
            ja = jk(A.d[("平均顺位", c, "one")], raw)
            jb = jk(B.d[("平均顺位", c, "one")], raw)
            ra = S.BlockAcc.var(A.d[("平均顺位", c, "one")]) / S.BlockAcc.var(raw)
            rb = S.BlockAcc.var(B.d[("平均顺位", c, "one")]) / S.BlockAcc.var(raw)
            d = jb - ja
            se = float(np.sqrt((S.NB - 1) / S.NB * ((d - d.mean()) ** 2).sum()))
            rows.append([a.set, ta, tb, name, ra, rb, rb - ra, se, (rb - ra) / se if se > 0 else float("nan")])
            C.note(f"63_paired {a.set} {ta}→{tb} {name}：{ra:.5f} → {rb:.5f}，差 {rb - ra:+.5f} ± {se:.5f}（配对刀切）", progress=False)
    out = C.RESULTS / "summary"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"paired_{a.set}{'_' + a.prefix.strip('_') if a.prefix else ''}.csv"
    header = ["集合", "标签a", "标签b", "类别", "a 的方差比(β=1)", "b 的方差比(β=1)", "b − a", "配对刀切SE", "差/SE"]
    new = {(r[0], r[1], r[2], r[3]): [r[0], r[1], r[2], r[3]] + [f"{x:.6f}" for x in r[4:8]] + [f"{r[8]:.2f}"] for r in rows}
    old = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            rd = csv.reader(f)
            next(rd, None)
            old = [r for r in rd if r and tuple(r[:4]) not in new]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(old)
        w.writerows(new.values())
    C.note(f"63_paired 完成：{path}")


if __name__ == "__main__":
    main()
