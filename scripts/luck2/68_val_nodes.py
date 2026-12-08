"""VAL-3a：验证对局上各个网络的每一类修正项的方差比（β = 1，平均顺位），带 100 块刀切标准误，以及相对参照标签的配对差。
用来在配牌项、指示牌项（以及摸牌项）上按验证集挑选网络：验证对局是训练期里划出来的、不参与训练的对局（与提前停止用的验证样本同一批对局），
评价期的对局不出现在这里。

用法：run.sh 68_val_nodes.py --set main --tags L1_main_val,L4An_main_val,L4dn_main_val --ref L1_main_val [--cats deal,ind,draw] [--years 2020-2022]
  标签 = corr/<标签>_<年>.npz；没有某一类修正项（比如只算了配牌节点的结果文件）的标签，那一类跳过。
输出：results/luck_big/summary/val_nodes_<集合>.csv（标签、类别、对局×座位数、方差比、刀切 SE、相对参照的差、差的刀切 SE）。
"""
import argparse
import csv
import os

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2 import stats as S

NB = S.NB


def parse_years(txt, default):
    if not txt:
        return list(default)
    out = []
    for part in txt.split(","):
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out


def blocks_of(tag, cat, years, gname):
    """(NB, 5)：每块的 个数、ΣY、ΣY²、Σ(Y−C)、Σ(Y−C)²（对局×座位合并）。没有这一类修正项时返回 None。"""
    a = np.zeros((NB, 5))
    found = False
    for y in years:
        try:
            ya = S.YearArr(tag, y, gname, "val")
        except FileNotFoundError:
            continue
        Y, Cm = S.metric_arrays(ya, S.WR)
        if cat not in Cm:
            continue
        found = True
        v = Cm[cat]
        blk = (np.arange(Y.shape[0]) * NB // Y.shape[0]).astype(np.int64)
        D = Y - v
        a[:, 0] += np.bincount(blk, minlength=NB) * Y.shape[1]
        a[:, 1] += np.bincount(blk, weights=Y.sum(1), minlength=NB)
        a[:, 2] += np.bincount(blk, weights=(Y * Y).sum(1), minlength=NB)
        a[:, 3] += np.bincount(blk, weights=D.sum(1), minlength=NB)
        a[:, 4] += np.bincount(blk, weights=(D * D).sum(1), minlength=NB)
    return a if found else None


def ratio(a):
    n, sy, syy, sd, sdd = a.sum(0)
    return (sdd / n - (sd / n) ** 2) / (syy / n - (sy / n) ** 2)


def jack(fn, arrs):
    full = fn(*arrs)
    loo = []
    for i in range(NB):
        m = np.ones(NB, bool)
        m[i] = False
        loo.append(fn(*[x[m] for x in arrs]))
    loo = np.array(loo)
    se = float(np.sqrt((NB - 1) / NB * ((loo - loo.mean()) ** 2).sum()))
    return full, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--tags", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--cats", default="deal,ind,draw")
    ap.add_argument("--years", default=None)
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    years = parse_years(a.years, cfg["train"])
    tags = a.tags.split(",")
    ref = a.ref or tags[0]
    rows = []
    for cat in a.cats.split(","):
        refb = blocks_of(ref, cat, years, cfg["G"])
        for tag in tags:
            b = blocks_of(tag, cat, years, cfg["G"])
            if b is None:
                continue
            r, se = jack(ratio, [b])
            if refb is not None and tag != ref:
                d, dse = jack(lambda x, y: ratio(x) - ratio(y), [b, refb])
            else:
                d, dse = float("nan"), float("nan")
            n = int(b[:, 0].sum())
            rows.append([tag, cat, n, r, se, d, dse])
            print(f"{tag:16s} {cat:5s} n={n} 方差比(β=1) {r:.5f} ± {se:.5f}  相对 {ref}：{d:+.5f} ± {dse:.5f}")
    out = C.RESULTS / "summary" / f"val_nodes_{a.set}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if out.exists():
        with open(out, encoding="utf-8") as f:
            old = list(csv.reader(f))[1:]
    key = {(r[0], r[1]): r for r in old}
    for r in rows:
        key[(r[0], r[1])] = [f"{x:.6g}" if isinstance(x, float) else x for x in r]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["标签", "类别", "对局座位数", "方差比(β=1)", "刀切SE", "相对参照的差", "差的刀切SE"])
        w.writerows(key.values())
    C.note(f"68_val_nodes 完成：{out}")


if __name__ == "__main__":
    main()
