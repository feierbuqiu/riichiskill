"""MS-4 第二步全量与第一步的逐范围配对比较：同一批对局上，A1（交叉拟合的微调网络）的方差比减去 A0（天凤的网络原样）的方差比，配对 100 块刀切标准误。

范围：每个（房间，年份）、throne 合计、jade 合计、A 通道合计；三种计分；类别：配牌、宝牌指示牌、摸牌、里宝、节点四类合计、五类合计（β = 1）。
用法（run.sh 35_compare.py ...）：--new A1 --base A0 [--suffix A1_vs_A0]；输出 results/ms4/compare_<后缀>.csv。
"""
import argparse
import csv

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import stats as S
from riichiskill.ms.luck.cli import parse_rooms

NB = S.NB
CAT_NAME = S.CAT_NAME
NAMES = ["deal", "ind", "draw", "ura", "nodes", "total"]


def block_sums(z: np.ndarray, blk: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(blk, minlength=NB) * z.shape[1], np.bincount(blk, weights=z.sum(1), minlength=NB),
                     np.bincount(blk, weights=(z * z).sum(1), minlength=NB)], axis=1)


def var_of(a):
    n, s1, s2 = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
    return float(s2 / n - (s1 / n) ** 2)


def jack(fn):
    full = fn(np.ones(NB, bool))
    v = []
    for i in range(NB):
        m = np.ones(NB, bool)
        m[i] = False
        v.append(fn(m))
    v = np.array(v)
    return float(full), float(np.sqrt((NB - 1) / NB * ((v - v.mean()) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="A1")
    ap.add_argument("--base", default="A0")
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    a = ap.parse_args()
    suf = a.suffix or f"{a.new}_vs_{a.base}"
    ry = parse_rooms(a.rooms)
    import pyarrow.parquet as pq
    p = lambda tag, k: C.RUN / "corrections" / f"{tag}_{k[0]}_{k[1]}.parquet"  # noqa: E731
    ng = {k: pq.ParquetFile(p(a.new, k)).metadata.num_rows // 4 for k in ry}
    scopes = {f"{r} {y}": [(r, y)] for r, y in ry}
    for room in ("throne", "jade"):
        ks = [k for k in ry if k[0] == room]
        if ks:
            scopes[f"{room} 合计"] = ks
    scopes["A 通道合计"] = list(ry)
    tot = {n: sum(ng[k] for k in ks) for n, ks in scopes.items()}
    off = {n: 0 for n in scopes}
    acc = {n: {} for n in scopes}
    for k in ry:
        d = {t: S.read_export(p(t, k)) for t in (a.new, a.base)}
        assert (d[a.new]["game_id"] == d[a.base]["game_id"]).all(), f"{k}: 两个导出表的对局不一致"
        for n, ks in scopes.items():
            if k not in ks:
                continue
            blk = ((np.arange(ng[k]) + off[n]) * NB // tot[n]).astype(np.int64)
            for m, w in C.METRICS.items():
                Y = w[d[a.new]["ranks"]]
                acc[n].setdefault((m, "raw"), np.zeros((NB, 3)))
                acc[n][(m, "raw")] += block_sums(Y, blk)
                for t in (a.new, a.base):
                    Cm = {c: d[t][c] @ w for c in C.CATS}
                    nod = sum(Cm[c] for c in C.NODE_CATS)
                    tt = nod + Cm["start"]
                    for nm, v in (("deal", Cm["deal"]), ("ind", Cm["ind"]), ("draw", Cm["draw"]), ("ura", Cm["ura"]), ("nodes", nod), ("total", tt)):
                        acc[n].setdefault((m, nm, t), np.zeros((NB, 3)))
                        acc[n][(m, nm, t)] += block_sums(Y - v, blk)
            off[n] += ng[k]
        C.note(f"35_compare {k[0]}-{k[1]} 完成", progress=False)
    rows = []
    for n in scopes:
        for m in C.METRICS:
            raw = acc[n][(m, "raw")]
            for nm in NAMES:
                a1, a0 = acc[n][(m, nm, a.new)], acc[n][(m, nm, a.base)]
                r1, s1 = jack(lambda mk: var_of(a1[mk]) / var_of(raw[mk]))
                r0, s0 = jack(lambda mk: var_of(a0[mk]) / var_of(raw[mk]))
                dd, sd = jack(lambda mk: (var_of(a1[mk]) - var_of(a0[mk])) / var_of(raw[mk]))
                rows.append([n, C.METRIC_ZH[m], CAT_NAME[nm], tot[n], r0, s0, r1, s1, dd, sd, dd / sd if sd > 0 else float("nan")])
    path = C.RESULTS / f"compare_{suf}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["范围", "计分", "类别", "对局数", f"{a.base} 方差比", "刀切SE", f"{a.new} 方差比", "刀切SE", f"差（{a.new} − {a.base}）", "配对刀切SE", "差/SE"])
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    for r in rows:
        if r[0] in ("throne 合计", "jade 合计", "A 通道合计") and r[1] == C.METRIC_ZH["mean_rank"] and r[2] in ("摸牌", "五类合计"):
            C.note(f"35_compare {r[0]} {r[1]} {r[2]}: {a.base} {r[4]:.5f} → {a.new} {r[6]:.5f}（差 {r[8]:+.5f} ± {r[9]:.5f}）", progress=False)
    C.note(f"35_compare: 已写 {path}", progress=False)


if __name__ == "__main__":
    main()
