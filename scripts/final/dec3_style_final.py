# -*- coding: utf-8 -*-
"""DEC-FINAL（Tier-2）：scripts/checks/dec3_style.py（技术分有没有冤枉副露多的打法）换成终局成绩当裁判。

差别：读本任务重建的输入 ~/riichiskill/ms/runs/dec_final/<范围>/work/（jtab.npz、infer3_b1_g<g>.npz；技术分来自幸存的 techscore_jade_ext_all.parquet），
结果量 = 其后每个半庄的终局成绩（referee = cor：yf − L_final；raw：yf），不再是截断成绩；其余（人群 = 至少 201 个半庄的账号，N = 100、200，档、种子 7、重抽样次数）照旧。
用法（WSL）：bash scripts/final/dfinal_py.sh scripts/final/dec3_style_final.py cut cor > results/dec_final/dec3_style_final_cut_cor.txt
"""
import os
import sys
import numpy as np

variant = sys.argv[1] if len(sys.argv) > 1 else "cut"
referee = sys.argv[2] if len(sys.argv) > 2 else "cor"
R = os.path.expanduser(f"~/riichiskill/ms/runs/dec_final/{variant}")
WJ = np.array([125.0, 60.0, -5.0, -195.0])
rng = np.random.default_rng(7)
z = np.load(f"{R}/work/jtab.npz")
acc, pos, G = z["acc"], z["pos"], z["G"]
if referee == "old":
    tj = np.ceil((z["pre_pts"] - 25000.0) / 1000.0 - 1e-9) + WJ[z["pre_rank"] - 1]
else:
    tj = z["ref_cor"] if referee == "cor" else z["ref_raw"]
print(f"范围 {variant}，裁判 {referee}：账号层表 {len(acc):,} 行")
des = np.load(f"{R}/extra_accounts.npy").astype(np.int64)
K = np.where(G >= 501, 500, np.where(G >= 100, 200, 0))
K = np.where(np.isin(acc, des), G, K)
xidx = np.flatnonzero(pos < K)

for N in (100, 200):
    T, C, RI, Y, W, REC = [], [], [], [], [], []
    for g in (0, 1):
        f = np.load(f"{R}/work/infer3_b1_g{g}.npz")
        rows = xidx[f["xr"]]
        blk = f["TF"][:, 1:].astype(np.float64).reshape(-1, 12, 9)
        a, p = acc[rows], pos[rows]
        m = (G[rows] >= 201) & (p < N)
        pop = np.unique(a[m])
        ai = np.searchsorted(pop, a[m])
        n = np.bincount(ai, minlength=len(pop))
        tech = np.bincount(ai, (blk[m][:, :, 1:5].sum(1) @ WJ), len(pop)) / n
        calls = np.bincount(ai, blk[m][:, 11, 0], len(pop)) / n
        ri = np.bincount(ai, blk[m][:, 3, 0], len(pop)) / n          # 门清听牌且可以立直的决定数（每个半庄）
        aj = np.searchsorted(pop, acc)
        aj[aj >= len(pop)] = 0
        k = pop[aj] == acc
        lo = k & (pos < N)
        hi = k & (pos >= N)
        rec = np.bincount(aj[lo], tj[lo], len(pop)) / N
        fn = np.bincount(aj[hi], minlength=len(pop)).astype(float)
        fy = np.bincount(aj[hi], tj[hi], len(pop)) / np.maximum(fn, 1)
        T.append(tech - tech.mean()); C.append(calls - calls.mean()); RI.append(ri - ri.mean()); Y.append(fy - np.average(fy, weights=fn)); W.append(fn); REC.append(rec - rec.mean())
        cm, cs = calls.mean(), calls.std()
    T, C, RI, Y, W, REC = map(np.concatenate, (T, C, RI, Y, W, REC))
    n = len(T)
    print(f"\n########## N = {N}：账号 {n:,}；每个半庄吃碰次数（一组的均值 {cm:.2f}、标准差 {cs:.2f}）")

    def fit(X, ix):
        sw = np.sqrt(W[ix] / W[ix].sum())
        b = np.linalg.lstsq(X[ix] * sw[:, None], Y[ix] * sw, rcond=None)[0]
        return b

    def V(pred, ix):
        w = W[ix] / W[ix].sum()
        pm, ym = (w * pred).sum(), (w * Y[ix]).sum()
        cv = (w * (pred - pm) * (Y[ix] - ym)).sum()
        return cv * cv / (w * (pred - pm) ** 2).sum()
    one = np.ones(n)
    X1 = np.column_stack([one, T])
    X2 = np.column_stack([one, T, C])
    X3 = np.column_stack([one, T, C, C * C])
    X4 = np.column_stack([one, T, REC])
    X5 = np.column_stack([one, T, C, C * C, REC])
    all_ = np.arange(n)
    b1 = fit(X1, all_)
    resid = Y - X1 @ b1
    edges = np.percentile(C, [0, 20, 40, 60, 80, 95, 100])
    names = ["最少的 20%", "20–40%", "40–60%", "60–80%", "80–95%", "最多的 5%"]
    print("副露次数的档 | 账号 | 吃碰次数（相对均值） | 技术分均值 | 其后成绩均值 | 技术分预测剩下的部分 [95% 区间]")
    for j, nm in enumerate(names):
        k = (C >= edges[j]) & ((C < edges[j + 1]) | (j == 5))
        idx = np.flatnonzero(k)
        bs = [np.average(resid[s], weights=W[s]) for s in (rng.choice(idx, len(idx)) for _ in range(1000))]
        print(f"{nm} | {len(idx):,} | {C[k].mean():+.2f} | {np.average(T[k]):+.2f} | {np.average(Y[k], weights=W[k]):+.2f} | {np.average(resid[k], weights=W[k]):+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
    print(f"技术分与吃碰次数的相关 {np.corrcoef(T, C)[0, 1]:+.3f}；其后成绩对技术分的斜率 {b1[1]:.3f}")
    b2 = fit(X2, all_)
    print(f"加进吃碰次数之后：技术分的系数 {b2[1]:.3f}，吃碰次数的系数 {b2[2]:+.3f} 分/（每半庄多一次吃碰）")
    for nm, X in (("技术分", X1), ("技术分 + 吃碰次数", X2), ("技术分 + 吃碰次数 + 平方项", X3), ("技术分 + 成绩记录", X4), ("技术分 + 吃碰次数 + 平方项 + 成绩记录", X5)):
        v = V(X @ fit(X, all_), all_)
        bs = []
        for _ in range(500):
            s = rng.integers(0, n, n)
            bs.append(V(X[s] @ fit(X, s), s))
        print(f"  可预测部分的方差 V：{nm} = {v:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]")
