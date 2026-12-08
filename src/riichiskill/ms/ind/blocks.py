"""IND-1b：账号的块平均（每块 100 个半庄）与块与块之间的协方差（变差函数）。

块 j = 位置 pos 在 [j·B, (j+1)·B) 的半庄；账号只取完整的块（G // B 个）。块里有修正项的半庄不少于 need·B 才算有效块（技术分同理）。
全部是 numpy，个别账号的数只在内存里；输出的表都是人群层面的汇总。
"""
from __future__ import annotations

import numpy as np

from .window import Games

B = 100
NEED_C = 0.95
NEED_T = 0.90


def block_arrays(G: Games, B: int = B, need_c: float = NEED_C, need_t: float = NEED_T) -> dict:
    """返回 dict（数组形状 (账号数, Jmax)；无效块 = NaN）：
    mc、cnt_c、ssc = 修正后成绩的块平均、有效半庄数、块内平方和（对块平均）；
    mt、cnt_t、sst = 技术分同理；
    cnt_b、stc = 同一批半庄上（两者都有）的技术分与修正后成绩的块内交叉乘积和（对各自块平均，只用两者都有的半庄）；
    nb = 每个账号完整块数；acc；fold。"""
    nb = (G.G // B).astype(np.int64)
    Jmax = int(nb.max())
    blk = G.pos // B
    inb = blk < nb[G.aidx]
    key = (G.aidx * Jmax + blk)
    size = G.n_acc * Jmax

    def agg(mask, val):
        return np.bincount(key[mask], weights=val[mask], minlength=size).reshape(G.n_acc, Jmax)

    def cnt(mask):
        return np.bincount(key[mask], minlength=size).reshape(G.n_acc, Jmax).astype(np.float64)

    out = dict(nb=nb, acc=G.acc, fold=G.fold, Jmax=Jmax, B=B)
    mc = inb & G.ok
    cc = np.where(G.ok, G.c, 0.0)
    n_c = cnt(mc)
    s1 = agg(mc, cc)
    s2 = agg(mc, cc ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_c = s1 / n_c
        ss_c = s2 - s1 ** 2 / n_c
    valid_c = n_c >= need_c * B
    out["cnt_c"] = n_c
    out["mc"] = np.where(valid_c, mean_c, np.nan)
    out["ssc"] = np.where(valid_c, ss_c, np.nan)
    mt = inb & G.has_t
    tt = np.where(G.has_t, G.tech, 0.0)
    n_t = cnt(mt)
    t1 = agg(mt, tt)
    t2 = agg(mt, tt ** 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_t = t1 / n_t
        ss_t = t2 - t1 ** 2 / n_t
    valid_t = n_t >= need_t * B
    out["cnt_t"] = n_t
    out["mt"] = np.where(valid_t, mean_t, np.nan)
    out["sst"] = np.where(valid_t, ss_t, np.nan)
    mb = inb & G.ok & G.has_t
    n_b = cnt(mb)
    b_t = agg(mb, tt)
    b_c = agg(mb, cc)
    b_tc = agg(mb, tt * cc)
    with np.errstate(invalid="ignore", divide="ignore"):
        stc = b_tc - b_t * b_c / n_b
    out["cnt_b"] = n_b
    out["stc"] = np.where(n_b >= 0.85 * B, stc, np.nan)
    return out


# ---------------------------------------------------------------------------------------------------------------
# 块与块之间的协方差
# ---------------------------------------------------------------------------------------------------------------
def pair_stats(a: np.ndarray, b: np.ndarray):
    """a、b：同一批账号在块 j 与块 j+k 的值（已去掉 NaN）。返回 (账号数，协方差的无偏估计)。"""
    n = len(a)
    if n < 3:
        return n, np.nan
    return n, float(((a - a.mean()) * (b - b.mean())).sum() / (n - 1))


def lag_table(M: np.ndarray, Mb: np.ndarray | None = None, lags: range | None = None, rows: np.ndarray | None = None, jrange: tuple[int, int] | None = None) -> list[dict]:
    """M (账号, 块)：对每个间隔 k，对所有块对 (j, j+k)、所有两块都有效的账号：协方差 Cov(M[:, j], Mb[:, j+k])（Mb 默认 = M）。
    合并：按（账号数 − 1）加权平均各块对的协方差。rows：只用这些账号；jrange = (j 最小, j 最大)：只用起点块 j 在这个范围里的块对。"""
    if Mb is None:
        Mb = M
    if rows is not None:
        M, Mb = M[rows], Mb[rows]
    J = M.shape[1]
    if lags is None:
        lags = range(0, J)
    out = []
    for k in lags:
        num, den, npairs, nobs = 0.0, 0.0, 0, 0
        for j in range(0, J - k if k >= 0 else J):
            if jrange is not None and not (jrange[0] <= j <= jrange[1]):
                continue
            j2 = j + k
            if j2 < 0 or j2 >= J:
                continue
            m = ~np.isnan(M[:, j]) & ~np.isnan(Mb[:, j2])
            n, cv = pair_stats(M[m, j], Mb[m, j2])
            if n < 3 or np.isnan(cv):
                continue
            num += (n - 1) * cv
            den += n - 1
            npairs += 1
            nobs += n
        out.append(dict(lag=k, cov=(num / den if den > 0 else np.nan), pairs=npairs, obs=nobs))
    return out


def jackknife_lag(M: np.ndarray, Mb: np.ndarray | None, lags: range, groups: np.ndarray, ngroups: int, jrange: tuple[int, int] | None = None) -> np.ndarray:
    """删掉一组账号的刀切法标准误（按账号分组）。返回每个间隔的标准误。"""
    full = np.array([r["cov"] for r in lag_table(M, Mb, lags, jrange=jrange)])
    reps = []
    for g in range(ngroups):
        rows = np.flatnonzero(groups != g)
        reps.append([r["cov"] for r in lag_table(M, Mb, lags, rows=rows, jrange=jrange)])
    reps = np.array(reps)
    ok = ~np.isnan(reps)
    n = ok.sum(0)
    mean = np.nanmean(reps, 0)
    var = np.nansum((reps - mean) ** 2, 0) * (n - 1) / np.maximum(n, 1)
    se = np.sqrt(var)
    se[full != full] = np.nan
    return se


def balanced_matrix(M: np.ndarray, J: int) -> tuple[np.ndarray, int]:
    """前 J 块都有效的账号的块协方差矩阵 (J, J) 与账号数。"""
    ok = ~np.isnan(M[:, :J]).any(1)
    X = M[ok, :J]
    X = X - X.mean(0)
    return (X.T @ X) / (len(X) - 1), int(ok.sum())
