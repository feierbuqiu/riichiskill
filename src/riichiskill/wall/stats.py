"""整山检验的统计量与零分布（纯 numpy / scipy）。

零假设 H0：每局的 136 枚牌是 136 个不同实物（或 34 种牌各 4 枚的多重集）的均匀随机排列，不同局互相独立。

推导要点（各函数的文档里给出结果）：
1. 位置 × 类别表（每行和 = N，每列和 = N · 类大小）。用 E_c = N · m_c / 136 作期望，Pearson 统计量 T 的均值精确等于
   136 · (k − 1)，其渐近分布是 (136/135) · χ²(135 · (k − 1))：协方差算子是 (136/135) · Q ⊗ P，其中 Q 是 136 个位置上
   的零和投影（秩 135），P 是类别方向上的 (I − √π√πᵀ)（秩 k − 1）。每一行（单个位置）的统计量是普通多项分布的 χ²(k − 1)；
   每一列（单个类别在 136 个位置上的分布）的统计量是 ((136 − m_c)/135) · χ²(135)。
2. 位置对表：位置 i、j 的两枚牌属于同一类的概率 q = Σ m(m−1) / (136 · 135)；与第三个位置共享一个位置的两个对子的协方差
   cov_ov = q3 − q²（q3 = Σ m(m−1)(m−2) / (136·135·134)）；不相交的两个对子的协方差 cov_dj = q22 − q²。
3. 置换零假设（向听数）：每局四副手牌的向听数多重集不变，分到四个块的方式均匀随机。
"""
from __future__ import annotations

from math import comb

import numpy as np
from scipy import stats as sps

N_TILES = 136
RED_IDS = (16, 52, 88)


# ---------------------------------------------------------------------------
# 类别
# ---------------------------------------------------------------------------

def type_sizes(level: str) -> np.ndarray:
    """各类别里的牌数。id136：136 个 1；type34：34 个 4；type37：31 个 4、3 个 3（五万五筒五索的非赤牌）、3 个 1（赤五）。"""
    if level == "id136":
        return np.ones(136, float)
    if level == "type34":
        return np.full(34, 4.0)
    if level == "type37":
        m = np.full(37, 4.0)
        for t in (4, 13, 22):
            m[t] = 3.0
        m[34:] = 1.0
        return m
    raise ValueError(level)


def collapse_pos_tile(pos_tile: np.ndarray, level: str) -> np.ndarray:
    """把位置 × 实物编号（136 × 136）合并成位置 × 类别。"""
    pt = np.asarray(pos_tile)
    if level == "id136":
        return pt.copy()
    t34 = pt.reshape(136, 34, 4).sum(2)
    if level == "type34":
        return t34
    out = np.zeros((136, 37), pt.dtype)
    out[:, :34] = t34
    for k, rid in enumerate(RED_IDS):
        out[:, 34 + k] = pt[:, rid]
        out[:, rid // 4] -= pt[:, rid]
    return out


# ---------------------------------------------------------------------------
# 位置 × 类别
# ---------------------------------------------------------------------------

def pearson_pos_cat(O: np.ndarray, mult: np.ndarray) -> dict:
    """O：(136, k) 位置 × 类别计数（每行之和 N）；mult：各类的牌数（和 136）。"""
    O = np.asarray(O, float)
    mult = np.asarray(mult, float)
    k = len(mult)
    N = float(O[0].sum())
    E = N * mult / N_TILES
    d = O - E
    cell = d * d / E
    rows = cell.sum(1)
    cols = cell.sum(0)
    T = float(rows.sum())
    Tadj = T * 135.0 / 136.0
    df = 135 * (k - 1)
    row_p = sps.chi2.sf(rows, k - 1)
    col_adj = cols * 135.0 / (N_TILES - mult)
    col_p = sps.chi2.sf(col_adj, 135)
    pi = mult / N_TILES
    z = d / np.sqrt(N * pi * (1.0 - pi))[None, :]
    az = np.abs(z)
    imax = np.unravel_index(int(np.argmax(az)), az.shape)
    ncell = az.size
    return dict(
        N=N, k=k, df=df, T=T, T_adj=Tadj, p_upper=float(sps.chi2.sf(Tadj, df)), p_lower=float(sps.chi2.cdf(Tadj, df)),
        row_stat=rows, row_p=row_p, row_df=k - 1, col_stat=cols, col_p=col_p, col_df=135,
        ks_row_p=float(sps.kstest(row_p, "uniform").pvalue), ks_col_p=float(sps.kstest(col_p, "uniform").pvalue),
        n_row_p_lt_001=int((row_p < 0.01).sum()), n_col_p_lt_001=int((col_p < 0.01).sum()),
        max_abs_z=float(az[imax]), max_pos=int(imax[0]), max_cat=int(imax[1]),
        n_cell=ncell, n_abs_z_gt3=int((az > 3).sum()), n_abs_z_gt4=int((az > 4).sum()),
        exp_abs_z_gt3=ncell * 2 * float(sps.norm.sf(3)), exp_abs_z_gt4=ncell * 2 * float(sps.norm.sf(4)),
        z=z, E=E,
    )


# ---------------------------------------------------------------------------
# 位置对（同类）
# ---------------------------------------------------------------------------

def class_moments(sizes, n: int = N_TILES) -> tuple[float, float, float]:
    """多重集随机排列下，类大小为 sizes 时：
    q       任意两个位置同类的概率；
    cov_ov  两个有一个公共位置的位置对（同类事件）的协方差；
    cov_dj  两个不相交的位置对的协方差。"""
    m = np.asarray(sizes, float)
    q = float((m * (m - 1)).sum() / (n * (n - 1)))
    q3 = float((m * (m - 1) * (m - 2)).sum() / (n * (n - 1) * (n - 2)))
    a = m * (m - 1)
    q22 = float(((m * (m - 1) * (m - 2) * (m - 3)).sum() + a.sum() ** 2 - (a * a).sum()) / (n * (n - 1) * (n - 2) * (n - 3)))
    return q, q3 - q * q, q22 - q * q


def lag_variance(L: int, q: float, cov_ov: float, cov_dj: float, n: int = N_TILES) -> float:
    """每局内 S_L = Σ_p 1[位置 p 与 p+L 同类] 的方差（p = 0..n−L−1）。"""
    nl = n - L
    ov = 2 * max(0, nl - L)
    return nl * q * (1 - q) + ov * cov_ov + (nl * nl - nl - ov) * cov_dj


def pair_family(C: np.ndarray, N: float, sizes, n: int = N_TILES) -> dict:
    """C：(n, n) 上三角，C[i, j] = 位置 i、j 同类的局数。返回逐对 z、家族统计量 Σ z²（均值 = 对数，方差由精确协方差给出，
    用 Satterthwaite 近似算 p）、逐间隔 L 的汇总 z。"""
    C = np.asarray(C, float)
    q, cov_ov, cov_dj = class_moments(sizes, n)
    iu = np.triu_indices(n, 1)
    v = N * q * (1 - q)
    z = np.full((n, n), np.nan)
    z[iu] = (C[iu] - N * q) / np.sqrt(v)
    ncell = len(iu[0])
    nb = 2 * (n - 2)
    nr = ncell - 1 - nb
    rho_ov = cov_ov / (q * (1 - q))
    rho_dj = cov_dj / (q * (1 - q))
    mean = float(ncell)
    var = 2.0 * (ncell + ncell * nb * rho_ov ** 2 + ncell * nr * rho_dj ** 2)
    T = float(np.nansum(z[iu] ** 2))
    c = var / (2.0 * mean)
    nu = mean / c
    lags = []
    for L in range(1, n):
        s = float(np.diagonal(C, L).sum())
        nl = n - L
        ex = N * nl * q
        vl = N * lag_variance(L, q, cov_ov, cov_dj, n)
        lags.append((L, nl, s, ex, vl, (s - ex) / np.sqrt(vl)))
    lags = np.array(lags)
    zl = lags[:, 5]
    return dict(
        q=q, cov_ov=cov_ov, cov_dj=cov_dj, z=z, T=T, mean=mean, var=var, c=c, nu=nu,
        p_upper=float(sps.chi2.sf(T / c, nu)), p_lower=float(sps.chi2.cdf(T / c, nu)),
        lag=lags, max_abs_z_lag=float(np.abs(zl).max()), argmax_lag=int(lags[int(np.argmax(np.abs(zl))), 0]),
        p_lag_bonf=float(min(1.0, 2 * sps.norm.sf(np.abs(zl).max()) * len(zl))),
        n_lag_abs_gt3=int((np.abs(zl) > 3).sum()), n_lag=len(zl),
        n_cell_abs_z_gt3=int((np.abs(z[iu]) > 3).sum()), exp_cell_abs_z_gt3=ncell * 2 * float(sps.norm.sf(3)),
        max_abs_z_cell=float(np.nanmax(np.abs(z[iu]))), ncell=ncell,
    )


# ---------------------------------------------------------------------------
# 向听数：置换零假设
# ---------------------------------------------------------------------------

def merge_small_columns(tab, s1, s2, min_exp: float):
    """把期望数 s1/4 < min_exp 的向听数列并入相邻列（先从最大向听数往小并），返回合并后的 tab、s1、s2 和分组。"""
    V = len(s1)
    used = [v for v in range(V) if s1[v] > 0]
    groups: list[list[int]] = [[v] for v in used]
    while len(groups) > 1:
        e = [sum(s1[v] for v in g) / 4.0 for g in groups]
        j = None
        for i in range(len(groups) - 1, -1, -1):
            if e[i] < min_exp:
                j = i
                break
        if j is None:
            break
        t = j - 1 if j > 0 else 1
        lo, hi = min(j, t), max(j, t)
        groups[lo] = groups[lo] + groups[hi]
        del groups[hi]
    M = np.zeros((V, len(groups)))
    for gi, g in enumerate(groups):
        for v in g:
            M[v, gi] = 1.0
    tab2 = np.asarray(tab, float) @ M
    s1b = np.asarray(s1, float) @ M
    s2b = M.T @ np.asarray(s2, float) @ M
    return tab2, s1b, s2b, groups


def shanten_perm_test(tab, s1, s2, min_exp: float = 50.0) -> dict:
    """tab：(4, V) 各行（块或座位）的向听数计数；s1[v] = Σ_局 c_v；s2[v, w] = Σ_局 c_v c_w。
    返回 Q（二次型）、df（Σ 的秩）、p、逐格 z、期望。"""
    tab2, s1b, s2b, groups = merge_small_columns(tab, s1, s2, min_exp)
    nv = tab2.shape[1]
    D = tab2 - s1b[None, :] / 4.0
    S = np.zeros((4 * nv, 4 * nv))
    for b in range(4):
        for b2 in range(4):
            for v in range(nv):
                for w in range(nv):
                    if b == b2:
                        c = (s1b[v] / 4.0 if v == w else 0.0) - s2b[v, w] / 16.0
                    else:
                        c = s2b[v, w] / 48.0 - (s1b[v] / 12.0 if v == w else 0.0)
                    S[b * nv + v, b2 * nv + w] = c
    ev, U = np.linalg.eigh(S)
    keep = ev > ev.max() * 1e-9
    d = D.reshape(-1)
    proj = U[:, keep].T @ d
    Q = float((proj ** 2 / ev[keep]).sum())
    df = int(keep.sum())
    var_cell = np.diag(S).reshape(4, nv)
    z = D / np.sqrt(var_cell)
    return dict(Q=Q, df=df, p_upper=float(sps.chi2.sf(Q, df)), p_lower=float(sps.chi2.cdf(Q, df)), z=z,
                expected=s1b / 4.0, groups=groups, tab=tab2)


# ---------------------------------------------------------------------------
# 手牌构成的精确分布
# ---------------------------------------------------------------------------

def hand_suit_probs() -> np.ndarray:
    """13 枚手牌里 万 a、筒 b、索 c 枚（字牌 13 − a − b − c 枚）的概率，[a, b, c]。"""
    tot = comb(136, 13)
    P = np.zeros((14, 14, 14))
    for a in range(14):
        for b in range(14 - a):
            for c in range(14 - a - b):
                d = 13 - a - b - c
                P[a, b, c] = comb(36, a) * comb(36, b) * comb(36, c) * comb(28, d) / tot
    return P


def hand_distinct_probs() -> np.ndarray:
    """13 枚手牌里不同牌种数 d 的概率，[d]（d = 0..13）。"""
    dp = [[0] * 14 for _ in range(14)]
    dp[0][0] = 1
    for _ in range(34):
        new = [[0] * 14 for _ in range(14)]
        for t in range(14):
            for d in range(14):
                x = dp[t][d]
                if x == 0:
                    continue
                for k in range(5):
                    if t + k > 13:
                        break
                    nd = d + (1 if k > 0 else 0)
                    if nd > 13:
                        continue
                    new[t + k][nd] += x * comb(4, k)
        dp = new
    tot = comb(136, 13)
    return np.array([dp[13][d] / tot for d in range(14)])


def binned_chi2(O, p, min_exp: float = 20.0) -> dict:
    """已知概率 p 的多项分布的 Pearson χ²：期望数 < min_exp 的格合并成一个尾格（仍不足就并入最小的非尾格）。"""
    O = np.asarray(O, float).reshape(-1)
    p = np.asarray(p, float).reshape(-1)
    N = O.sum()
    E = N * p
    big = E >= min_exp
    Ob = list(O[big])
    Eb = list(E[big])
    if (~big).any():
        ot, et = O[~big].sum(), E[~big].sum()
        if et < min_exp and Eb:
            i = int(np.argmin(Eb))
            Ob[i] += ot
            Eb[i] += et
        else:
            Ob.append(ot)
            Eb.append(et)
    Ob = np.array(Ob)
    Eb = np.array(Eb)
    T = float(((Ob - Eb) ** 2 / Eb).sum())
    df = len(Eb) - 1
    return dict(T=T, df=df, p_upper=float(sps.chi2.sf(T, df)), p_lower=float(sps.chi2.cdf(T, df)), nbin=len(Eb), N=float(N))


# ---------------------------------------------------------------------------
# 骰子
# ---------------------------------------------------------------------------

def dice_tests(tab) -> dict:
    """tab：(6, 6) 骰子 (d0, d1) 的联合计数。"""
    O = np.asarray(tab, float)
    N = O.sum()
    out = {}
    e = N / 36.0
    T = ((O - e) ** 2 / e).sum()
    out["joint_uniform"] = (float(T), 35)
    r = O.sum(1)
    c = O.sum(0)
    out["d0_uniform"] = (float(((r - N / 6) ** 2 / (N / 6)).sum()), 5)
    out["d1_uniform"] = (float(((c - N / 6) ** 2 / (N / 6)).sum()), 5)
    ei = np.outer(r, c) / N
    out["independence"] = (float(((O - ei) ** 2 / ei).sum()), 25)
    s = np.zeros(11)
    for i in range(6):
        for j in range(6):
            s[i + j] += O[i, j]
    ps = np.array([6 - abs(k - 5) for k in range(11)]) / 36.0
    out["sum_triangular"] = (float(((s - N * ps) ** 2 / (N * ps)).sum()), 10)
    res = {}
    for k, (t, df) in out.items():
        res[k] = dict(T=t, df=df, p_upper=float(sps.chi2.sf(t, df)), p_lower=float(sps.chi2.cdf(t, df)))
    res["N"] = float(N)
    return res


# ---------------------------------------------------------------------------
# 相邻小局的逐位置重合
# ---------------------------------------------------------------------------

def consec_summary(row: np.ndarray) -> dict:
    """row = (配对数, Σ m_id, Σ m_id², Σ m_type, Σ m_type²)。同编号位置数 m_id 在零假设下均值 1、方差 1（随机置换的不动点数）；
    同牌种位置数 m_type 的均值 136/34 = 4，方差用样本方差估计。"""
    n, s1, s2, t1, t2 = (float(x) for x in row)
    if n == 0:
        return dict(n=0)
    mi = s1 / n
    vi = s2 / n - mi * mi
    mt = t1 / n
    vt = t2 / n - mt * mt
    return dict(n=int(n), mean_id=mi, var_id=vi, z_id=(mi - 1.0) / np.sqrt(1.0 / n),
                mean_type=mt, var_type=vt, z_type=(mt - 4.0) / np.sqrt(vt / n))
