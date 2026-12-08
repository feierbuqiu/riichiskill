"""IND-1b：结构模型的批量后验与向前看检验（成绩部分）。

一批账号共用同一个窗口长度 N：块的划分（struct.partition(N)）、先验协方差都相同，只有块平均与噪声不同，所以可以整批做线性代数。
"""
from __future__ import annotations

import numpy as np

from .struct import Par, kernel_c, mu_of, partition, floor_sd
from .window import Games
from . import model as M


class Cum:
    """逐半庄的累计和（按账号排好的整张表），用来 O(1) 取任意区间的和与有效个数。"""

    def __init__(self, G: Games):
        c = np.where(G.ok, G.c, 0.0)
        self.Cs = np.r_[0.0, np.cumsum(c)]
        self.Cn = np.r_[0, np.cumsum(G.ok.astype(np.int64))]
        tt = np.where(G.has_t, G.tech, 0.0)
        self.Ct = np.r_[0.0, np.cumsum(tt)]
        self.Ctn = np.r_[0, np.cumsum(G.has_t.astype(np.int64))]
        self.start = G.start
        self.G = G.G
        self.grp = G.grp_acc

    def block(self, idx: np.ndarray, s: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """账号 idx（序号）在半庄区间 [s, s+n) 里的有效个数与平均（无有效半庄 = NaN）。"""
        a = self.start[idx] + s
        b = a + n
        cnt = (self.Cn[b] - self.Cn[a]).astype(np.float64)
        sm = self.Cs[b] - self.Cs[a]
        with np.errstate(invalid="ignore", divide="ignore"):
            return cnt, np.where(cnt > 0, sm / cnt, np.nan)


def _block_t(self, idx: np.ndarray, s: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """技术分：账号 idx 在半庄区间 [s, s+n) 里的有效个数与平均。"""
    a = self.start[idx] + s
    b = a + n
    cnt = (self.Ctn[b] - self.Ctn[a]).astype(np.float64)
    sm = self.Ct[b] - self.Ct[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        return cnt, np.where(cnt > 0, sm / cnt, np.nan)


Cum.block_t = _block_t


def blocks_for(cum: Cum, idx: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """前 N 个半庄的块：返回 (起点, 长度, 有效个数 (账号, 块), 块平均 (账号, 块))。"""
    s, n = partition(N)
    cnt = np.zeros((len(idx), len(s)))
    mean = np.zeros((len(idx), len(s)))
    for j in range(len(s)):
        cnt[:, j], mean[:, j] = cum.block(idx, int(s[j]), int(n[j]))
    return s, n, cnt, mean


def tech_blocks_for(cum: Cum, idx: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """前 N 个半庄的技术分块（与成绩块同一批区间）：返回 (有效个数 (账号, 块), 块平均 (账号, 块))。"""
    s, n = partition(N)
    cnt = np.zeros((len(idx), len(s)))
    mean = np.zeros((len(idx), len(s)))
    for j in range(len(s)):
        cnt[:, j], mean[:, j] = cum.block_t(idx, int(s[j]), int(n[j]))
    return cnt, mean


def floor_sd_t(par: Par, tp, n_c: np.ndarray, n_both: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """有技术分时的结构下限：持续部分 a 的后验精度 ≤ 1/τ² + 只有成绩的半庄的 1/s² + 两者都有的半庄的 [1, λa] Σe⁻¹ [1, λa]'（Σe = 每个半庄成绩噪声与技术分噪声的协方差矩阵）。
    把全部漂移与技术分自己的偏离都当作已知，a 的后验精度只会更高，所以这是含 a 的目标的后验标准差的下限（不放大噪声，取更保守的下界）。"""
    det = s2 * tp.s2t - tp.stc ** 2
    q = (tp.s2t - 2.0 * tp.lam_a * tp.stc + tp.lam_a ** 2 * s2) / np.maximum(det, 1e-9)
    info = 1.0 / par.tau2 + (n_c - n_both) / s2 + n_both * q
    return np.sqrt(1.0 / info)


def posterior_batch_t(par: Par, tp, s: np.ndarray, n: np.ndarray, cbar: np.ndarray, ccnt: np.ndarray, tbar: np.ndarray, tcnt: np.ndarray, grp: np.ndarray, s2: np.ndarray, targets: dict) -> dict:
    """成绩加技术分的后验（做法 3b）。一批账号共用块划分；tbar、tcnt：(账号, 块)；grp：账号的组（0/1，没有技术分 = −1，技术分块都当缺失）。"""
    from .struct_tech import kernel_ct, kernel_tt, nu_index
    nb, J = cbar.shape
    Kcc = kernel_c(par, s, n)
    Kct = kernel_ct(par, tp, s, n, s, n)
    Ktt = kernel_tt(par, tp, s, n)
    mu_o = mu_of(par.mu, s, n)
    badc = ~(ccnt >= 0.5 * n[None, :]) | np.isnan(cbar)
    badt = ~(tcnt >= 0.5 * n[None, :]) | np.isnan(tbar) | (grp[:, None] < 0)
    Jnu = tp.nu.shape[1]
    nuidx = nu_index(s, Jnu)
    g = np.where(grp >= 0, grp, 0)
    nu_ent = tp.nu[g][:, nuidx]                                           # (账号, 块)
    rc = np.where(badc, 0.0, cbar - mu_o[None, :])
    rt = np.where(badt, 0.0, tbar - nu_ent)
    nc = np.where(badc, 1e12, (1.0 + par.f) * s2[:, None] / np.maximum(ccnt, 1.0))
    nt = np.where(badt, 1e12, tp.s2t * (1.0 + tp.ft) / np.maximum(tcnt, 1.0))
    cross = np.where(badc | badt, 0.0, tp.stc * (1.0 + tp.ft) / np.maximum(np.minimum(ccnt, tcnt), 1.0))
    A = np.zeros((nb, 2 * J, 2 * J))
    A[:, :J, :J] = Kcc[None]
    A[:, :J, J:] = Kct[None] + cross[:, :, None] * np.eye(J)[None]
    A[:, J:, :J] = np.transpose(A[:, :J, J:], (0, 2, 1))
    A[:, J:, J:] = Ktt[None]
    idx = np.arange(J)
    A[:, idx, idx] += nc
    A[:, J + idx, J + idx] += nt
    r = np.concatenate([rc, rt], axis=1)
    n_c = np.where(badc, 0.0, ccnt).sum(1)
    n_b = np.where(badc | badt, 0.0, np.minimum(ccnt, tcnt)).sum(1)
    out = dict(n_valid=n_c, n_both=n_b)
    out["floor"] = floor_sd_t(par, tp, n_c, n_b, s2)
    for name, tg in targets.items():
        if tg[0] in ("rec", "w"):
            w = n / n.sum() if tg[0] == "rec" else np.asarray(tg[1], np.float64)       # ("w", 权重向量)：对块平均的任意加权（留出块检验用）
            kc = Kcc @ w
            kt = Kct.T @ w
            kTT = float(w @ Kcc @ w)
            mT = float(w @ mu_o)
        else:
            sT, nT = int(tg[0]), int(tg[1])
            kc = kernel_c(par, s, n, [sT], [nT])[:, 0]
            kt = kernel_ct(par, tp, [sT], [nT], s, n)[0]
            kTT = float(kernel_c(par, [sT], [nT])[0, 0])
            mT = float(mu_of(par.mu, [sT], [nT])[0])
        kT = np.concatenate([kc, kt])
        sol = np.linalg.solve(A, np.stack([r, np.broadcast_to(kT, r.shape)], axis=2))
        m = mT + (sol[:, :, 0] @ kT)
        v = kTT - (sol[:, :, 1] * kT[None, :]).sum(1)
        d = np.sqrt(np.maximum(v, 1e-12))
        out[name] = dict(m=m, d=d, prior_sd=float(np.sqrt(kTT)), prior_m=mT)
        bad_floor = d < out["floor"] - 1e-9
        if bad_floor.any():
            raise AssertionError(f"{int(bad_floor.sum())} 个账号的后验标准差小于结构下限（目标 {name}，做法 3b）")
    return out


def posterior_batch(par: Par, s: np.ndarray, n: np.ndarray, cbar: np.ndarray, cnt: np.ndarray, s2: np.ndarray, targets: dict, min_valid_frac: float = 0.5) -> dict:
    """一批账号（共用块划分）的后验。cbar、cnt：(账号, 块)；缺失的块（有效个数不足 min_valid_frac × 块长）按没有观测处理（噪声取很大）。
    s2：每个账号的账号内方差（长度 = 账号数）。targets：名称 → (起点, 长度)、('rec',) 或 ('w', 权重向量)。返回每个目标的 m、d 数组与 n_valid、floor。"""
    nb, J = cbar.shape
    K = kernel_c(par, s, n)
    mu_o = mu_of(par.mu, s, n)
    bad = ~(cnt >= min_valid_frac * n[None, :]) | np.isnan(cbar)
    cb = np.where(bad, mu_o[None, :], cbar)
    noise = (1.0 + par.f) * s2[:, None] / np.maximum(cnt, 1.0)
    noise = np.where(bad, 1e12, noise)
    A = K[None, :, :] + noise[:, :, None] * np.eye(J)[None, :, :]
    r = cb - mu_o[None, :]
    out = dict(n_valid=np.where(bad, 0.0, cnt).sum(1))
    out["floor"] = np.sqrt(1.0 / (1.0 / par.tau2 + out["n_valid"] / s2))
    for name, tg in targets.items():
        if tg[0] in ("rec", "w"):
            w = n / n.sum() if tg[0] == "rec" else np.asarray(tg[1], np.float64)       # ("w", 权重向量)：对块平均的任意加权（留出块检验用）
            kT = K @ w
            kTT = float(w @ K @ w)
            mT = float(w @ mu_o)
        else:
            kT = kernel_c(par, s, n, [int(tg[0])], [int(tg[1])])[:, 0]
            kTT = float(kernel_c(par, [int(tg[0])], [int(tg[1])])[0, 0])
            mT = float(mu_of(par.mu, [int(tg[0])], [int(tg[1])])[0])
        sol = np.linalg.solve(A, np.stack([r, np.broadcast_to(kT, r.shape)], axis=2))     # (账号, 块, 2)
        m = mT + (sol[:, :, 0] @ kT)
        v = kTT - (sol[:, :, 1] * kT[None, :]).sum(1)
        d = np.sqrt(np.maximum(v, 1e-12))
        out[name] = dict(m=m, d=d, prior_sd=float(np.sqrt(kTT)), prior_m=mT)
        bad_floor = d < out["floor"] - 1e-9
        if bad_floor.any():
            raise AssertionError(f"{int(bad_floor.sum())} 个账号的后验标准差小于结构下限（目标 {name}）")
    return out


def z_stats(o: np.ndarray, m: np.ndarray, sd: np.ndarray) -> dict:
    """区间 m ± z·sd 覆盖 o 的比例（50、80、95）、z 的均值与标准差、校准斜率。"""
    cov = M.coverage(o, m, sd)
    sl = M.pred_slope(o, m, sd)
    cov.update(slope=sl["slope"], slope_se=sl["slope_se"])
    return cov


# ---------------------------------------------------------------------------------------------------------------
# 账号内方差随水平
# ---------------------------------------------------------------------------------------------------------------
def fit_s2_level(G: Games, idx_train: np.ndarray, pop_var: float, f: float, min_games: int = 60) -> dict:
    """账号内方差 s² 随真实水平的线性关系 s²(水平) = a0 + b × (水平 − L0)。
    估法（避开“样本均值与样本方差机械相关”）：每个账号的半庄按位置奇偶拆成两半，奇数位置的均值给水平的代理（按结构的可靠度向人群均值收缩，Berkson 型，回归斜率不被衰减），
    偶数位置的样本方差当因变量；用偶数位置的自由度加权做一元回归。idx_train：用来估的账号序号。"""
    odd = (G.pos % 2 == 1) & G.ok
    even = (G.pos % 2 == 0) & G.ok
    c = np.where(G.ok, G.c, 0.0)
    n_o, s_o = G.acount(odd), G.asum(odd, c)
    n_e, s_e, ss_e = G.acount(even), G.asum(even, c), G.asum(even, c ** 2)
    sel = np.zeros(G.n_acc, bool)
    sel[idx_train] = True
    sel &= (G.G >= min_games) & (n_o >= 20) & (n_e >= 20)
    xo = s_o[sel] / n_o[sel]
    wdf = n_e[sel] - 1.0
    s2e = (ss_e[sel] - s_e[sel] ** 2 / n_e[sel]) / wdf
    L0 = float(np.average(xo, weights=wdf))
    s2_guess = float(np.average(s2e, weights=wdf))
    k = pop_var / (pop_var + (1.0 + f) * s2_guess / n_o[sel])
    m = L0 + k * (xo - L0)
    X = np.c_[np.ones(len(m)), m - L0]
    W = wdf
    beta = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (W * s2e))
    res = s2e - X @ beta
    # 三明治标准误
    bread = np.linalg.inv(X.T @ (X * W[:, None]))
    meat = (X * (W * res)[:, None]).T @ (X * (W * res)[:, None])
    se = np.sqrt(np.diag(bread @ meat @ bread))
    return dict(a0=float(beta[0]), b=float(beta[1]), L0=L0, se_a0=float(se[0]), se_b=float(se[1]), n_acc=int(sel.sum()), s2_pooled=s2_guess)


def s2_of(sl: dict, level, floor_frac: float = 0.5) -> np.ndarray:
    """按水平给账号内方差；不低于 a0 的 floor_frac 倍。"""
    v = sl["a0"] + sl["b"] * (np.asarray(level, np.float64) - sl["L0"])
    return np.maximum(v, floor_frac * sl["a0"])
