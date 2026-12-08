"""IND-1b：结构模型。所有窗口长度共用一套少量参数。

潜在水平（每个半庄的真实期望得分，减去人群平均）
    θ(t) = a + u1(t) + u2(t) + z(t)
    a  ：账号持续的真实实力，方差 τ²
    u1 ：短期的漂移，一阶自回归（OU）过程，方差 ω1²，相关长度 ℓ1 个半庄
    u2 ：长期的漂移，OU 过程，方差 ω2²，相关长度 ℓ2 个半庄
    z  ：账号开头的偏离，z(t) = ζ·exp(−t/ℓ0)，ζ 的方差 ξ²（越往后越小，只影响开头）
块平均：区间 I 里半庄的平均 Θ_I = mean θ(t)；观测 c̄_I = μ_I + Θ_I + e_I，e_I 的方差 = s²/n_I（n_I = 区间里有修正项的半庄数）。
全部协方差都有解析式（区间平均的 OU 协方差），区间可以任意长短，只要互不重叠。

技术分（有技术分的前几个块）：t̄_I = ν_g + h0·a + h1·u1 + h2·u2 + (技术分自己的持续部分 g′，方差 σg²) + (自己的短期部分 v，方差 νv²，与 u1 同一个相关长度) + 噪声 e^t（方差 σt²/n_I），
并且同一批半庄上的技术分噪声与成绩噪声有协方差 σtc/n_I。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

LMIN = 1e-5          # 衰减率下限（相关长度上限 1e5 个半庄）
LMAX = 5.0


# ---------------------------------------------------------------------------------------------------------------
# 区间平均的 OU 协方差
# ---------------------------------------------------------------------------------------------------------------
def _q(n: np.ndarray, L: float) -> np.ndarray:
    """(1 − φⁿ) ÷ (1 − φ)，φ = exp(−L)。"""
    return np.expm1(-n * L) / np.expm1(-L)


def ou_cross(L: float, s_a, n_a, s_b, n_b) -> np.ndarray:
    """单位方差、衰减率 L 的 OU 过程（相关 exp(−L·|间隔|)）在区间 a 与区间 b 的平均之间的协方差。
    区间 a = 半庄 s_a+1 .. s_a+n_a；数组按广播规则（a 的形状 (p,1)，b 的形状 (1,q)）。两区间必须不重叠，或者完全相同。"""
    s_a, n_a, s_b, n_b = (np.asarray(x, dtype=np.float64) for x in (s_a, n_a, s_b, n_b))
    s_a, n_a, s_b, n_b = np.broadcast_arrays(s_a, n_a, s_b, n_b)
    out = np.full(s_a.shape, np.nan)
    after = s_b >= s_a + n_a
    before = s_a >= s_b + n_b
    same = (s_a == s_b) & (n_a == n_b)
    if (~(after | before | same)).any():
        raise ValueError("区间重叠但不相同")
    qa, qb = _q(n_a, L), _q(n_b, L)
    # b 在 a 之后（不属于这种情形的元素在 np.where 里被丢弃；它们的指数可能溢出，只是被丢弃的中间值，所以关掉溢出警告）
    with np.errstate(over="ignore", invalid="ignore"):
        gap = s_b + 1.0 - s_a - n_a
        out = np.where(after, np.exp(-L * gap) * qa * qb / (n_a * n_b), out)
        gap2 = s_a + 1.0 - s_b - n_b
        out = np.where(before & ~after, np.exp(-L * gap2) * qa * qb / (n_a * n_b), out)
        phi = np.exp(-L)
        V = (n_a * (1.0 + phi) - 2.0 * phi * qa) / (n_a ** 2 * (-np.expm1(-L)))
        out = np.where(same & ~after & ~before, V, out)
    return out


def decay_mean(L0: float, s, n) -> np.ndarray:
    """区间里 exp(−L0·t) 的平均（t = 半庄序号从 1 起数）。"""
    s, n = np.asarray(s, np.float64), np.asarray(n, np.float64)
    return np.exp(-L0 * (s + 1.0)) * _q(n, L0) / n


@dataclass
class Par:
    """结果模型的参数。长度单位 = 半庄。mu = 人群平均路径（按 100 个半庄一块的序号，最后一个值沿用到更后面）。
    f = 块平均噪声方差的放大比例：噪声方差 = (1 + f) × s² ÷ n（相邻半庄的噪声有很小的正相关时 f > 0）。"""
    tau2: float = 14.0
    w1: float = 10.0
    l1: float = 150.0
    w2: float = 3.0
    l2: float = 3000.0
    xi2: float = 10.0
    l0: float = 80.0
    f: float = 0.0
    mu: np.ndarray = field(default_factory=lambda: np.zeros(1))

    NAMES = ("tau2", "w1", "l1", "w2", "l2", "xi2", "l0", "f")

    def vec(self) -> np.ndarray:
        return np.r_[np.log([self.tau2, self.w1, self.l1, self.w2, self.l2, self.xi2, self.l0]), self.f]

    @staticmethod
    def from_vec(v: np.ndarray, mu: np.ndarray | None = None) -> "Par":
        t, w1, l1, w2, l2, x, l0 = np.exp(v[:7])
        return Par(float(t), float(w1), float(l1), float(w2), float(l2), float(x), float(l0), float(v[7]), mu if mu is not None else np.zeros(1))

    def pop_var(self, t: float = 1e9) -> float:
        """时刻 t 的潜在水平的人群方差（不含噪声）。"""
        return self.tau2 + self.w1 + self.w2 + self.xi2 * np.exp(-2.0 * t / self.l0)

    def as_dict(self) -> dict:
        d = {k: float(getattr(self, k)) for k in self.NAMES}
        d["mu"] = [float(x) for x in self.mu]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Par":
        return Par(**{k: float(d[k]) for k in Par.NAMES}, mu=np.asarray(d["mu"], np.float64))


def mu_of(par_mu: np.ndarray, s, n, B: int = 100) -> np.ndarray:
    """区间 (s, n) 上人群平均路径的平均（路径按 B 个半庄一块）。"""
    s = np.atleast_1d(np.asarray(s, np.int64))
    n = np.atleast_1d(np.asarray(n, np.int64))
    J = len(par_mu)
    out = np.empty(len(s))
    for i in range(len(s)):
        t = np.arange(s[i], s[i] + n[i])
        out[i] = par_mu[np.minimum(t // B, J - 1)].mean()
    return out


def kernel_c(par: Par, s_a, n_a, s_b=None, n_b=None) -> np.ndarray:
    """成绩潜在水平的区间平均之间的协方差矩阵（a 的区间对 b 的区间）；b 省略 = 与自己。"""
    s_a, n_a = np.asarray(s_a, np.float64), np.asarray(n_a, np.float64)
    if s_b is None:
        s_b, n_b = s_a, n_a
    s_b, n_b = np.asarray(s_b, np.float64), np.asarray(n_b, np.float64)
    K = np.full((len(s_a), len(s_b)), par.tau2)
    K += par.w1 * ou_cross(1.0 / par.l1, s_a[:, None], n_a[:, None], s_b[None, :], n_b[None, :])
    K += par.w2 * ou_cross(1.0 / par.l2, s_a[:, None], n_a[:, None], s_b[None, :], n_b[None, :])
    L0 = 1.0 / par.l0
    K += par.xi2 * np.outer(decay_mean(L0, s_a, n_a), decay_mean(L0, s_b, n_b))
    return K


# ---------------------------------------------------------------------------------------------------------------
# 分块：一个账号的 G 个半庄怎么分成块
# ---------------------------------------------------------------------------------------------------------------
def partition(G: int, B: int = 100, q: int = 25, min_tail: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """前 100 个半庄切成每块 q 个（不足的余数单独一块，至少 min_tail 个才要），之后每块 B 个，最后的余数至少 min_tail 个才单独成块。返回 (起点, 长度)。"""
    starts, lens = [], []
    e = min(G, B)
    t = 0
    while t + q <= e:
        starts.append(t); lens.append(q); t += q
    if e - t >= min_tail:
        starts.append(t); lens.append(e - t)
    if G > B:
        t = B
        while t + B <= G:
            starts.append(t); lens.append(B); t += B
        if G - t >= min_tail:
            starts.append(t); lens.append(G - t)
    return np.array(starts, np.int64), np.array(lens, np.int64)


# ---------------------------------------------------------------------------------------------------------------
# 后验
# ---------------------------------------------------------------------------------------------------------------
def floor_sd(par: Par, n_valid: float, s2: float) -> float:
    """结构下限：√(1 ÷ (1/τ² + n/s²))。持续部分 a 的后验标准差即使把全部漂移分量都告诉模型，也不会比这个小；
    成绩 = a + 漂移 + 噪声，所以含 a 的任何目标（接着的水平、整段记录的平均水平）的后验标准差都不可能更小。"""
    return float(np.sqrt(1.0 / (1.0 / par.tau2 + n_valid / s2)))


def posterior_c(par: Par, s, n, cbar, ncnt, s2: float, mu_obs=None, targets=None, assert_floor: bool = True) -> dict:
    """只用成绩记录的后验。
    s、n：块的起点与长度；cbar：块平均（修正后成绩）；ncnt：块里有修正项的半庄数（噪声方差 = s²/ncnt）；s2：这个账号用的账号内方差（每个半庄）。
    targets：dict 名称 → (起点, 长度) 或 ('rec',)。返回每个目标的 (均值（含人群平均路径）, 后验标准差, 先验标准差) 以及 n_valid、floor。"""
    s = np.asarray(s, np.int64); n = np.asarray(n, np.int64)
    K = kernel_c(par, s, n)
    nz = np.asarray(ncnt, np.float64)
    A = K + np.diag(s2 * (1.0 + par.f) / nz)
    mu_o = mu_of(par.mu, s, n) if mu_obs is None else mu_obs
    cf = cho_factor(A, lower=True)
    r = cho_solve(cf, np.asarray(cbar, np.float64) - mu_o)
    n_valid = float(nz.sum())
    out = dict(n_valid=n_valid, floor=floor_sd(par, n_valid, s2))
    for name, tg in (targets or {}).items():
        if tg[0] == "rec":
            w = n / n.sum()
            kT = K @ w
            kTT = float(w @ K @ w)
            mT = float(w @ mu_o)
        else:
            sT, nT = int(tg[0]), int(tg[1])
            kT = kernel_c(par, s, n, [sT], [nT])[:, 0]
            kTT = float(kernel_c(par, [sT], [nT])[0, 0])
            mT = float(mu_of(par.mu, [sT], [nT])[0])
        v = kTT - float(kT @ cho_solve(cf, kT))
        m = mT + float(kT @ r)
        d = float(np.sqrt(max(v, 1e-12)))
        if assert_floor and d < out["floor"] - 1e-9:
            raise AssertionError(f"后验标准差 {d:.4f} 小于结构下限 {out['floor']:.4f}（目标 {name}）")
        out[name] = dict(m=m, d=d, prior_sd=float(np.sqrt(kTT)), prior_m=mT)
    return out
