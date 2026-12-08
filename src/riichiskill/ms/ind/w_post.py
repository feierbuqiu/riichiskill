"""IND-3 第二步：窗口水平的后验（正态–正态）与两人比较的把握。

窗口水平 L（账号在该段记录里的平均水平）。先验 L ~ N(μ, V)（同样长度记录的人群，取自 w_pop 的平滑表）；
观测 x̄ | L ~ N(L, s²/n)，s² = 账号内方差的人群值（每个修正口径一个数），n = 窗口里的半庄数。
  R = V ÷ (V + s²/n)（真实差距被看到的比例）；后验均值 = μ + R(x̄ − μ)；后验方差 = V·(s²/n) ÷ (V + s²/n) = (1 − R)V。
  两人比较：把握 = Φ(|后验均值之差| ÷ √(d₁² + d₂²))（两人的后验独立）。
  技术分版：先验 (L, T) ~ N((μ, μ_T), [[V, C], [C, V_T]])；观测 x̄ = L + e₁（方差 s²/n），τ̄ = T + e₂（方差 s_t²/n_t）；L 的后验由二元正态给出。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

Z80, Z95 = norm.ppf(0.9), norm.ppf(0.975)          # 名义 80%、95% 双侧区间的分位数


def post_normal(xbar, n, mu, V, s2):
    """返回 (后验均值, 后验标准差, R)。xbar、n、mu、V、s2 可以是数组（按元素）。"""
    xbar, n, mu, V, s2 = (np.asarray(a, float) for a in (xbar, n, mu, V, s2))
    nv = s2 / n
    R = V / (V + nv)
    m = mu + R * (xbar - mu)
    d = np.sqrt(V * nv / (V + nv))
    return m, d, R


def post_tech(xbar, n, tbar, nt, mu, V, muT, VT, C, s2, s2t, cn=0.0):
    """技术分版的后验（二元正态）。返回 (后验均值, 后验标准差)。要求 V·V_T − C² > 0（调用方把相关系数夹在 ±0.999 内）。
    cn = 得分平均与技术分平均的噪声之间的协方差（同一半庄里技术分与得分的关联；ρ_w·σ_得分·σ_技术分·(共用的半庄数) ÷ (n·n_t)）；默认 0 = 两噪声独立。"""
    xbar, n, tbar, nt, mu, V, muT, VT, C, s2, s2t, cn = (np.asarray(a, float) for a in (xbar, n, tbar, nt, mu, V, muT, VT, C, s2, s2t, cn))
    a = V + s2 / n
    c = VT + s2t / nt
    b = C + cn
    det = a * c - b * b
    k1 = (V * c - C * b) / det
    k2 = (a * C - V * b) / det
    m = mu + k1 * (xbar - mu) + k2 * (tbar - muT)
    var = V - (k1 * V + k2 * C)
    return m, np.sqrt(np.maximum(var, 1e-12))


def clip_corr(C, V, VT, r=0.999):
    """把协方差 C 夹到相关系数 ±r 之内（V、V_T 取正）。"""
    lim = r * np.sqrt(np.maximum(V, 1e-9) * np.maximum(VT, 1e-9))
    return np.clip(C, -lim, lim)


def pair_conf(m1, d1, m2, d2):
    """两个账号的窗口水平，“前者高于后者”的把握（取较大的一方，在 0.5 到 1 之间）。"""
    return norm.cdf(np.abs(np.asarray(m1) - np.asarray(m2)) / np.sqrt(np.asarray(d1) ** 2 + np.asarray(d2) ** 2))


_X = np.linspace(-8.0, 8.0, 16001)
_W = norm.pdf(_X)
_W = _W / _W.sum()


def pair_stats_R(R, thresholds=(0.8, 0.9, 0.95)):
    """人群里随机两人：后验均值之差 ~ N(0, 2Rσ²)，每人后验方差 (1 − R)σ² → 把握 = Φ(|x|·√(R/(1 − R)))，x ~ N(0, 1)。
    返回 (平均把握, {阈值: 把握不低于该阈值的两人所占比例})。R ≤ 0：(0.5, 全 0)；R ≥ 1：(1, 全 1)。"""
    if R <= 0:
        return 0.5, {t: 0.0 for t in thresholds}
    if R >= 1:
        return 1.0, {t: 1.0 for t in thresholds}
    c = norm.cdf(np.abs(_X) * np.sqrt(R / (1.0 - R)))
    return float((c * _W).sum()), {t: float(_W[c >= t].sum()) for t in thresholds}


def games_needed_for_pair_conf(V, s2, target, hi=1e7):
    """平均两人把握达到 target 所需的半庄数（二分；V、s2 同一单位）。"""
    lo_n, hi_n = 1.0, float(hi)
    f = lambda n: pair_stats_R(V / (V + s2 / n))[0]
    if f(hi_n) < target:
        return float("inf")
    for _ in range(80):
        mid = np.sqrt(lo_n * hi_n)
        if f(mid) >= target:
            hi_n = mid
        else:
            lo_n = mid
    return hi_n


def weighted_slope(m, y, W):
    """y 对 m 的最小二乘斜率；W = (账号, K) 权重矩阵（第 0 列全 1 → 点估计；其后重抽样列）。返回长度 K 的斜率数组。
    m、y 与 W 的行一一对应（同一账号可以出现在多行，权重重复使用时先把 W 的行按账号展开）。"""
    sw = W.sum(0)
    sm, sy = m @ W, y @ W
    smm, smy = (m * m) @ W, (m * y) @ W
    return (smy - sm * sy / sw) / (smm - sm * sm / sw)


def weighted_mean(v, W):
    return (v @ W) / W.sum(0)
