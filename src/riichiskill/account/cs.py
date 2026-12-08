"""随时有效区间（confidence sequence）的两种参考实现（SIM-1）。

公式来源（2026-12-03 通过 ar5iv 网页版阅读原文核对；只阅读，没有保存文件）：

一、渐近版 —— Waudby-Smith, Arbour, Sinha, Kennedy, Ramdas，
    "Time-uniform central limit theory and asymptotic confidence sequences"，arXiv:2103.06476
    （Annals of Statistics 2024）。
  * 独立同分布情形：Theorem 2.2，Eq. (12)（高斯混合渐近 CS）：
        μ̂_t ± σ̂_t · sqrt( 2 (t ρ² + 1) / (t² ρ²) · log( sqrt(t ρ² + 1) / α ) ),
    其中 μ̂_t 是前 t 个观测的样本均值，σ̂_t² = (1/t) Σ Y_i² - μ̂_t²。
  * 本模块实现的是鞅/条件均值形式：Proposition 2.5，Eq. (23)：
        μ̂_t ± sqrt( 2 (t σ̂_t² ρ² + 1) / (t² ρ²) · log( sqrt(t σ̂_t² ρ² + 1) / α ) ),
    它是“条件均值的累计平均 μ̃_t = (1/t) Σ E(Y_i | Y_1..Y_{i-1})”的 (1-α) 渐近 CS
    （条件 L-1：累计条件方差趋于无穷；L-2：林德伯格型一致可积；L-3：σ̂_t² 与条件方差的累计平均之比趋于 1）。
    两式一致：令 ρ' = σ̂ρ，Eq. (23) 即 σ̂·sqrt(2(tρ'²+1)/(t²ρ'²)·log(sqrt(tρ'²+1)/α))，与 Eq. (12) 同形。
  * 渐近 CS 的含义（Definition 2.1）：它与某个（通常未知的）非渐近 (1-α)-CS 的半宽之比几乎必然趋于 1；
    “延迟起点”形式（Theorem 2.8，Eq. (29)–(31)）：lim_{m→∞} P(∀ t ≥ m, μ̃_t ∈ C_t(m)) = 1-α。
    所以只在 t ≥ m 之后才宣称覆盖；本模块的“曾经不覆盖”检查从 m_start 起算。
  * ρ 的取法：ρ 是预先给定的常数，只决定边界在哪个时刻最紧，不影响渐近有效性。原文说明用 Appendix B.2
    调参（图 2 用 t*=500 的“精确解”），Eq. (28) 给出延迟起点的取法 ρ_m = ρ(σ̂_m² m log(m∨e))。
    我读到的网页版没有附录 B.2 的正文，所以这里不照抄原文的近似式，而是直接求“在 t* 时刻使边界最窄”的 ρ：
    令 s = t*ρ'²（ρ' 为标准化尺度），对边界 (2/t*)((s+1)/s) log(sqrt(s+1)/α) 求导得
        s = -2 log α + log(1 + s)，
    用不动点迭代解出 s*，ρ' = sqrt(s*/t*)，原始尺度 ρ = ρ'/σ_ref，σ_ref 取该成绩类型的合并标准差（对每个账号是同一个常数）。
    -2 log α + log(-2 log α + 1) 是这个方程的一阶近似。

二、有界变量的经验伯恩斯坦版 —— Waudby-Smith & Ramdas，"Estimating means of bounded random variables
    by betting"，arXiv:2010.09686（JRSSB 2024），Theorem 2（predictable plug-in empirical Bernstein，PrPl-EB）：
    对取值于 [0,1]、条件均值为 μ 的观测 X_t 和可预测的 λ_t ∈ (0,1)，
        C_t = ( Σ λ_i X_i / Σ λ_i ) ± ( log(2/α) + Σ v_i ψ_E(λ_i) ) / Σ λ_i
    是 μ 的 (1-α) 随时有效区间；这些区间的逐步交集也是有效的 CS。
        v_i = 4 (X_i - μ̂_{i-1})²，     ψ_E(λ) = ( -log(1-λ) - λ ) / 4      （Eq. (14)），
        λ_t = min{ sqrt( 2 log(2/α) / (σ̂²_{t-1} t log(1+t)) ), c }          （Eq. (15)），
        σ̂_t² = ( 1/4 + Σ_{i≤t} (X_i - μ̂_i)² ) / (t+1)，  μ̂_t = ( 1/2 + Σ_{i≤t} X_i ) / (t+1)，
        c ∈ (0,1)，原文建议 1/2 或 3/4，这里取 1/2（μ̂_0 = 1/2，σ̂_0² = 1/4）。
    取值在 [lo, hi] 的变量先线性缩放到 [0,1]，区间再线性换回。
  * 原文假设条件均值恒为 μ；模拟里同桌对手不同使每局事前期望名次有微小差异，
    覆盖率因此对“恒定均值”的偏离是否敏感，由实验 2 的“真值取累计条件均值/取固定水平”两种口径一并报告。
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit


def asymp_rho_std(t_star: float, alpha: float = 0.05) -> float:
    """标准化尺度下，使高斯混合边界在 t_star 时最窄的 ρ'：s = -2 log α + log(1+s)，ρ' = sqrt(s/t_star)。"""
    s = -2.0 * math.log(alpha)
    for _ in range(200):
        s_new = -2.0 * math.log(alpha) + math.log1p(s)
        if abs(s_new - s) < 1e-14:
            break
        s = s_new
    return math.sqrt(s / t_star)


def asymp_rho(t_star: float, sigma_ref: float, alpha: float = 0.05) -> float:
    """原始尺度的 ρ = ρ'/σ_ref。"""
    return asymp_rho_std(t_star, alpha) / sigma_ref


@njit(cache=True)
def asymp_halfwidth(t, var, rho, alpha):
    """Eq. (23) 的半宽。"""
    r2 = rho * rho
    return math.sqrt(2.0 * (t * var * r2 + 1.0) / (t * t * r2) * math.log(math.sqrt(t * var * r2 + 1.0) / alpha))


@njit(cache=True)
def asymp_cs_scan(x, offsets, rho, alpha, m_start, truth_path):
    """逐账号扫描渐近 CS。返回 (终点区间下界, 上界, 曾经不覆盖标记)。

    曾经不覆盖标记：对 t = m_start..n，只要有一个 t 使 |μ̂_t - truth_path[t]| > 半宽即为 1；
    记录不足 max(m_start,2) 局的账号标记为 -1（不适用），区间为 nan。
    truth_path[j] 是该账号到第 j 局为止的“条件均值累计平均”（或固定真值）。
    """
    A = len(offsets) - 1
    lo = np.full(A, np.nan)
    hi = np.full(A, np.nan)
    miss = np.full(A, -1, np.int8)
    mm = max(m_start, 2)
    for i in range(A):
        a = offsets[i]
        n = offsets[i + 1] - a
        if n < mm:
            continue
        S = 0.0
        Q = 0.0
        flag = 0
        for t in range(1, n + 1):
            v = x[a + t - 1]
            S += v
            Q += v * v
            if t >= mm:
                mu = S / t
                var = Q / t - mu * mu
                if var < 0.0:
                    var = 0.0
                w = asymp_halfwidth(t, var, rho, alpha)
                if abs(mu - truth_path[a + t - 1]) > w:
                    flag = 1
                if t == n:
                    lo[i] = mu - w
                    hi[i] = mu + w
        miss[i] = flag
    return lo, hi, miss


@njit(cache=True)
def eb_cs_scan(x, offsets, lo_b, hi_b, alpha, c, m_start, truth_path):
    """逐账号扫描 PrPl-EB 随时有效区间（x 取值于 [lo_b, hi_b]）。

    返回 (终点区间下界, 上界, 终点宽度, 曾经不覆盖标记)。终点区间取各步区间的逐步交集（原文说明它也是有效 CS），
    并与 [lo_b, hi_b] 取交；“曾经不覆盖”按各步原始区间 C_t（未取交集）检查 t = m_start..n，
    交集区间被某个 C_t 漏掉的事件与此相同。不足 max(m_start,1) 局的账号标记 -1。
    """
    A = len(offsets) - 1
    lo = np.full(A, np.nan)
    hi = np.full(A, np.nan)
    wid = np.full(A, np.nan)
    miss = np.full(A, -1, np.int8)
    span = hi_b - lo_b
    la = math.log(2.0 / alpha)
    for i in range(A):
        a = offsets[i]
        n = offsets[i + 1] - a
        if n < max(m_start, 1):
            continue
        mu_prev = 0.5
        sig2_prev = 0.25
        sx = 0.0
        sdev = 0.0
        s_lx = 0.0
        s_l = 0.0
        s_v = 0.0
        run_lo = 0.0
        run_hi = 1.0
        flag = 0
        for t in range(1, n + 1):
            X = (x[a + t - 1] - lo_b) / span
            lam = math.sqrt(2.0 * la / (sig2_prev * t * math.log(1.0 + t)))
            if lam > c:
                lam = c
            v = 4.0 * (X - mu_prev) * (X - mu_prev)
            psi = (-math.log(1.0 - lam) - lam) / 4.0
            s_lx += lam * X
            s_l += lam
            s_v += v * psi
            cen = s_lx / s_l
            half = (la + s_v) / s_l
            cl = cen - half
            ch = cen + half
            if cl > run_lo:
                run_lo = cl
            if ch < run_hi:
                run_hi = ch
            sx += X
            mu_t = (0.5 + sx) / (t + 1.0)
            sdev += (X - mu_t) * (X - mu_t)
            sig2_prev = (0.25 + sdev) / (t + 1.0)
            mu_prev = mu_t
            if t >= max(m_start, 1):
                tr = (truth_path[a + t - 1] - lo_b) / span
                if tr < cl or tr > ch:
                    flag = 1
        lo[i] = lo_b + span * run_lo
        hi[i] = lo_b + span * run_hi
        wid[i] = hi[i] - lo[i]
        miss[i] = flag
    return lo, hi, wid, miss
