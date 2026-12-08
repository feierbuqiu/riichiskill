"""层级正态模型（不含对手项）：经验贝叶斯，先验方差用 REML 估计（SIM-1）。

模型：账号 i 的第 g 局成绩 y_ig ~ N(μ_i, σ_i²)；账号水平 μ_i ~ N(m, τ²)。
账号均值 ȳ_i 的抽样方差 v_i = σ_i² / n_i。于是 ȳ_i ~ N(m, τ² + v_i)（Fay-Herriot / 随机效应元分析形式）。

估计：
1. 噪声方差 σ_i²：用各账号的样本方差 s_i² 向合并方差 s_pool² 收缩，
      σ̂_i² = (ν0 s_pool² + (n_i - 1) s_i²) / (ν0 + n_i - 1)，
   ν0 = nu0（默认 20，伪自由度；局数很少的账号基本用合并方差）。n_i=1 的账号 s_i² 无定义，用合并方差。
2. m 与 τ²：限制极大似然（REML）。固定 w_i = 1/(v_i+τ²)，m̂(τ²) = Σ w_i ȳ_i / Σ w_i，REML 得分
      g(τ²) = -Σ w_i + (Σ w_i²)/(Σ w_i) + Σ w_i² (ȳ_i - m̂)²，
   解 g(τ²)=0（g 一般随 τ² 递减，用二分法；g(0)≤0 时取 τ²=0）。推导见函数内注释。
3. 后验：B_i = v_i/(v_i+τ²)；后验均值 (1-B_i) ȳ_i + B_i m̂；
   后验方差 (1-B_i) v_i + B_i² Var(m̂)，Var(m̂)=1/Σ w_i（把 m 的估计不确定性算进去；τ² 的不确定性不计）。
   95% 后验区间 = 后验均值 ± 1.96 × 后验标准差。

停手规则只依赖已有战绩时不进入似然函数，所以这个后验在停手规则下仍然是“按所见数据条件化”的后验；
成绩不是正态的（名次只有四个值），正态近似在局数少时较差——覆盖率由模拟核对，不由这里保证。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

Z95 = float(stats.norm.ppf(0.975))


@dataclass
class HierFit:
    m: float                 # 先验均值估计
    tau2: float              # 先验方差估计（REML）
    m_var: float             # m̂ 的方差
    v: np.ndarray            # 各账号均值的抽样方差 σ̂_i²/n_i（n=0 的账号为 nan）
    sigma2: np.ndarray       # 各账号的噪声方差估计
    B: np.ndarray            # 收缩系数
    post_mean: np.ndarray
    post_sd: np.ndarray
    n: np.ndarray

    def interval(self, level: float = 0.95):
        z = float(stats.norm.ppf(0.5 + level / 2.0))
        return self.post_mean - z * self.post_sd, self.post_mean + z * self.post_sd


def shrink_noise_variance(n: np.ndarray, ss: np.ndarray, nu0: float = 20.0) -> tuple[np.ndarray, float]:
    """噪声方差：各账号样本方差向合并方差收缩。返回 (σ̂_i², 合并方差)。n=0 的账号返回 nan。"""
    n = np.asarray(n, dtype=np.float64)
    dfree = np.maximum(n - 1.0, 0.0)
    pooled = float(ss[n >= 2].sum() / dfree[n >= 2].sum())
    s2 = np.where(n >= 2, ss / np.maximum(dfree, 1.0), pooled)
    sigma2 = (nu0 * pooled + dfree * s2) / (nu0 + dfree)
    sigma2 = np.where(n >= 1, sigma2, np.nan)
    return sigma2, pooled


def _reml_score(tau2, ybar, v):
    w = 1.0 / (v + tau2)
    sw = w.sum()
    mhat = (w * ybar).sum() / sw
    return -sw + (w * w).sum() / sw + (w * w * (ybar - mhat) ** 2).sum(), mhat, sw


def reml_tau2(ybar: np.ndarray, v: np.ndarray, max_iter: int = 200) -> tuple[float, float, float]:
    """REML 估计 (τ², m̂, Σw)。

    推导：对数似然（限制）ℓ_R(τ²) = -½Σlog(v_i+τ²) - ½log Σw_i - ½Σ w_i (ȳ_i - m̂)²；
    对 τ² 求导（包络定理，m̂ 处对 m 的导数为 0）得
        ℓ_R' = ½[ -Σw_i + (Σw_i²)/(Σw_i) + Σ w_i² (ȳ_i - m̂)² ] = ½ g(τ²)。
    """
    ok = np.isfinite(ybar) & np.isfinite(v)
    y, vv = ybar[ok], v[ok]
    g0, m0, sw0 = _reml_score(0.0, y, vv)
    if g0 <= 0.0:
        return 0.0, m0, sw0
    hi = max(float(np.var(y)), 1e-8)
    for _ in range(80):
        if _reml_score(hi, y, vv)[0] < 0.0:
            break
        hi *= 2.0
    lo = 0.0
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if _reml_score(mid, y, vv)[0] > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    tau2 = 0.5 * (lo + hi)
    _, mhat, sw = _reml_score(tau2, y, vv)
    return float(tau2), float(mhat), float(sw)


def fit_hier_normal(n: np.ndarray, mean: np.ndarray, ss: np.ndarray, nu0: float = 20.0,
                    tau2: float | None = None) -> HierFit:
    """层级正态（无对手项）。输入是 segment_moments 的输出。tau2 给定时不再估计（用于对照）。"""
    n = np.asarray(n)
    sigma2, _ = shrink_noise_variance(n, ss, nu0)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = sigma2 / n
    v = np.where(n >= 1, v, np.nan)
    ybar = np.where(n >= 1, mean, np.nan)
    if tau2 is None:
        tau2_hat, m_hat, sw = reml_tau2(ybar, v)
    else:
        w = 1.0 / (v[np.isfinite(v)] + tau2)
        sw = float(w.sum())
        m_hat = float((w * ybar[np.isfinite(v)]).sum() / sw)
        tau2_hat = float(tau2)
    with np.errstate(invalid="ignore", divide="ignore"):
        B = v / (v + tau2_hat)
    m_var = 1.0 / sw
    post_mean = (1.0 - B) * ybar + B * m_hat
    post_var = (1.0 - B) * v + B * B * m_var
    return HierFit(m=m_hat, tau2=tau2_hat, m_var=m_var, v=v, sigma2=sigma2, B=B,
                   post_mean=post_mean, post_sd=np.sqrt(post_var), n=n)
