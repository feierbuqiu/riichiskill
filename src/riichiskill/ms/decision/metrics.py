"""MS-3 第三步：指标、账号重抽样、第七节的合并可靠度公式。

指标口径与天凤 DEC-1（riichiskill.decision.evaluate.metrics_from）相同：
  r_obs  = 预测与未来窗平均目标的相关（跨测试账号）；
  rel    = 1 − 未来窗抽样方差的平均 ÷ 未来窗平均目标的方差（ddof = 1）；
  r_true = r_obs ÷ √rel（预测与“真实水平”的相关）；r² = r_true²（真实水平差距里被预测解释的比例）。
账号重抽样：重抽样下标 (B, n)，B = 2000；同一次重抽样下标用于要比较的所有量（配对）。

第七节（docs/阶段一判定标准_v1.md）的合并可靠度：
  τ² = 真实水平的账号间方差，σ² = 单局目标的方差，N = 用来计分的半庄数，ρ² = 打法统计解释的真实水平方差比例，luck = 牌运可扣掉的单局方差比例（天凤得来的 45%，没有在雀魂上量过）；
  后验方差 post = 1 ÷ ( 1 ÷ ((1 − ρ²)·τ²) + N ÷ (σ²·(1 − luck)) )；可靠度 rel = 1 − post ÷ τ²。
  ρ² = 0、luck = 0 时就是只看记录的可靠度 τ² ÷ (τ² + σ²/N)。
  τ² 用矩法：未来窗平均目标的方差 − 抽样方差的平均；σ² 取未来窗里各账号单局方差的平均。
"""
from __future__ import annotations

import numpy as np

B_BOOT = 2000
BOOT_SEED0 = 20261204
LUCK = 0.45


def corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def boot_indices(n: int, seed: int, B: int = B_BOOT) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def _sel(x: np.ndarray, idx):
    return x[None, :] if idx is None else x[idx]


def moments(y, noise, idx=None):
    """重抽样下的 (var_y, mean_noise, rel)。"""
    yb, nb = _sel(y, idx), _sel(noise, idx)
    vary = yb.var(axis=-1, ddof=1)
    mn = nb.mean(axis=-1)
    return vary, mn, 1.0 - mn / vary


def r_obs_true(y, noise, pred, idx=None):
    """(r_obs, r_true)。idx=None 时返回标量，否则长度 B 的数组。预测里有缺失（NaN）的重抽样给 NaN。"""
    yb, pb = _sel(y, idx), _sel(pred, idx)
    _, _, rel = moments(y, noise, idx)
    r = corr_rows(pb, yb)
    r = np.where(np.isnan(pb).any(axis=-1), np.nan, r)
    rt = np.where(rel > 0, r / np.sqrt(np.where(rel > 0, rel, 1.0)), np.nan)
    return (r[0], rt[0]) if idx is None else (r, rt)


def tau_sigma(y, noise, vo, idx=None):
    """τ²（矩法，下限 1e-12）与 σ²（单局方差的平均）。"""
    vary, mn, _ = moments(y, noise, idx)
    tau2 = np.maximum(vary - mn, 1e-12)
    sig2 = _sel(vo, idx).mean(axis=-1)
    return tau2, sig2


def rel_formula(tau2, sig2, N, rho2, luck=0.0):
    """第七节的合并可靠度。rho2 超过 1 时按 0.999 截断；rho2 为 NaN 时给 NaN。"""
    rho2 = np.minimum(np.asarray(rho2, np.float64), 0.999)
    rho2 = np.maximum(rho2, 0.0)
    post = 1.0 / (1.0 / ((1.0 - rho2) * tau2) + N / (sig2 * (1.0 - luck)))
    return 1.0 - post / tau2


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, np.float64)
    a = a[~np.isnan(a)]
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi))) if len(a) else (float("nan"), float("nan"))


def calib_slope(y, pred):
    """y 对预测的回归斜率（1 表示尺度完全对得上）。"""
    p = pred - pred.mean()
    return float((p * (y - y.mean())).sum() / (p * p).sum()) if (p * p).sum() > 0 else float("nan")
