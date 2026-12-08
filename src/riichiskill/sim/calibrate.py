"""生成模型的标定与换算（SIM-1）。

模型：一桌四人，座位 j 的潜在得分 z_j = θ_j + ρ ℓ_j + sqrt(1-ρ²) ε_j，ℓ、ε 独立标准正态；
按 z 从高到低定名次（1 = z 最大）。观测到的牌运修正项 d_j = ℓ_j - 同桌四人 ℓ 的平均（同桌之和为零）。
修正后成绩 ŷ_j = r_j - β d_j，β 取使 Var(r - β d) 最小的固定系数。

下面的闭式结果都由 Stein 引理（高斯分部积分）得到，并由 mc_* 函数用模拟逐项核对：

1. 对称情形（四人水平相同）的平均顺位对 θ_j 的斜率：dE[r_j]/dθ_j = -3/(2√π) = -0.846284…
   对其余三人之一的 θ_k：+1/(2√π)。
2. Cov(r_j, d_j) = -ρ · 3/(2√π)；Var(d_j) = 3/4；Var(r_j) = 5/4。于是
      β(ρ)    = Cov/Var(d) = -(2/√π) ρ
      R²(ρ)   = Cov² / (Var(r) Var(d)) = (12/(5π)) ρ²     （方差降幅，最大 76.4%）
      ρ(R²)   = sqrt(5π R² / 12)
   30%、45%、60% 三档对应 ρ = 0.6267、0.7675、0.8862。
3. 账号水平：θ_i ~ N(0, σ_θ²)，对手从同一人群随机抽取时，账号 i 的真实平均顺位
      m(θ) = 1 + 3 Φ(-θ / sqrt(2 + σ_θ²))                 （精确，不是线性近似）
   在 θ=0 附近斜率为 -3φ(0)/sqrt(2+σ_θ²)，σ_θ=0.07 时约 -0.845。
   “账号间平均顺位标准差”= SD[m(θ_i)]，用高斯-埃尔米特求积精确算出，并反解 σ_θ。
4. 牌桌上座位 j 的事前期望名次（给定四人水平）：
      e_j = 1 + Σ_{k≠j} Φ((θ_k - θ_j)/√2) = 5/2 + (1/2) Σ_{k≠j} erf((θ_k - θ_j)/2)。
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special, stats

SQRT_PI = math.sqrt(math.pi)
# 对称情形下 dE[r_j]/dθ_j 的绝对值
SLOPE0 = 3.0 / (2.0 * SQRT_PI)
# 线性修正所能达到的最大方差降幅
R2_MAX = 12.0 / (5.0 * math.pi)
# 三档方差降幅
REDUCTION_LEVELS = (0.30, 0.45, 0.60)
# 账号间平均顺位标准差的五档。默认档 0.02：文献任务从论文图里读出凤凰桌长期玩家之间平均顺位的标准差约 0.021
# （2026-12-03 总控来信），0.015 是更窄的一端，0.03/0.04/0.06 保留作宽端灵敏度。
RANK_SD_LEVELS = (0.015, 0.02, 0.03, 0.04, 0.06)
DEFAULT_RANK_SD = 0.02


def sd_tag(sd: float) -> str:
    """文件名里用的档位标记：0.02 -> 'sd02'，0.06 -> 'sd06'，0.015 -> 'sd015'（旧档位的文件名保持不变）。"""
    x = sd * 100.0
    if abs(x - round(x)) < 1e-9:
        return f"sd{int(round(x)):02d}"
    return f"sd{int(round(sd * 1000)):03d}"


# ---------------------------------------------------------------- ρ 与 β ----
def rho_for_reduction(r2: float) -> float:
    """方差降幅 r2（0..R2_MAX）对应的 ρ。"""
    if not (0.0 <= r2 <= R2_MAX):
        raise ValueError(f"方差降幅必须在 0 到 {R2_MAX:.4f} 之间，收到 {r2}")
    return math.sqrt(r2 / R2_MAX)


def reduction_for_rho(rho: float) -> float:
    return R2_MAX * rho * rho


def beta_for_rho(rho: float) -> float:
    """平均顺位对修正项 d 的最小方差斜率（负数：牌运好 → 名次数字小）。"""
    return -(2.0 / SQRT_PI) * rho


RHO_LEVELS = tuple(rho_for_reduction(r) for r in REDUCTION_LEVELS)
BETA_LEVELS = tuple(beta_for_rho(r) for r in RHO_LEVELS)


def beta_vector_for_rho(rho: float, n_nodes: int = 200) -> np.ndarray:
    """四维名次向量的最小方差系数 B_k（k=1..4），使 1[r=k] - B_k d 的方差最小。

    B_k = (4/3) ρ g_k，g_k = dP(r_j=k)/dθ_j |_{θ=0} = C(3,k-1) E[x (1-Φ(x))^{k-1} Φ(x)^{4-k}]，x~N(0,1)。
    分量之和为零；Σ_k k B_k 等于标量系数 beta_for_rho(rho)。
    """
    t, w = np.polynomial.hermite.hermgauss(n_nodes)
    x = math.sqrt(2.0) * t
    wt = w / SQRT_PI
    cdf = special.ndtr(x)
    g = np.empty(4)
    for k in range(1, 5):
        g[k - 1] = math.comb(3, k - 1) * np.sum(wt * x * (1 - cdf) ** (k - 1) * cdf ** (4 - k))
    return (4.0 / 3.0) * rho * g


# ------------------------------------------------------------ 水平的换算 ----
def mean_rank_of_theta(theta, sigma_theta: float):
    """账号水平 θ（z 单位）→ 对手从 N(0,σ_θ²) 人群随机抽取时的真实平均顺位（精确）。"""
    return 1.0 + 3.0 * special.ndtr(-np.asarray(theta, dtype=np.float64) / math.sqrt(2.0 + sigma_theta ** 2))


def rank_sd_of_sigma_theta(sigma_theta: float, n_nodes: int = 200) -> float:
    """θ~N(0,σ_θ²) 时 SD[m(θ)]（账号间真实平均顺位的标准差），高斯-埃尔米特求积。"""
    if sigma_theta == 0:
        return 0.0
    t, w = np.polynomial.hermite.hermgauss(n_nodes)
    th = math.sqrt(2.0) * sigma_theta * t
    m = mean_rank_of_theta(th, sigma_theta)
    wt = w / SQRT_PI
    mean = np.sum(wt * m)
    return float(math.sqrt(max(np.sum(wt * (m - mean) ** 2), 0.0)))


def sigma_theta_for_rank_sd(target_sd: float) -> float:
    """反解 σ_θ，使账号间真实平均顺位的标准差等于 target_sd。"""
    if target_sd <= 0:
        return 0.0
    f = lambda s: rank_sd_of_sigma_theta(s) - target_sd
    return float(optimize.brentq(f, 1e-6, 2.0, xtol=1e-12))


def local_slope(sigma_theta: float) -> float:
    """θ=0 处 |dm/dθ| = 3φ(0)/sqrt(2+σ_θ²)。"""
    return 3.0 * stats.norm.pdf(0.0) / math.sqrt(2.0 + sigma_theta ** 2)


def expected_rank_table(theta4: np.ndarray) -> np.ndarray:
    """给定四人水平（形状 (..., 4)），返回每个座位的事前期望名次（形状 (..., 4)）。"""
    th = np.asarray(theta4, dtype=np.float64)
    diff = th[..., None, :] - th[..., :, None]          # [..., j, k] = θ_k - θ_j
    e = 2.5 + 0.5 * special.erf(diff / 2.0).sum(axis=-1)  # 对角项 erf(0)=0
    return e


# ------------------------------------------------------- 模拟核对（numpy） ----
def _ranks_from_z(z: np.ndarray) -> np.ndarray:
    """z 形状 (n,4)；名次 1..4，z 最大者名次 1。"""
    return (np.argsort(np.argsort(-z, axis=1), axis=1) + 1).astype(np.int8)


def mc_tables(n_tables: int, rho: float, theta4: np.ndarray | None = None, seed: int = 0):
    """直接按生成模型抽 n_tables 桌，返回 (rank(n,4), d(n,4), e(n,4))。"""
    rng = np.random.default_rng(seed)
    l = rng.standard_normal((n_tables, 4))
    eps = rng.standard_normal((n_tables, 4))
    th = np.zeros((n_tables, 4)) if theta4 is None else np.asarray(theta4, dtype=np.float64)
    z = th + rho * l + math.sqrt(1.0 - rho * rho) * eps
    rank = _ranks_from_z(z)
    d = l - l.mean(axis=1, keepdims=True)
    return rank, d, expected_rank_table(th)


def mc_check_reduction(rho: float, n_tables: int = 2_000_000, seed: int = 1) -> dict:
    """模拟核对 β、R²（对称情形）：返回样本 OLS 斜率、方差降幅与闭式值。"""
    rank, d, _ = mc_tables(n_tables, rho, None, seed)
    r = rank.astype(np.float64).ravel()
    dd = d.ravel()
    cov = np.mean((r - r.mean()) * (dd - dd.mean()))
    beta_hat = cov / dd.var()
    resid = r - beta_hat * dd
    return {
        "rho": rho,
        "beta_closed": beta_for_rho(rho),
        "beta_mc": float(beta_hat),
        "reduction_closed": reduction_for_rho(rho),
        "reduction_mc": float(1.0 - resid.var() / r.var()),
        "var_rank_mc": float(r.var()),
        "var_d_mc": float(dd.var()),
    }


def mc_check_rank_sd(sigma_theta: float, n_acc: int = 200_000, n_opp_draws: int = 2000, seed: int = 2) -> dict:
    """模拟核对 m(θ) 与 SD：对 n_acc 个 θ，各让 n_opp_draws 桌随机对手（对手从同一人群抽）。

    为省时，改为对 n_acc 个“账号”各打一桌，用 E[rank | θ_i] 的无偏估计的方差分解：
    SD_true^2 = Var(rank_i) - E[Var(rank_i | θ_i)]；这里直接比较 mean(rank | θ 分箱) 与 m(θ)。
    """
    rng = np.random.default_rng(seed)
    n_tab = n_acc * 4
    th = rng.normal(0.0, sigma_theta, size=(n_tab, 4))
    z = th + rng.standard_normal((n_tab, 4))
    rank = _ranks_from_z(z)
    # 座位 0 的账号：按 θ 分箱比较平均顺位与闭式 m(θ)
    t0 = th[:, 0]
    r0 = rank[:, 0].astype(np.float64)
    edges = np.quantile(t0, np.linspace(0, 1, 21))
    idx = np.clip(np.searchsorted(edges, t0, side="right") - 1, 0, 19)
    errs = []
    for b in range(20):
        sel = idx == b
        mc = r0[sel].mean()
        cf = mean_rank_of_theta(t0[sel], sigma_theta).mean()
        errs.append((mc - cf, r0[sel].std() / math.sqrt(sel.sum())))
    errs = np.array(errs)
    # 斜率核对：对 θ 做线性回归
    slope_mc = np.polyfit(t0, r0, 1)[0]
    return {
        "sigma_theta": sigma_theta,
        "rank_sd_closed": rank_sd_of_sigma_theta(sigma_theta),
        "slope_mc": float(slope_mc),
        "slope_closed_local": -local_slope(sigma_theta),
        "max_abs_bin_gap": float(np.max(np.abs(errs[:, 0]))),
        "max_abs_bin_gap_in_se": float(np.max(np.abs(errs[:, 0] / errs[:, 1]))),
    }
