"""含对手项的层级正态模型：稀疏迭代求解（SIM-1）。

模型（docs/实现细则_v1.md 第八章第 2 小节）：
    y_{i,g} = μ0 + a_i - (1/3) Σ_{k ∈ 同桌三人} a_k + ε_{i,g}，   a_i ~ N(0, τ²)，ε_{i,g} ~ N(0, σ_i²)。
a_i 是账号 i 的“水平”：以平均顺位为单位，数字越大越差；a_i 只被确定到相差一个常数，由先验均值 0 定住。
设计矩阵 X 的每一行（账号 i 的一局）是：本人系数 +1，同桌三人各 -1/3。
后验是高斯：精度矩阵 P = XᵀWX + I/τ²，W = diag(1/σ²_{行的本人})；均值 â = P⁻¹ XᵀW(y - μ0)。

实现：
- 不显式存 X，按“桌”循环做矩阵向量乘（numba），四人一桌每桌 16 次累加。
- 用 scipy.sparse.linalg.cg（共轭梯度，Jacobi 预条件）解 P â = XᵀW(y-μ0)——这就是“稀疏迭代求解”。
- 后验标准差用对角近似 sd_i ≈ 1/√P_ii。P 的非对角元相对对角元只有 1e-4 量级
  （两个账号同桌的局数很少），对角近似的相对误差在 1e-3 以内；单元测试里与稠密求逆对照。
- τ² 默认取不含对手项的 REML 估计（对手项只给单局成绩加一项均值零、方差约 τ²/3 的小扰动）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.sparse.linalg import LinearOperator, cg


@njit(cache=True)
def _matvec(a, acc_tab, w_tab, out):
    out[:] = 0.0
    nt = acc_tab.shape[0]
    for t in range(nt):
        i0 = acc_tab[t, 0]
        i1 = acc_tab[t, 1]
        i2 = acc_tab[t, 2]
        i3 = acc_tab[t, 3]
        a0 = a[i0]
        a1 = a[i1]
        a2 = a[i2]
        a3 = a[i3]
        S = a0 + a1 + a2 + a3
        q0 = (4.0 * a0 - S) / 3.0
        q1 = (4.0 * a1 - S) / 3.0
        q2 = (4.0 * a2 - S) / 3.0
        q3 = (4.0 * a3 - S) / 3.0
        # 本人 s 的一行：x_s[k] = 1 (k==s)，-1/3 (k≠s)；该行对 out 的贡献 w_s * q_s * x_s[k]
        for s in range(4):
            if s == 0:
                c = w_tab[t, 0] * q0
            elif s == 1:
                c = w_tab[t, 1] * q1
            elif s == 2:
                c = w_tab[t, 2] * q2
            else:
                c = w_tab[t, 3] * q3
            ct = c / 3.0
            out[i0] += c if s == 0 else -ct
            out[i1] += c if s == 1 else -ct
            out[i2] += c if s == 2 else -ct
            out[i3] += c if s == 3 else -ct


@njit(cache=True)
def _rhs_and_diag(r_tab, acc_tab, w_tab, b, diag):
    b[:] = 0.0
    diag[:] = 0.0
    nt = acc_tab.shape[0]
    for t in range(nt):
        for s in range(4):
            w = w_tab[t, s]
            r = r_tab[t, s]
            for k in range(4):
                i = acc_tab[t, k]
                if k == s:
                    b[i] += w * r
                    diag[i] += w
                else:
                    b[i] -= w * r / 3.0
                    diag[i] += w / 9.0


@njit(cache=True)
def dense_precision(acc_tab, w_tab, n_acc, tau2):
    """稠密精度矩阵（仅用于小世界的单元测试与对照）。"""
    P = np.zeros((n_acc, n_acc))
    for t in range(acc_tab.shape[0]):
        for s in range(4):
            w = w_tab[t, s]
            for k in range(4):
                xk = 1.0 if k == s else -1.0 / 3.0
                for l in range(4):
                    xl = 1.0 if l == s else -1.0 / 3.0
                    P[acc_tab[t, k], acc_tab[t, l]] += w * xk * xl
    for i in range(n_acc):
        P[i, i] += 1.0 / tau2
    return P


@dataclass
class OppFit:
    a_hat: np.ndarray        # 后验均值（水平，平均顺位单位，越大越差；相对 μ0）
    post_sd: np.ndarray      # 后验标准差（对角近似）
    mu0: float
    tau2: float
    iterations: int
    converged: bool

    @property
    def level(self) -> np.ndarray:
        """水平对应的平均顺位估计 μ0 + a_hat。"""
        return self.mu0 + self.a_hat


def fit_hier_opponent(acc_tab: np.ndarray, y_tab: np.ndarray, n_acc: int, sigma2_acc: np.ndarray,
                      tau2: float, mu0: float | None = None, rtol: float = 1e-7, maxiter: int = 1000,
                      row_mask: np.ndarray | None = None) -> OppFit:
    """acc_tab (n_tab,4) 账号编号；y_tab (n_tab,4) 该座位这一局的成绩（原始或修正后）；
    sigma2_acc 各账号噪声方差（局数为 0 的账号任意正数）；tau2 先验方差。
    row_mask (n_tab,4) 布尔：只使用其中为真的“座位行”（例如只用每个账号的第一段在桌记录）；
    被屏蔽的行不贡献似然，但同桌其他人的行里仍含有该账号的水平项。"""
    acc_tab = np.ascontiguousarray(acc_tab, dtype=np.int64)
    sig = np.where(np.isfinite(sigma2_acc), sigma2_acc, np.nanmean(sigma2_acc))
    w_tab = 1.0 / sig[acc_tab]
    if row_mask is not None:
        w_tab = w_tab * row_mask
    if mu0 is None:
        mu0 = float(y_tab.mean() if row_mask is None else y_tab[row_mask].mean())
    r_tab = np.ascontiguousarray(y_tab - mu0, dtype=np.float64)
    b = np.empty(n_acc)
    diag = np.empty(n_acc)
    _rhs_and_diag(r_tab, acc_tab, w_tab, b, diag)
    diag = diag + 1.0 / tau2
    inv_tau2 = 1.0 / tau2

    def mv(v):
        out = np.empty(n_acc)
        _matvec(np.ascontiguousarray(v, dtype=np.float64), acc_tab, w_tab, out)
        return out + inv_tau2 * v

    A = LinearOperator((n_acc, n_acc), matvec=mv, dtype=np.float64)
    M = LinearOperator((n_acc, n_acc), matvec=lambda v: v / diag, dtype=np.float64)
    iters = [0]

    def cb(_):
        iters[0] += 1

    sol, info = cg(A, b, M=M, rtol=rtol, atol=0.0, maxiter=maxiter, callback=cb)
    return OppFit(a_hat=sol, post_sd=1.0 / np.sqrt(diag), mu0=mu0, tau2=tau2,
                  iterations=iters[0], converged=(info == 0))


def opponent_prior_slope(y_tab: np.ndarray, acc_tab: np.ndarray, level_est: np.ndarray) -> dict:
    """“先量后建”：同桌三人的（局外）水平估计对本人成绩的影响有多大。

    对每一行（本人一局成绩 y），回归 y 对 “同桌三人水平估计的平均 ā_opp” 的斜率。
    level_est 应是不含本局的估计（例如前期成绩的估计）；模型预期斜率为 -1（对手越差，本人名次数字越小，
    在“水平数字越大越差”的口径下，对手水平数字大 → 本人成绩数字小），量级是否可忽略由斜率乘以对手水平的
    标准差（即对手项能解释的单局成绩标准差）判断。返回斜率、对手项平均的标准差、对单局成绩的影响标准差。
    """
    n_tab = acc_tab.shape[0]
    lev = level_est[acc_tab]                      # (n_tab,4)
    S = lev.sum(axis=1, keepdims=True)
    opp = (S - lev) / 3.0                        # 每个座位的“同桌其余三人”平均
    x = opp.reshape(-1) - opp.mean()
    yv = y_tab.reshape(-1) - y_tab.mean()
    slope = float((x * yv).sum() / (x * x).sum())
    sd_x = float(np.sqrt((x * x).mean()))
    return {"slope": slope, "sd_opp_level": sd_x, "sd_effect_on_game": abs(slope) * sd_x}
