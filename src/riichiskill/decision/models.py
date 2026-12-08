"""DEC-1 第二步：自写的线性模型工具（岭回归、普通最小二乘、分层正态收缩）。

岭回归：特征先用训练样本的均值与标准差标准化，截尾到 ±5 个标准差，缺失值填 0（即训练均值）；
每个特征可以有自己的惩罚倍数 pen（名次记录类特征用很小的倍数，相当于几乎不惩罚）；
惩罚强度 λ 在训练样本内按账号分组的 K 折交叉验证选（λ 以 n 为单位的网格），不看测试折。
"""
from __future__ import annotations

import numpy as np

CLIP = 5.0
LAM_GRID = 10.0 ** np.linspace(-3, 3, 25)     # λ / n


def fit_std(X: np.ndarray):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.where((sd < 1e-12) | np.isnan(sd), 1.0, sd)
    return mu, sd


def apply_std(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Z = (X - mu) / sd
    Z = np.clip(Z, -CLIP, CLIP)
    return np.where(np.isnan(Z), 0.0, Z)


def _ridge_path(Zs: np.ndarray, yc: np.ndarray, lams: np.ndarray):
    """Zs（已除以 sqrt(pen) 并居中）的格拉姆矩阵做一次特征分解，返回 β_s(λ) 的矩阵 (len(lams), d)。"""
    A = Zs.T @ Zs
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, 0.0)
    vb = V.T @ (Zs.T @ yc)
    return ((vb[None, :] / (w[None, :] + np.asarray(lams)[:, None])) @ V.T)


def ridge_fit(Z: np.ndarray, y: np.ndarray, pen: np.ndarray, lam: float):
    """返回 (β, 截距)，预测 = Z @ β + 截距（Z 是标准化后的特征）。"""
    zm = Z.mean(axis=0)
    ym = y.mean()
    ps = 1.0 / np.sqrt(pen)
    Zs = (Z - zm) * ps
    beta_s = _ridge_path(Zs, y - ym, np.array([lam]))[0]
    beta = beta_s * ps
    return beta, ym - zm @ beta


def choose_lambda(Z: np.ndarray, y: np.ndarray, pen: np.ndarray, groups: np.ndarray, k: int = 5, seed: int = 0) -> float:
    n = len(y)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ug))
    fold_of_group = dict(zip(ug[perm], np.arange(len(ug)) % k))
    fid = np.array([fold_of_group[g] for g in groups])
    lams = LAM_GRID * n
    sse = np.zeros(len(lams))
    ps = 1.0 / np.sqrt(pen)
    for f in range(k):
        tr, va = fid != f, fid == f
        if va.sum() == 0 or tr.sum() < 5:
            continue
        zm = Z[tr].mean(axis=0)
        ym = y[tr].mean()
        betas = _ridge_path((Z[tr] - zm) * ps, y[tr] - ym, lams)
        pred = ((Z[va] - zm) * ps) @ betas.T + ym
        sse += ((pred - y[va][:, None]) ** 2).sum(axis=0)
    return float(lams[int(np.argmin(sse))])


def ridge_cv_predict(Xtr, ytr, gtr, Xte, pen=None, seed: int = 0):
    """训练样本 (Xtr, ytr, 账号分组 gtr) 上拟合岭回归，返回测试样本预测、所选 λ/n、标准化后的系数。"""
    d = Xtr.shape[1]
    pen = np.ones(d) if pen is None else np.asarray(pen, np.float64)
    mu, sd = fit_std(Xtr)
    Ztr = apply_std(Xtr, mu, sd)
    lam = choose_lambda(Ztr, ytr, pen, gtr, seed=seed)
    beta, b0 = ridge_fit(Ztr, ytr, pen, lam)
    pred = apply_std(Xte, mu, sd) @ beta + b0
    return pred, lam / len(ytr), beta


def ols_predict(Xtr, ytr, Xte, ridge: float = 1e-6):
    """几乎不惩罚的线性回归（特征少时用）。返回预测与系数。"""
    mu, sd = fit_std(Xtr)
    Ztr = apply_std(Xtr, mu, sd)
    beta, b0 = ridge_fit(Ztr, ytr, np.ones(Xtr.shape[1]), ridge * len(ytr))
    return apply_std(Xte, mu, sd) @ beta + b0, beta


def hier_shrink_params(ybar: np.ndarray, var_game: np.ndarray, n_games: float):
    """分层正态模型：ybar_i ~ N(μ, τ² + σ²/N)。σ² 取各账号单局名次样本方差的平均；
    τ² = max(ybar 的方差 − σ²/N, 0)（各窗口局数相同时与 REML 的闭式解一致）。返回 (μ, τ², σ²)。"""
    mu = float(np.mean(ybar))
    sig2 = float(np.mean(var_game))
    tau2 = max(float(np.var(ybar, ddof=1)) - sig2 / n_games, 1e-12)
    return mu, tau2, sig2


def hier_shrink_predict(ybar: np.ndarray, params, n_games: float) -> np.ndarray:
    mu, tau2, sig2 = params
    b = tau2 / (tau2 + sig2 / n_games)
    return mu + b * (ybar - mu)
