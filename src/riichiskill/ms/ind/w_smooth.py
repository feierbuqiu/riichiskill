"""IND-3：沿记录长度（取对数）平滑人群数（总控 14:35 的要求：短窗口的 V 逐格估不稳，不能逐格原样存）。

一个窗口类型（整段，或最近 w 个）在各个记录长度档 N_j 上有逐格的估计 v_j（带账号重抽样标准误 se_j）：
  方差 V：v(N) = exp(a + b x + c x²)，x = log N − x0（指数连接，保证每格为正；对 v_j 的最小二乘，权重 1/se_j²，次数 0、1、2 由留一档交叉验证定）；
  均值 μ 等：v(N) = a + b x + c x²（恒等连接）。
区间由账号重抽样给出：每个重抽样样本里各档的估计重新平滑（次数固定为原样本定下的次数）。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

LOGMAX = 12.0


def _vand(x: np.ndarray, deg: int) -> np.ndarray:
    return np.vander(np.asarray(x, np.float64), deg + 1, increasing=True)


def fit_lin(x, v, se, deg: int) -> np.ndarray:
    """加权最小二乘多项式（恒等连接）。"""
    x, v, se = np.asarray(x, float), np.asarray(v, float), np.maximum(np.asarray(se, float), 1e-9)
    A = _vand(x, deg)
    w = 1.0 / se
    coef, *_ = np.linalg.lstsq(A * w[:, None], v * w, rcond=None)
    return coef


def fit_exp(x, v, se, deg: int) -> np.ndarray:
    """v = exp(多项式) 的加权最小二乘（对 v 本身，v 可以为负；权重 1/se²）。次数 0、1、2。"""
    x, v, se = np.asarray(x, float), np.asarray(v, float), np.maximum(np.asarray(se, float), 1e-9)
    A = _vand(x, deg)
    w = 1.0 / se
    pos = v[v > 0]
    floor = max(0.2 * float(np.median(pos)) if len(pos) else 1.0, 0.5)
    y0 = np.log(np.maximum(v, floor))
    c0, *_ = np.linalg.lstsq(A * w[:, None], y0 * w, rcond=None)
    lo = np.array([-LOGMAX, -4.0, -1.5][:deg + 1])
    hi = np.array([LOGMAX, 4.0, 1.5][:deg + 1])
    c0 = np.clip(c0, lo + 1e-6, hi - 1e-6)

    def resid(c):
        return (v - np.exp(np.clip(A @ c, -LOGMAX, LOGMAX))) * w
    if len(v) <= deg + 1 and deg > 0:
        return c0
    r = least_squares(resid, c0, bounds=(lo, hi), method="trf", max_nfev=200)
    return r.x


def predict(coef, x, kind: str):
    A = _vand(np.atleast_1d(np.asarray(x, float)), len(coef) - 1)
    z = A @ np.asarray(coef, float)
    return np.exp(np.clip(z, -LOGMAX, LOGMAX)) if kind == "exp" else z


def fit(x, v, se, deg: int, kind: str) -> np.ndarray:
    return fit_exp(x, v, se, deg) if kind == "exp" else fit_lin(x, v, se, deg)


def choose_degree(x, v, se, kind: str, max_deg: int = 2, tol: float = 0.10) -> tuple[int, dict]:
    """留一档交叉验证（加权残差平方和）选次数：在不超过 min(max_deg, J − 3) 的范围里（档数少时从严，保证拟合不是逐档插值），取交叉验证得分不超过最小得分 (1 + tol) 倍的最低次数。"""
    x, v, se = np.asarray(x, float), np.asarray(v, float), np.maximum(np.asarray(se, float), 1e-9)
    J = len(x)
    top = max(0, min(max_deg, J - 3))
    scores = {}
    for d in range(0, top + 1):
        s = 0.0
        for j in range(J):
            m = np.arange(J) != j
            try:
                c = fit(x[m], v[m], se[m], min(d, int(m.sum()) - 1), kind)
            except Exception:
                s = np.inf
                break
            s += ((v[j] - predict(c, x[j], kind)[0]) / se[j]) ** 2
        scores[d] = s
    best = min(scores.values())
    for d in sorted(scores):
        if scores[d] <= best * (1.0 + tol) + 1e-12:
            return d, scores
    return top, scores


def smooth_series(x, v, se, kind: str, deg: int | None = None, max_deg: int = 2) -> dict:
    """一个窗口类型的各档逐格估计 → 平滑拟合。返回 dict(deg, coef, fitted（各档的平滑值）, cv)。max_deg = 允许的最高次数。"""
    x = np.asarray(x, float)
    x0 = float(x.mean())
    xc = x - x0
    cv = None
    if deg is None:
        deg, cv = choose_degree(xc, v, se, kind, max_deg=max_deg)
    coef = fit(xc, v, se, deg, kind)
    return dict(deg=int(deg), coef=[float(c) for c in coef], x0=x0, fitted=predict(coef, xc, kind), cv=cv)


def eval_series(sm: dict, logN, kind: str, clamp: tuple[float, float] | None = None):
    """平滑拟合在 log N 处的取值。clamp = (最小 log N, 最大 log N)：超出范围的取端点值（不外推）。"""
    lg = np.asarray(logN, float)
    if clamp is not None:
        lg = np.clip(lg, clamp[0], clamp[1])
    return predict(sm["coef"], lg - sm["x0"], kind)
