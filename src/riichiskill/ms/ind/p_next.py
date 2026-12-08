"""IND-4 第二步：预计接下来的水平 —— 向前看回归（系数随记录长度变化，两折交叉）。

行 = (账号, 截断点 N)：只用前 N 个半庄的特征 X（窗口水平的后验均值，或原始的得分平均与合成分），结果 o = 其后紧接着 K 个半庄的修正后平均。
模型：o = ō(N) + Σ_j β_j(N) (X_j − X̄_j(N)) + 误差。ō(N)、X̄_j(N) = 各截断点的均值，沿 u = log N 平滑（多项式，次数由留一格交叉验证定）；
β_j(N) = u 的多项式（次数由留一格交叉验证定；各截断点内去均值后合并估）；残差方差 σ²_res(N) 沿 u 平滑；
对“其后 K 个半庄的真实平均水平”的预测方差 = σ²_res(N) − s²/K（s² = 训练折的账号内方差）。
折 f 的账号用折 1 − f 的账号估的数。全部是 numpy。
"""
from __future__ import annotations

import numpy as np

DEG_B = (0, 1, 2)
DEG_M = (0, 1, 2, 3)
DEG_V = (0, 1, 2)
TIE = 0.005                     # 交叉验证的分数差在 0.5% 以内时取次数更低的


def u_of(N, lo: float, hi: float) -> np.ndarray:
    """记录长度 N → u ∈ [−1, 1]（log N 线性映射；区间外的 N 截到端点）。"""
    N = np.asarray(N, float)
    if hi <= lo:
        return np.zeros_like(N)
    a, b = np.log(lo), np.log(hi)
    return np.clip((np.log(np.maximum(N, 1.0)) - 0.5 * (a + b)) / (0.5 * (b - a)), -1.0, 1.0)


def basis(u, deg: int) -> np.ndarray:
    return np.vander(np.atleast_1d(np.asarray(u, float)), deg + 1, increasing=True)


def wls(B: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)
    return c


def poly_cv(u: np.ndarray, y: np.ndarray, w: np.ndarray, degs) -> dict:
    """各格（u 互不相同）一个值 y、权重 w 的多项式平滑；次数在 degs 里由留一格交叉验证选（相差不到 0.5% 取低次）。返回 dict(coef, deg, cv)。"""
    n = len(u)
    w = np.asarray(w, float)
    cand = [d for d in degs if d <= max(n - 2, 0)] or [0]
    if n < 3:
        c = wls(basis(u, 0), y, w)
        return dict(coef=[float(c[0])], deg=0, cv=float("nan"))
    scores = {}
    for d in cand:
        sse = 0.0
        for i in range(n):
            m = np.arange(n) != i
            c = wls(basis(u[m], d), y[m], w[m])
            sse += w[i] * float((y[i] - basis(u[i], d) @ c)[0]) ** 2
        scores[d] = sse / w.sum()
    best = min(scores.values())
    deg = min(d for d in cand if scores[d] <= best * (1.0 + TIE))
    c = wls(basis(u, deg), y, w)
    return dict(coef=[float(v) for v in c], deg=int(deg), cv=float(scores[deg]))


def poly_eval(pf: dict, u) -> np.ndarray:
    return basis(u, pf["deg"]) @ np.asarray(pf["coef"], float)


def fit_vc(N, X, o, s2K: float, lo: float, hi: float, degb=DEG_B, degm=DEG_M, degv=DEG_V) -> dict:
    """一套回归的估计。N = 截断点（每行），X = (行, p) 特征，o = 结果，s2K = 结果的噪声方差 s²/K（训练折）。返回可存 JSON 的字典。"""
    N = np.asarray(N, float)
    X = np.asarray(X, float).reshape(len(N), -1)
    o = np.asarray(o, float)
    p = X.shape[1]
    cells = np.unique(N)
    idx = np.searchsorted(cells, N)
    cnt = np.bincount(idx, minlength=len(cells)).astype(float)
    uc = u_of(cells, lo, hi)
    mo = np.bincount(idx, o, len(cells)) / cnt
    mx = np.column_stack([np.bincount(idx, X[:, j], len(cells)) / cnt for j in range(p)])
    yt = o - mo[idx]
    Xt = X - mx[idx]
    ur = uc[idx]
    nc = len(cells)
    best, scores = None, {}
    for D in degb:
        if nc > 1 and nc - 1 < D + 1 and D > 0:
            continue
        B = np.hstack([Xt[:, [j]] * basis(ur, D) for j in range(p)])
        if nc < 3:
            scores[D] = 0.0 if D == 0 else np.inf
            continue
        sse = 0.0
        for ci in range(nc):
            te = idx == ci
            tr = ~te
            if len(np.unique(idx[tr])) < D + 1:
                sse = np.inf
                break
            c, *_ = np.linalg.lstsq(B[tr], yt[tr], rcond=None)
            sse += float(((yt[te] - B[te] @ c) ** 2).sum())
        scores[D] = sse / len(yt)
    fin = {d: s for d, s in scores.items() if np.isfinite(s)}
    if not fin:
        fin = {0: 0.0}
    mn = min(fin.values())
    D = min(d for d, s in fin.items() if s <= mn * (1.0 + TIE) + 1e-12)
    B = np.hstack([Xt[:, [j]] * basis(ur, D) for j in range(p)])
    cb, *_ = np.linalg.lstsq(B, yt, rcond=None)
    beta = cb.reshape(p, D + 1)
    my = poly_cv(uc, mo, cnt, degm)
    mxf = [poly_cv(uc, mx[:, j], cnt, degm) for j in range(p)]
    par = dict(lo=float(lo), hi=float(hi), p=int(p), degb=int(D), beta=beta.tolist(), my=my, mx=mxf, s2K=float(s2K), n_rows=int(len(N)), n_cells=int(nc))
    m = predict_mean(par, N, X)
    r2 = (o - m) ** 2
    mr2 = np.bincount(idx, r2, nc) / cnt
    par["var"] = poly_cv(uc, mr2, cnt, degv)
    par["cv_scores"] = {str(k): float(v) for k, v in scores.items()}
    return par


def predict_mean(par: dict, N, X) -> np.ndarray:
    N = np.asarray(N, float)
    X = np.asarray(X, float).reshape(len(N), -1)
    u = u_of(N, par["lo"], par["hi"])
    m = poly_eval(par["my"], u)
    Bu = basis(u, par["degb"])
    beta = np.asarray(par["beta"], float)
    for j in range(par["p"]):
        m = m + (Bu @ beta[j]) * (X[:, j] - poly_eval(par["mx"][j], u))
    return m


def predict(par: dict, N, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(预测均值, 对结果的预测标准差 √σ²_res, 对真实平均水平的预测标准差 √(σ²_res − s²/K))。"""
    N = np.asarray(N, float)
    u = u_of(N, par["lo"], par["hi"])
    v = np.maximum(poly_eval(par["var"], u), 1e-6)
    lvl = np.maximum(v - par["s2K"], 0.05 * v)
    return predict_mean(par, N, X), np.sqrt(v), np.sqrt(lvl)


def crossfit(N, X, o, fold, s2K_by_fold: dict, lo: float, hi: float, **kw) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """两折交叉：折 f 的行用折 1 − f 估的回归。s2K_by_fold[f] = 折 f 的行用的 s²/K（= 另一折的账号内方差 ÷ K）。
    返回 (m, sd_res, sd_level, {f: 折 f 的行所用的参数字典})；特征有缺失的行（任一列非有限）不进估计，也不出预测（nan）。"""
    N = np.asarray(N, float)
    X = np.asarray(X, float).reshape(len(N), -1)
    ok = np.isfinite(X).all(1) & np.isfinite(o)
    m = np.full(len(N), np.nan)
    s1 = np.full(len(N), np.nan)
    s2 = np.full(len(N), np.nan)
    pars = {}
    for f in (0, 1):
        tr = ok & (fold == 1 - f)
        te = np.isfinite(X).all(1) & (fold == f)
        if tr.sum() < 40 or not te.any():
            continue
        par = fit_vc(N[tr], X[tr], o[tr], s2K_by_fold[f], lo, hi, **kw)
        mm, sr, sl = predict(par, N[te], X[te])
        m[te], s1[te], s2[te] = mm, sr, sl
        pars[f] = par
    return m, s1, s2, pars
