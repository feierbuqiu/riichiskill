"""IND-1b：结构模型的最大似然拟合（成绩部分）。

数据 = 每个账号的块平均向量：前 100 个半庄切成 4 个每块 25 个半庄的块，之后每块 100 个半庄（只取完整的块；有修正项的半庄不足 95% 的块当作缺失）。
账号的块数不同（打得少的账号向量短）：这是单调缺失，只要“还打不打”只取决于已经看到的成绩（缺失随机，MAR），按每个账号自己的块数写似然就是对全部账号总体参数的一致估计。
同一种缺失形态的账号合并成充分统计量（人数、均值向量、离差矩阵），一次似然计算只做每种形态一次 Cholesky。
人群平均路径 μ（按块序号，每块一个自由值，最后一个值沿用）按广义最小二乘消去。
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from . import blocks as K
from .struct import Par, kernel_c
from .window import Games

JMU = 30                    # 人群平均路径的自由块数（之后沿用最后一个值）


def build_panel(G: Games, rows: np.ndarray | None = None, q: int = 25, B: int = 100, need: float = 0.95) -> dict:
    """账号 × 块 的数据矩阵 X（缺失 = NaN）、区间起点与长度、每个区间的人群路径序号。rows：只取这些账号（布尔或序号）。"""
    b25 = K.block_arrays(G, B=q, need_c=need)
    b100 = K.block_arrays(G, B=B, need_c=need)
    k_q = B // q
    X = np.concatenate([b25["mc"][:, :k_q], b100["mc"][:, 1:]], axis=1)
    cnt = np.concatenate([b25["cnt_c"][:, :k_q], b100["cnt_c"][:, 1:]], axis=1)
    ssq = np.concatenate([b25["ssc"][:, :k_q], b100["ssc"][:, 1:]], axis=1)
    J = X.shape[1]
    starts = np.r_[np.arange(k_q) * q, B * np.arange(1, J - k_q + 1)].astype(np.int64)
    lens = np.r_[np.full(k_q, q), np.full(J - k_q, B)].astype(np.int64)
    pidx = np.r_[np.zeros(k_q, np.int64), np.arange(1, J - k_q + 1)]
    out = dict(X=X, cnt=cnt, ss=ssq, starts=starts, lens=lens, pidx=pidx, acc=G.acc, fold=G.fold, nb100=(G.G // B))
    if rows is not None:
        for k in ("X", "cnt", "ss", "acc", "fold", "nb100"):
            out[k] = out[k][rows]
    return out


def s2_within(P: dict) -> float:
    """块内合并的账号内方差（修正后成绩）。"""
    ok = ~np.isnan(P["X"])
    return float(np.nansum(np.where(ok, P["ss"], 0.0)) / (np.where(ok, P["cnt"], 0.0).sum() - ok.sum()))


class Lik:
    def __init__(self, P: dict, s2: float, jmu: int = JMU):
        X = P["X"]
        self.starts, self.lens, self.s2 = P["starts"], P["lens"], float(s2)
        self.jmu = jmu
        self.pidx = np.minimum(P["pidx"], jmu - 1)
        ok = ~np.isnan(X)
        keep = ok.any(1)
        X, ok = X[keep], ok[keep]
        keys = np.packbits(ok, axis=1)
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        self.pats = []
        for g in range(inv.max() + 1):
            r = np.flatnonzero(inv == g)
            idx = np.flatnonzero(ok[r[0]])
            Xp = X[np.ix_(r, idx)]
            m = Xp.mean(0)
            S = (Xp - m).T @ (Xp - m)
            Z = np.zeros((len(idx), jmu))
            Z[np.arange(len(idx)), self.pidx[idx]] = 1.0
            self.pats.append(dict(n=len(r), idx=idx, m=m, S=S, Z=Z))
        self.n_acc = int(keep.sum())
        self.n_pat = len(self.pats)

    def nll(self, vec: np.ndarray, want_mu: bool = False):
        par = Par.from_vec(vec)
        A = kernel_c(par, self.starts, self.lens) + np.diag(self.s2 * (1.0 + par.f) / self.lens)
        Aa = np.zeros((self.jmu, self.jmu))
        ba = np.zeros(self.jmu)
        ld = 0.0
        tr = 0.0
        c0 = 0.0
        for p in self.pats:
            idx = p["idx"]
            try:
                cf = cho_factor(A[np.ix_(idx, idx)], lower=True)
            except np.linalg.LinAlgError:
                return 1e30
            n = p["n"]
            ld += n * 2.0 * np.log(np.diag(cf[0])).sum()
            SiZ = cho_solve(cf, p["Z"])
            Sim = cho_solve(cf, p["m"])
            Aa += n * p["Z"].T @ SiZ
            ba += n * p["Z"].T @ Sim
            c0 += n * float(p["m"] @ Sim)
            tr += float(np.trace(cho_solve(cf, p["S"])))
        Aa = Aa + 1e-9 * np.eye(self.jmu)
        mu = np.linalg.solve(Aa, ba)
        val = ld + tr + c0 - float(ba @ mu)
        if want_mu:
            return val, mu
        return val


BOUNDS = [(np.log(0.05), np.log(300.0)),     # τ²
          (np.log(0.05), np.log(300.0)),     # ω1²
          (np.log(8.0), np.log(3000.0)),     # ℓ1
          (np.log(0.01), np.log(100.0)),     # ω2²
          (np.log(300.0), np.log(1e5)),      # ℓ2
          (np.log(0.01), np.log(300.0)),     # ξ²
          (np.log(5.0), np.log(1000.0)),     # ℓ0
          (0.0, 0.25)]                       # f


def fit_c(P: dict, s2: float, start: np.ndarray | None = None, free: tuple[str, ...] | None = None, fixed: dict | None = None, verbose: bool = False) -> dict:
    """最大似然。free：要估的参数名（默认全部）；fixed：{名: 值} 固定的参数（τ² 等给原值，不取对数）。返回 dict：par、nll、n_acc、n_pat、se（对数尺度，f 为原尺度）。"""
    L = Lik(P, s2)
    x0 = Par().vec() if start is None else np.asarray(start, np.float64).copy()
    names = Par.NAMES
    free = tuple(names) if free is None else tuple(free)
    fixed = fixed or {}
    for k, v in fixed.items():
        i = names.index(k)
        x0[i] = v if k == "f" else np.log(v)
    fi = [i for i, nm in enumerate(names) if nm in free and nm not in fixed]

    def full(z):
        x = x0.copy()
        x[fi] = z
        return x

    def fun(z):
        return L.nll(full(z))

    z0 = x0[fi]
    bnds = [BOUNDS[i] for i in fi]
    best = None
    starts = [z0]
    rng = np.random.default_rng(1)
    for _ in range(2):
        starts.append(np.clip(z0 + rng.normal(0, 0.5, len(z0)) * np.array([1.0 if names[i] != "f" else 0.02 for i in fi]), [b[0] for b in bnds], [b[1] for b in bnds]))
    for zs in starts:
        r = minimize(fun, zs, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300, ftol=1e-10, gtol=1e-7))
        if verbose:
            print("  start", np.round(np.exp(zs), 3), "->", r.fun, np.round(full(r.x)[:7], 3), flush=True)
        if best is None or r.fun < best.fun:
            best = r
    x = full(best.x)
    val, mu = L.nll(x, want_mu=True)
    par = Par.from_vec(x, mu)
    # 数值海森（对数尺度）给标准误
    se = np.full(len(names), np.nan)
    try:
        h = 1e-3
        n = len(fi)
        H = np.zeros((n, n))
        f0 = fun(best.x)
        for i in range(n):
            for j in range(i, n):
                zpp = best.x.copy(); zpp[i] += h; zpp[j] += h
                zpm = best.x.copy(); zpm[i] += h; zpm[j] -= h
                zmp = best.x.copy(); zmp[i] -= h; zmp[j] += h
                zmm = best.x.copy(); zmm[i] -= h; zmm[j] -= h
                H[i, j] = H[j, i] = (fun(zpp) - fun(zpm) - fun(zmp) + fun(zmm)) / (4 * h * h)
        cov = 2.0 * np.linalg.inv(H)
        sd = np.sqrt(np.maximum(np.diag(cov), 0))
        for k, i in enumerate(fi):
            se[i] = sd[k]
    except Exception:
        pass
    at_bound = [names[i] for i in fi if abs(best.x[fi.index(i)] - BOUNDS[i][0]) < 1e-6 or abs(best.x[fi.index(i)] - BOUNDS[i][1]) < 1e-6]
    return dict(par=par, nll=float(val), n_acc=L.n_acc, n_pat=L.n_pat, se=se, at_bound=at_bound, s2=float(s2))
