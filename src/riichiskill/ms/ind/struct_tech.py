"""IND-1b：结构模型的技术分部分。

技术分块平均 t̄_I = ν[组, 块序号] + λa·a + λ1·u1 + g′ + v + e^t
    λa·a、λ1·u1：技术分对成绩模型里持续部分 a 与短期漂移 u1 的载荷（载荷 λ 乘同一个潜在量）
    g′：技术分自己的持续部分，方差 σg²；v：技术分自己的短期部分，方差 νv²，相关长度 ℓv
    e^t：块内噪声，方差 (1 + ft)·σt²/n；同一批半庄上技术分噪声与成绩噪声的协方差 (1 + ft)·σtc/n（只在同一个区间上）
σt²、σtc = 块内合并的账号内方差与协方差（估参数那一折的数据，当作已知）。
成绩部分的参数（τ²、ω1²、ℓ1、f、μ 路径）取第一阶段的最大似然结果，技术分部分用技术分对成绩的条件似然估（与联合似然在技术分参数上只差一个常数）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from . import blocks as K
from .struct import Par, kernel_c, ou_cross, mu_of, decay_mean
from .window import Games

JC_MAX = 20          # 技术分似然里最多用成绩的前 20 个 100 半庄块（四个 25 半庄块 + 19 个 100 半庄块 = 23 项）

TNAMES = ("lam_a", "lam_1", "sg2", "nv2", "lv", "ft", "lam_z")


@dataclass
class TPar:
    lam_a: float = 0.8
    lam_1: float = 1.0
    sg2: float = 3.0
    nv2: float = 3.0
    lv: float = 100.0
    ft: float = 0.02
    lam_z: float = 0.0            # 技术分对“账号开头的偏离”z 的载荷（线性尺度，可为 0 或负）；第二版的参数文件里没有这一项，读成 0
    s2t: float = 200.0
    stc: float = 50.0
    nu: np.ndarray = None          # (2, Jnu)

    def vec(self) -> np.ndarray:
        return np.r_[np.log([self.lam_a, self.lam_1, self.sg2, self.nv2, self.lv]), self.ft, self.lam_z]

    @staticmethod
    def from_vec(v, s2t, stc, nu=None) -> "TPar":
        a, b, c, d, e = np.exp(v[:5])
        lz = float(v[6]) if len(v) > 6 else 0.0
        return TPar(float(a), float(b), float(c), float(d), float(e), float(v[5]), lz, float(s2t), float(stc), nu)

    def as_dict(self) -> dict:
        d = {k: float(getattr(self, k)) for k in TNAMES}
        d.update(s2t=float(self.s2t), stc=float(self.stc), nu=[[float(x) for x in r] for r in self.nu] if self.nu is not None else None)
        return d

    @staticmethod
    def from_dict(d: dict) -> "TPar":
        return TPar(**{k: float(d.get(k, 0.0 if k == "lam_z" else d[k])) for k in TNAMES}, s2t=float(d["s2t"]), stc=float(d["stc"]), nu=np.asarray(d["nu"], np.float64))


def kernel_ct(par: Par, tp: TPar, s_c, n_c, s_t, n_t) -> np.ndarray:
    """成绩区间（行）与技术分区间（列）的潜在水平协方差。"""
    s_c, n_c, s_t, n_t = (np.asarray(x, np.float64) for x in (s_c, n_c, s_t, n_t))
    K_ = np.full((len(s_c), len(s_t)), tp.lam_a * par.tau2)
    K_ += tp.lam_1 * par.w1 * ou_cross(1.0 / par.l1, s_c[:, None], n_c[:, None], s_t[None, :], n_t[None, :])
    if tp.lam_z != 0.0 and par.xi2 > 0.0:
        L0 = 1.0 / par.l0
        K_ += tp.lam_z * par.xi2 * np.outer(decay_mean(L0, s_c, n_c), decay_mean(L0, s_t, n_t))
    return K_


def kernel_tt(par: Par, tp: TPar, s_a, n_a, s_b=None, n_b=None) -> np.ndarray:
    s_a, n_a = np.asarray(s_a, np.float64), np.asarray(n_a, np.float64)
    if s_b is None:
        s_b, n_b = s_a, n_a
    s_b, n_b = np.asarray(s_b, np.float64), np.asarray(n_b, np.float64)
    K_ = np.full((len(s_a), len(s_b)), tp.lam_a ** 2 * par.tau2 + tp.sg2)
    K_ += tp.lam_1 ** 2 * par.w1 * ou_cross(1.0 / par.l1, s_a[:, None], n_a[:, None], s_b[None, :], n_b[None, :])
    K_ += tp.nv2 * ou_cross(1.0 / tp.lv, s_a[:, None], n_a[:, None], s_b[None, :], n_b[None, :])
    if tp.lam_z != 0.0 and par.xi2 > 0.0:
        L0 = 1.0 / par.l0
        K_ += tp.lam_z ** 2 * par.xi2 * np.outer(decay_mean(L0, s_a, n_a), decay_mean(L0, s_b, n_b))
    return K_


def nu_index(s, Jnu: int) -> np.ndarray:
    """区间起点 → 技术分偏移的块序号（前 100 个半庄 = 0，之后每 100 个半庄加 1，最多 Jnu − 1）。"""
    return np.minimum(np.asarray(s, np.int64) // 100, Jnu - 1)


# ---------------------------------------------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------------------------------------------
def build_tech_panel(G: Games, Pn: dict, q: int = 25, B: int = 100, jc_max: int = JC_MAX) -> dict:
    """在第一阶段的成绩面板 Pn 之上，加技术分块平均（与成绩同一批区间）、组、块内合并的 σt² 与 σtc。只留有至少一个技术分块的账号。"""
    b25 = K.block_arrays(G, B=q, need_t=0.9)
    b100 = K.block_arrays(G, B=B, need_t=0.9)
    kq = B // q
    nt100 = int(((~np.isnan(b100["mt"])).sum(0) >= 20).sum()) - 1        # 第 0 块已由 4 个 25 块代替
    nt100 = max(nt100, 0)
    Xt = np.concatenate([b25["mt"][:, :kq], b100["mt"][:, 1:1 + nt100]], axis=1)
    cnt_t = np.concatenate([b25["cnt_t"][:, :kq], b100["cnt_t"][:, 1:1 + nt100]], axis=1)
    sst = np.concatenate([b25["sst"][:, :kq], b100["sst"][:, 1:1 + nt100]], axis=1)
    stc = np.concatenate([b25["stc"][:, :kq], b100["stc"][:, 1:1 + nt100]], axis=1)
    cnt_b = np.concatenate([b25["cnt_b"][:, :kq], b100["cnt_b"][:, 1:1 + nt100]], axis=1)
    Jt = Xt.shape[1]
    Jc = min(Pn["X"].shape[1], kq + jc_max - 1)
    has = (~np.isnan(Xt)).any(1) & (G.grp_acc >= 0)
    return dict(Xc=Pn["X"][:, :Jc], Xt=Xt, grp=G.grp_acc, cnt_t=cnt_t, sst=sst, stc=stc, cnt_b=cnt_b, starts=Pn["starts"][:Jc], lens=Pn["lens"][:Jc], pidx=Pn["pidx"][:Jc],
                starts_t=Pn["starts"][:Jt], lens_t=Pn["lens"][:Jt], Jt=Jt, Jc=Jc, has=has, fold=G.fold, acc=G.acc)


def pooled_tech_within(T: dict, rows: np.ndarray) -> tuple[float, float]:
    ok = ~np.isnan(T["sst"][rows])
    s2t = float(np.nansum(T["sst"][rows]) / (np.where(ok, T["cnt_t"][rows], 0.0).sum() - ok.sum()))
    okb = ~np.isnan(T["stc"][rows])
    stc = float(np.nansum(T["stc"][rows]) / (np.where(okb, T["cnt_b"][rows], 0.0).sum() - okb.sum()))
    return s2t, stc


class LikT:
    def __init__(self, T: dict, rows: np.ndarray, par: Par, s2: float):
        self.par, self.s2 = par, float(s2)
        self.T = T
        sel = rows[T["has"][rows]]
        self.Jc, self.Jt = T["Jc"], T["Jt"]
        mu_c = mu_of(par.mu, T["starts"], T["lens"])
        Xc = T["Xc"][sel] - mu_c[None, :]
        Xt = T["Xt"][sel]
        g = T["grp"][sel]
        X = np.concatenate([Xc, Xt], axis=1)
        ok = ~np.isnan(X)
        self.nu_dim = 2 * self.Jt
        key = np.concatenate([np.packbits(ok, axis=1), g[:, None].astype(np.uint8)], axis=1)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        self.Kcc = kernel_c(par, T["starts"], T["lens"]) + np.diag(self.s2 * (1.0 + par.f) / T["lens"])
        self.pats = []
        pt = nu_index(T["starts_t"], self.Jt)
        for p in range(inv.max() + 1):
            r = np.flatnonzero(inv == p)
            idx = np.flatnonzero(ok[r[0]])
            if not (idx >= self.Jc).any():
                continue
            Xp = X[np.ix_(r, idx)]
            m = Xp.mean(0)
            S = (Xp - m).T @ (Xp - m)
            Z = np.zeros((len(idx), self.nu_dim))
            for k, col in enumerate(idx):
                if col >= self.Jc:
                    Z[k, int(g[r[0]]) * self.Jt + int(pt[col - self.Jc])] = 1.0
            self.pats.append(dict(n=len(r), idx=idx, m=m, S=S, Z=Z))
        self.n_acc = int(sum(p["n"] for p in self.pats))

    def joint(self, tp: TPar) -> np.ndarray:
        T, par = self.T, self.par
        Jc, Jt = self.Jc, self.Jt
        A = np.zeros((Jc + Jt, Jc + Jt))
        A[:Jc, :Jc] = self.Kcc
        Kct = kernel_ct(par, tp, T["starts"], T["lens"], T["starts_t"], T["lens_t"])
        # 同一区间上的噪声协方差（成绩项 e 与技术分项 e 是同一批半庄）
        for e in range(Jt):
            Kct[e, e] += tp.stc * (1.0 + tp.ft) / T["lens_t"][e]
        A[:Jc, Jc:] = Kct
        A[Jc:, :Jc] = Kct.T
        Ktt = kernel_tt(par, tp, T["starts_t"], T["lens_t"]) + np.diag(tp.s2t * (1.0 + tp.ft) / T["lens_t"])
        A[Jc:, Jc:] = Ktt
        return A

    def nll(self, vec: np.ndarray, s2t: float, stc: float, want_nu: bool = False):
        tp = TPar.from_vec(vec, s2t, stc)
        A = self.joint(tp)
        Aa = np.zeros((self.nu_dim, self.nu_dim)); ba = np.zeros(self.nu_dim)
        ld = tr = c0 = 0.0
        for p in self.pats:
            idx = p["idx"]
            try:
                cf = cho_factor(A[np.ix_(idx, idx)], lower=True)
            except np.linalg.LinAlgError:
                return 1e30
            n = p["n"]
            ld += n * 2.0 * np.log(np.diag(cf[0])).sum()
            SiZ = cho_solve(cf, p["Z"]); Sim = cho_solve(cf, p["m"])
            Aa += n * p["Z"].T @ SiZ; ba += n * p["Z"].T @ Sim
            c0 += n * float(p["m"] @ Sim)
            tr += float(np.trace(cho_solve(cf, p["S"])))
        Aa = Aa + 1e-8 * np.eye(self.nu_dim)
        nu = np.linalg.solve(Aa, ba)
        val = ld + tr + c0 - float(ba @ nu)
        return (val, nu) if want_nu else val


TBOUNDS = [(np.log(0.02), np.log(5.0)), (np.log(0.02), np.log(5.0)), (np.log(0.01), np.log(300.0)), (np.log(0.01), np.log(300.0)), (np.log(8.0), np.log(3000.0)), (0.0, 0.3), (-1.0, 3.0)]


def fit_t(T: dict, rows: np.ndarray, par: Par, s2: float, free: tuple[str, ...] = TNAMES, fixed: dict | None = None, start: np.ndarray | None = None) -> dict:
    s2t, stc = pooled_tech_within(T, rows)
    L = LikT(T, rows, par, s2)
    x0 = TPar().vec() if start is None else np.asarray(start, np.float64).copy()
    fixed = fixed or {}
    for k, v in fixed.items():
        i = TNAMES.index(k)
        x0[i] = v if k in ("ft", "lam_z") else np.log(v)
    fi = [i for i, nm in enumerate(TNAMES) if nm in free and nm not in fixed]

    def full(z):
        x = x0.copy(); x[fi] = z
        return x

    def fun(z):
        return L.nll(full(z), s2t, stc)

    bnds = [TBOUNDS[i] for i in fi]
    best = None
    rng = np.random.default_rng(2)
    starts = [x0[fi]] + [np.clip(x0[fi] + rng.normal(0, 0.6, len(fi)) * np.array([1.0 if TNAMES[i] not in ("ft", "lam_z") else (0.03 if TNAMES[i] == "ft" else 0.3) for i in fi]), [b[0] for b in bnds], [b[1] for b in bnds]) for _ in range(2)]
    for zs in starts:
        r = minimize(fun, zs, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300, ftol=1e-10, gtol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    x = full(best.x)
    val, nu = L.nll(x, s2t, stc, want_nu=True)
    tp = TPar.from_vec(x, s2t, stc, nu.reshape(2, L.Jt))
    se = np.full(len(TNAMES), np.nan)
    try:
        h = 1e-3
        n = len(fi)
        H = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                zpp = best.x.copy(); zpp[i] += h; zpp[j] += h
                zpm = best.x.copy(); zpm[i] += h; zpm[j] -= h
                zmp = best.x.copy(); zmp[i] -= h; zmp[j] += h
                zmm = best.x.copy(); zmm[i] -= h; zmm[j] -= h
                H[i, j] = H[j, i] = (fun(zpp) - fun(zpm) - fun(zmp) + fun(zmm)) / (4 * h * h)
        sd = np.sqrt(np.maximum(np.diag(2.0 * np.linalg.inv(H)), 0))
        for k, i in enumerate(fi):
            se[i] = sd[k]
    except Exception:
        pass
    return dict(tp=tp, nll=float(val), n_acc=L.n_acc, n_pat=len(L.pats), se=se)
