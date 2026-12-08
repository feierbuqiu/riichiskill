"""IND-2：任意时间轴（半庄序号 / 日历天数 / 混合）的结构模型后验与向前看检验（只成绩部分，做法 2）。

和 IND-1 的 struct_eval.posterior_batch 做同一件事（前 N 个半庄分块 → 目标“接着 100 个半庄的平均真实水平”与“整段记录的平均水平”的后验），区别在于
块之间的协方差用 c_axis 里每个块的时间统计量算，所以日历轴上每个账号有自己的协方差矩阵；目标那一块的时间在日历轴上取“按最近的打牌节奏外推”的日期
（真实使用时接着的半庄还没打，日期是未知的；proj='true' 用真实日期，只做诊断）。
半庄序号轴上与 IND-1 逐位相同（测试里核对）。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import c_axis as CA
from . import struct_eval as SE
from .struct import partition

HORIZON = 100


# ---------------------------------------------------------------------------------------------------------------
# 人群平均路径
# ---------------------------------------------------------------------------------------------------------------
def mu_blocks(mu, s, n, scale: float = 1.0, B: int = 100) -> np.ndarray:
    """区间 (s, n) 上人群平均路径的平均。路径按“抽到的半庄序号”每 B 个一块（最后一个值沿用）；scale = 抽样比例换算：完整记录的第 t 个半庄对应抽样序号 scale·t（scale = 1 即 IND-1 的算法）。"""
    mu = np.asarray(mu, np.float64)
    s = np.atleast_1d(np.asarray(s, np.int64))
    n = np.atleast_1d(np.asarray(n, np.int64))
    tmax = int((s + n).max())
    t = np.arange(tmax)
    idx = np.minimum(np.floor(scale * t + 1e-9).astype(np.int64) // B, len(mu) - 1)
    cs = np.r_[0.0, np.cumsum(mu[idx])]
    return (cs[s + n] - cs[s]) / n


# ---------------------------------------------------------------------------------------------------------------
# 批量后验
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=False)
def post_core(na, J, nn, rr, bad, cnt, s2a, f, tau2, ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, w_rec,
              m_now, v_now, k_now, m_rec, v_rec, k_rec):
    """每个账号 J 个观测块 + 1 个目标块（索引 J）。rr = 块平均 − 人群平均路径（缺失块 = 0，bad = True）；输出后验均值（不含人群平均）与方差、先验方差。"""
    Sg = np.zeros((J + 1, J + 1))
    Lc = np.zeros((J, J))
    sol = np.zeros((J, 3))
    kr = np.zeros(J)
    for a in range(na):
        b0 = a * (J + 1)
        CA.fill_cov(Sg, b0, J + 1, tau2, ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, nn)
        # 整段记录平均的协方差（不含噪声）
        krr = 0.0
        for j in range(J):
            v = 0.0
            for k in range(J):
                v += Sg[j, k] * w_rec[k]
            kr[j] = v
            krr += w_rec[j] * v
        # 观测部分加噪声
        for j in range(J):
            if bad[a, j]:
                Sg[j, j] += 1e12
            else:
                Sg[j, j] += s2a[a] * (1.0 + f) / max(cnt[a, j], 1.0)
        for j in range(J):
            sol[j, 0] = rr[a, j]
            sol[j, 1] = Sg[j, J]
            sol[j, 2] = kr[j]
        # Cholesky
        for i in range(J):
            for j in range(i + 1):
                s = Sg[i, j]
                for k in range(j):
                    s -= Lc[i, k] * Lc[j, k]
                if i == j:
                    if s <= 1e-12:
                        s = 1e-12
                    Lc[i, i] = np.sqrt(s)
                else:
                    Lc[i, j] = s / Lc[j, j]
        # 解 Σ x = rhs（前代、回代），三列
        for c in range(3):
            for i in range(J):
                s = sol[i, c]
                for k in range(i):
                    s -= Lc[i, k] * sol[k, c]
                sol[i, c] = s / Lc[i, i]
            for i in range(J - 1, -1, -1):
                s = sol[i, c]
                for k in range(i + 1, J):
                    s -= Lc[k, i] * sol[k, c]
                sol[i, c] = s / Lc[i, i]
        mn = 0.0
        vn = 0.0
        mr = 0.0
        vr = 0.0
        for j in range(J):
            mn += Sg[j, J] * sol[j, 0]
            vn += Sg[j, J] * sol[j, 1]
            mr += kr[j] * sol[j, 0]
            vr += kr[j] * sol[j, 2]
        m_now[a] = mn
        v_now[a] = Sg[J, J] - vn
        k_now[a] = Sg[J, J]
        m_rec[a] = mr
        v_rec[a] = krr - vr
        k_rec[a] = krr


class Batch:
    """一批账号（共用块划分）在窗口 N 上的数据：块平均、有效个数、时间统计的缓存。"""

    def __init__(self, G: CA.GamesD, cum: SE.Cum, idx: np.ndarray, N: int, H: int = HORIZON, proj: str = "rate"):
        self.G, self.idx, self.N, self.H = G, idx, N, H
        s, n, cnt, mean = SE.blocks_for(cum, idx, N)
        self.s, self.n, self.cnt, self.mean = s, n, cnt, mean
        na, J = len(idx), len(s)
        self.na, self.J = na, J
        L = N + H
        rows = G.start[idx][:, None] + np.arange(N)[None, :]
        day_obs = G.day[rows]
        m_last = max(min(100, N - 1), 1)
        if proj == "true":
            rows_t = np.minimum(G.start[idx][:, None] + N + np.arange(H)[None, :], (G.start[idx] + G.G[idx] - 1)[:, None])
            day_t = G.day[rows_t]
            day_t = np.maximum.accumulate(day_t, axis=1)
        else:
            gap = np.maximum((day_obs[:, -1] - day_obs[:, -1 - m_last]) / m_last, 0.02)
            day_t = day_obs[:, -1:] + gap[:, None] * np.arange(1, H + 1)[None, :]
        t_d = np.concatenate([day_obs, day_t], axis=1)
        t_g = np.broadcast_to(np.arange(1, L + 1, dtype=np.float64), (na, L))
        self.t = {"g": np.ascontiguousarray(t_g).ravel(), "d": np.ascontiguousarray(t_d).ravel()}
        ss = np.r_[s, N].astype(np.int64)
        ln = np.r_[n, H].astype(np.int64)
        self.lo = ((np.arange(na) * L)[:, None] + ss[None, :]).ravel().astype(np.int64)
        self.hi = self.lo + np.tile(ln, na)
        self.nn = np.tile(ln.astype(np.float64), na)
        self.cache: dict = {}

    def stats(self, form: CA.Form, par: dict):
        nb = len(self.lo)
        nou, nd = len(form.ou), len(form.dec)
        ou_A = np.zeros((nou, nb)); ou_B = np.zeros((nou, nb)); ou_W = np.zeros((nou, nb)); ou_S = np.zeros((nou, nb)); ou_T = np.zeros((nou, nb))
        for i, ax in enumerate(form.ou):
            key = ("ou", ax, round(par[f"lu{i}"], 9))
            if key not in self.cache:
                if len(self.cache) > 12:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = CA.ou_block_stats(self.t[ax], self.lo, self.hi, 1.0 / par[f"lu{i}"])
            ou_A[i], ou_B[i], ou_W[i], ou_S[i], ou_T[i] = self.cache[key]
        dec_D = np.zeros((nd, nb))
        for e, ax in enumerate(form.dec):
            key = ("dec", ax, round(par[f"ld{e}"], 9))
            if key not in self.cache:
                if len(self.cache) > 12:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = CA.dec_block_stats(self.t[ax], self.lo, self.hi, 1.0 / par[f"ld{e}"])
            dec_D[e] = self.cache[key]
        ou_var = np.array([par[f"w{i}"] for i in range(nou)], dtype=np.float64)
        ou_L = np.array([1.0 / par[f"lu{i}"] for i in range(nou)], dtype=np.float64)
        dec_var = np.array([par[f"x{e}"] for e in range(nd)], dtype=np.float64)
        return ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D


def posterior(bt: Batch, form: CA.Form, par: dict, mu, s2a: np.ndarray, mu_scale: float = 1.0, min_valid_frac: float = 0.5) -> dict:
    """批量后验：目标 now（接着 H 个半庄的平均水平）与 rec（整段记录的平均水平）。返回 m、d（含人群平均路径）、先验标准差、n_valid、floor。"""
    s, n, cnt, mean = bt.s, bt.n, bt.cnt, bt.mean
    na, J = bt.na, bt.J
    mu_o = mu_blocks(mu, s, n, mu_scale)
    mu_now = float(mu_blocks(mu, [bt.N], [bt.H], mu_scale)[0])
    bad = ~(cnt >= min_valid_frac * n[None, :]) | np.isnan(mean)
    rr = np.where(bad, 0.0, mean - mu_o[None, :])
    w_rec = (n / n.sum()).astype(np.float64)
    st = bt.stats(form, par)
    m_now = np.zeros(na); v_now = np.zeros(na); k_now = np.zeros(na); m_rec = np.zeros(na); v_rec = np.zeros(na); k_rec = np.zeros(na)
    post_core(na, J, bt.nn, np.ascontiguousarray(rr), np.ascontiguousarray(bad), np.ascontiguousarray(cnt), np.ascontiguousarray(s2a, dtype=np.float64), float(par["f"]), float(par["tau2"]),
              *st, w_rec, m_now, v_now, k_now, m_rec, v_rec, k_rec)
    n_valid = np.where(bad, 0.0, cnt).sum(1)
    floor = np.sqrt(1.0 / (1.0 / par["tau2"] + n_valid / s2a))
    d_now = np.sqrt(np.maximum(v_now, 1e-12))
    d_rec = np.sqrt(np.maximum(v_rec, 1e-12))
    return dict(now=dict(m=mu_now + m_now, d=d_now, prior_sd=np.sqrt(k_now)), rec=dict(m=float(w_rec @ mu_o) + m_rec, d=d_rec, prior_sd=np.sqrt(k_rec)), n_valid=n_valid, floor=floor)


def posterior_two_pass(bt: Batch, form: CA.Form, par: dict, mu, s2: float, sl: dict, mu_scale: float = 1.0, assert_floor: bool = True) -> dict:
    """做法 2 的完整后验：第一遍用合并的账号内方差，按整段记录水平的后验均值给每个账号的账号内方差（水平相关），第二遍用它。"""
    s2v = np.full(bt.na, float(s2))
    o1 = posterior(bt, form, par, mu, s2v, mu_scale)
    s2a = SE.s2_of(sl, o1["rec"]["m"])
    o2 = posterior(bt, form, par, mu, s2a, mu_scale)
    o2["s2a"] = s2a
    o2["s2T"] = SE.s2_of(sl, o2["now"]["m"])
    if assert_floor:
        bad = o2["now"]["d"] < o2["floor"] - 1e-6
        if bad.any():
            raise AssertionError(f"{int(bad.sum())} 个账号的后验标准差小于结构下限")
    return o2


# ---------------------------------------------------------------------------------------------------------------
# 向前看检验的数据（与 slope.collect 同形，供 slope.summarize / paired_diff / 两人比较校准直接使用）
# ---------------------------------------------------------------------------------------------------------------
def collect(G: CA.GamesD, cum: SE.Cum, getset, grids, Ks=(25, 100), proj: str = "rate", H: int = HORIZON, assert_floor: bool = True, min_after: int | None = None) -> dict:
    """每个（账号，截断点）一行。getset(f) → dict(form=Form, par=dict（含 'mu'：路径数组）, s2, sl, scale)：折 f 的账号用的参数集。
    结果窗口 K = 其后紧接着的 K 个半庄（修正后平均，有修正项的不少于 0.95K）。账号要有至少 N + min(Ks) 个半庄（可用 min_after 改）。"""
    from . import slope as SL
    fields = SL.FIELDS
    out = {k: [] for k in fields}
    Kmin = min(Ks) if min_after is None else min_after
    for bi, (lo, hi, step) in enumerate(grids):
        for N in range(lo, hi + 1, step):
            idx_all = np.flatnonzero(G.G >= N + Kmin)
            for f in (0, 1):
                idx = idx_all[G.fold[idx_all] == f]
                if len(idx) == 0:
                    continue
                st = getset(f)
                s, n, cnt, mean = SE.blocks_for(cum, idx, N)
                okw = cnt.sum(1) >= SL.NEED_WIN * N
                if not okw.any():
                    continue
                idx = idx[okw]
                bt = Batch(G, cum, idx, N, H, proj)
                o = posterior_two_pass(bt, st["form"], st["par"], st["par"]["mu"], st["s2"], st["sl"], st.get("scale", 1.0), assert_floor)
                rows = dict(bin=np.full(len(idx), bi), a=idx, N=np.full(len(idx), N), fold=np.full(len(idx), f), f=np.full(len(idx), st["par"]["f"]),
                            m2=o["now"]["m"], d2=o["now"]["d"], s2T2=o["s2T"], m3=np.full(len(idx), np.nan), d3=np.full(len(idx), np.nan), s2T3=np.full(len(idx), np.nan),
                            has3=np.zeros(len(idx), np.int8), rem=(G.G[idx] - N))
                for K in Ks:
                    cT, oT = cum.block(idx, N, K)
                    good = (G.G[idx] >= N + K) & (cT >= SL.NEED_OUT * K)
                    rows[f"o{K}"] = np.where(good, oT, np.nan)
                for k in fields:
                    out[k].append(rows[k])
    return {k: np.concatenate(v) for k, v in out.items()}
