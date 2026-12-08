"""账号层的窗口统计：把“每个（账号，半庄）一行”的表变成“每个账号一行”的向前看统计量（前 N 个半庄、其后全部半庄）。

表必须已按（账号，pos）排好（data.py 的输出就是）。全部是 numpy；个别账号的数只在内存里。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import paths as P

NEED_FRAC = 0.95       # 前 N 个半庄里有修正项的半庄数至少 0.95 N
NEED_TECH = 0.90       # 前 N 个半庄里有技术分的半庄数至少 0.90 N（做法 3 的账号集）


def splitmix64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x).astype(np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def fold_of(acc: np.ndarray, nfold: int = 2, salt: int = P.FOLD_SALT) -> np.ndarray:
    h = splitmix64(np.asarray(acc).astype(np.uint64) + np.uint64(salt))
    return (h % np.uint64(nfold)).astype(np.int64)


class Games:
    """一个房间的账号半庄表（按账号、pos 排好）。"""

    def __init__(self, df: pl.DataFrame, y_col: str = "y", L_col: str = "L", tech_col: str = "tech", grp_col: str = "grp"):
        acc = df["acc"].to_numpy().astype(np.int64)
        self.start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
        self.ng = np.r_[self.start[1:], len(acc)] - self.start
        self.n_acc = len(self.start)
        self.aidx = np.repeat(np.arange(self.n_acc), self.ng)
        self.pos = (np.arange(len(acc)) - np.repeat(self.start, self.ng)).astype(np.int64)
        if not np.array_equal(self.pos, df["pos"].to_numpy().astype(np.int64)):
            raise RuntimeError("表里的 pos 与按账号排好的次序不一致")
        self.acc = acc[self.start]
        self.G = self.ng.astype(np.int64)
        self.y = df[y_col].to_numpy().astype(np.float64)
        L = df[L_col].to_numpy().astype(np.float64)
        self.ok = ~np.isnan(L)                       # 有修正项
        self.c = np.where(self.ok, self.y - L, np.nan)
        self.tech = df[tech_col].to_numpy().astype(np.float64)
        self.has_t = ~np.isnan(self.tech)
        g = df[grp_col].to_numpy().astype(np.int64)
        self.grp_acc = np.full(self.n_acc, -1, np.int64)
        self.grp_acc[self.aidx[self.has_t]] = g[self.has_t]
        self.fold = fold_of(self.acc)
        self._within = None

    # ---------------------------------------------------------------------------------------------------------------
    def asum(self, mask: np.ndarray, val: np.ndarray) -> np.ndarray:
        return np.bincount(self.aidx[mask], weights=val[mask], minlength=self.n_acc)

    def acount(self, mask: np.ndarray) -> np.ndarray:
        return np.bincount(self.aidx[mask], minlength=self.n_acc).astype(np.float64)

    def within(self) -> dict:
        """每个账号的账号内平方和（全部半庄）：原始、修正后、技术分，以及技术分与修正后成绩的乘积和。"""
        if self._within is not None:
            return self._within
        w = {}
        m = np.ones(len(self.y), bool)
        w["n_y"] = self.acount(m)
        w["sy"] = self.asum(m, self.y)
        w["syy"] = self.asum(m, self.y ** 2)
        mc = self.ok
        w["n_c"] = self.acount(mc)
        yc = np.where(mc, self.c, 0.0)
        w["sc"] = self.asum(mc, yc)
        w["scc"] = self.asum(mc, yc ** 2)
        mt = self.has_t
        w["n_t"] = self.acount(mt)
        tt = np.where(mt, self.tech, 0.0)
        w["st"] = self.asum(mt, tt)
        w["stt"] = self.asum(mt, tt ** 2)
        mb = self.has_t & self.ok
        w["n_tc"] = self.acount(mb)
        w["stc_t"] = self.asum(mb, tt)
        w["stc_c"] = self.asum(mb, yc)
        w["stc_tc"] = self.asum(mb, tt * yc)
        w["stc_tt"] = self.asum(mb, tt ** 2)       # 同一批半庄（技术分与修正后成绩都有）上的平方和，算相关用
        w["stc_cc"] = self.asum(mb, yc ** 2)
        self._within = w
        return w

    def within_cov_parts(self, idx: np.ndarray) -> dict:
        """账号集合 idx 里：每个账号的账号内（去均值）技术分平方和、修正后成绩平方和、两者乘积和，以及半庄数（只用技术分与修正后成绩都有的半庄）。"""
        w = self.within()
        n = np.maximum(w["n_tc"][idx], 1)
        return dict(n=w["n_tc"][idx], Stt=w["stc_tt"][idx] - w["stc_t"][idx] ** 2 / n, Scc=w["stc_cc"][idx] - w["stc_c"][idx] ** 2 / n,
                    Stc=w["stc_tc"][idx] - w["stc_t"][idx] * w["stc_c"][idx] / n)

    def window(self, N: int, min_games: int | None = None, need_tech: bool = True, horizon: int | None = None) -> dict:
        """向前看的统计量：前 N 个半庄（pos < N）与其后全部半庄（pos ≥ N）。返回的数组都以“账号”为单位，只含合格的账号（out['idx'] 是账号序号）。
        horizon = K 时（固定视野的补充检验）：其后只取紧接着的 K 个半庄（N ≤ pos < N + K），账号要打满 N + K 个半庄且其中有修正项的不少于 0.95 K。"""
        first = self.pos < N
        later = ~first if horizon is None else ((self.pos >= N) & (self.pos < N + horizon))
        n1 = self.acount(first & self.ok)
        n2 = self.acount(later & self.ok)
        sx = self.asum(first & self.ok, np.where(self.ok, self.c, 0.0))
        sxr = self.asum(first & self.ok, self.y)
        so = self.asum(later & self.ok, np.where(self.ok, self.c, 0.0))
        sor = self.asum(later & self.ok, self.y)
        nt = self.acount(first & self.has_t)
        st = self.asum(first & self.has_t, np.where(self.has_t, self.tech, 0.0))
        if horizon is None:
            sel = (self.G >= N + 1) & (n1 >= NEED_FRAC * N) & (n2 >= 1)
        else:
            sel = (self.G >= N + horizon) & (n1 >= NEED_FRAC * N) & (n2 >= NEED_FRAC * horizon)
        if need_tech:
            sel &= (nt >= NEED_TECH * N) & (self.grp_acc >= 0)
        if min_games is not None:
            sel &= self.G >= min_games
        idx = np.flatnonzero(sel)
        out = dict(idx=idx, acc=self.acc[idx], G=self.G[idx], fold=self.fold[idx], grp=self.grp_acc[idx], N=N,
                   n1=n1[idx], n2=n2[idx], xc=sx[idx] / n1[idx], xr=sxr[idx] / n1[idx], o=so[idx] / n2[idx], o_raw=sor[idx] / n2[idx],
                   nt=nt[idx], t=np.where(nt[idx] > 0, st[idx] / np.maximum(nt[idx], 1), np.nan))
        return out

    def pooled_within(self, idx: np.ndarray) -> dict:
        """账号集合 idx（账号序号）上合并的账号内方差：原始 sr²、修正后 sc²、技术分 σt²、技术分与修正后成绩的协方差 σtc 与相关。"""
        w = self.within()
        out = {}
        out["sr2"] = (w["syy"][idx] - w["sy"][idx] ** 2 / w["n_y"][idx]).sum() / (w["n_y"][idx].sum() - len(idx))
        out["sc2"] = (w["scc"][idx] - w["sc"][idx] ** 2 / np.maximum(w["n_c"][idx], 1)).sum() / (w["n_c"][idx].sum() - len(idx))
        ntt = w["n_t"][idx]
        out["st2"] = (w["stt"][idx] - w["st"][idx] ** 2 / np.maximum(ntt, 1)).sum() / max(ntt.sum() - (ntt > 0).sum(), 1)
        cp = self.within_cov_parts(idx)
        nb = cp["n"]
        dof = max(nb.sum() - (nb > 0).sum(), 1)
        sp = cp["Stc"].sum()
        # 同一批半庄上的技术分与修正后成绩的账号内方差，相关 = 协方差 ÷ √(方差 × 方差)
        vt = cp["Stt"].sum() / dof
        vc = cp["Scc"].sum() / dof
        rho = float(sp / dof / np.sqrt(vt * vc)) if vt * vc > 0 else float("nan")
        return dict(out, stc=sp / dof, n_tc=int(nb.sum()), vt_b=vt, vc_b=vc, rho_tc=rho)
