"""IND-3：一个房间全部账号的半庄记录（按账号、按先后排好），以及任意区间 [b, e)（相对账号起点的第几个半庄）上的账号层汇总。

数据入口：~/riichiskill/ms/runs/ind1/{jade,throne}_games.parquet（IND-1 做的账号半庄表，只读）。
  c = y − L = 牌运修正后的得分（玉之间：IND-FINAL 起是重建的终局成绩 ŷ 减旧格式修正项 L_final；王座之间：完整修正后的真实终局成绩），y = 原始得分（玉之间 = ŷ）。
  行集 = 表里有修正项的行（玉之间的终局成绩表没有缺修正项的行；旧的截断成绩表缺 398 行；王座之间的表里本来就没有），账号的半庄次序 = 日期、对局序号、对局编号、座位。
半庄的分半：
  按打牌日单双：账号第 k 个打牌日（0 起，从账号第一个半庄起数）的半庄放进第 k 号 % 2 的那一半（同一天的半庄在同一半里）；
  按序号单双：账号第 j 个半庄（0 起）放进 j % 2 那一半。
全部是 numpy，累计和（前缀和）里取区间的和；个别账号的数只在内存里。
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import w_paths as WP
from .window import fold_of


def _c0(v):
    return np.r_[0.0, np.cumsum(v)]


class Rec:
    """一个房间的账号半庄记录。"""

    def __init__(self, room: str, drop_nan: bool = True, with_tech: bool = True):
        self.room = room
        path = WP.RUN1 / f"{room}_games.parquet"
        has_vf = "vf" in pl.scan_parquet(path).collect_schema().names()
        df = pl.read_parquet(path, columns=["acc", "date", "y", "L", "tech", "grp"] + (["vf"] if has_vf else []))
        acc = df["acc"].to_numpy().astype(np.int64)
        y = df["y"].to_numpy().astype(np.float64)
        L = df["L"].to_numpy().astype(np.float64)
        keep = ~np.isnan(L) if drop_nan else np.ones(len(acc), bool)
        self.n_dropped = int((~keep).sum())
        c = y - L
        date = df["date"].to_numpy().astype(np.int64)
        tech = df["tech"].to_numpy().astype(np.float64)
        grp = df["grp"].to_numpy().astype(np.int64)
        # vf = 最后一局的残余方差 Var(y | 牌谱)（玉之间终局成绩表才有；王座之间与截断成绩的表没有 = 0）。
        # 真实终局成绩 = ŷ + 残余，残余与牌谱里的一切无关：原始成绩的账号内方差 = ŷ 的账号内方差 + vf 的平均；修正后的档（ŷ − L_final）不加。
        vf = df["vf"].to_numpy().astype(np.float64) if has_vf else np.zeros(len(acc))
        self.has_vf = bool(has_vf)
        if not keep.all():
            acc, y, c, date, tech, grp, vf = acc[keep], y[keep], c[keep], date[keep], tech[keep], grp[keep], vf[keep]
        del df
        self.start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
        self.G = (np.r_[self.start[1:], len(acc)] - self.start).astype(np.int64)
        self.n_acc = len(self.start)
        self.n_row = len(acc)
        self.acc_id = acc[self.start]
        self.aidx = np.repeat(np.arange(self.n_acc), self.G)
        self.pos = (np.arange(self.n_row) - np.repeat(self.start, self.G)).astype(np.int64)
        self.date = date
        self.c, self.y = c, y
        self.vf = vf
        self.vfs = _c0(vf)                                  # 残余方差的前缀和（原始成绩的账号内方差要加上区间里的平均）
        self.vf_mean = float(vf.mean())
        self.fold = fold_of(self.acc_id)
        # 打牌日序号（账号内 0 起）
        newday = np.r_[1, (np.diff(date) != 0) | (np.diff(acc) != 0)].astype(np.int64)
        dg = np.cumsum(newday)
        self.dr = dg - dg[np.repeat(self.start, self.G)]
        self.hd = (self.dr % 2).astype(np.int8)            # 0 = A 半（偶数日），1 = B 半
        self.hp = (self.pos % 2).astype(np.int8)           # 0 = 偶数序号（第 0、2、4… 个），1 = 奇数序号
        cm = float(c.mean())
        ym = float(y.mean())
        self.c_mean, self.y_mean = cm, ym
        c0, y0 = c - cm, y - ym
        d0 = self.hd == 0
        p0 = self.hp == 0
        self.cs = _c0(c)
        self.cs2 = _c0(c0 ** 2)
        self.cs0 = _c0(c0)                                  # 去中心的一阶和（算方差用）
        self.csA = _c0(np.where(d0, c, 0.0))
        self.nA = np.r_[0, np.cumsum(d0)].astype(np.int64)
        self.csE = _c0(np.where(p0, c, 0.0))
        self.nE = np.r_[0, np.cumsum(p0)].astype(np.int64)
        self.ys = _c0(y)
        self.ys2 = _c0(y0 ** 2)
        self.ys0 = _c0(y0)
        self.has_tech = False
        if with_tech:
            ht = ~np.isnan(tech)
            self.has_tech = bool(ht.any())
            tm = float(np.nanmean(tech)) if ht.any() else 0.0
            self.t_mean = tm
            t = np.where(ht, tech, 0.0)
            t0 = np.where(ht, tech - tm, 0.0)
            self.ts = _c0(t)
            self.ts0 = _c0(t0)
            self.ts2 = _c0(t0 ** 2)
            self.tn = np.r_[0, np.cumsum(ht)].astype(np.int64)
            self.tsE = _c0(np.where(p0, t, 0.0))
            self.tnE = np.r_[0, np.cumsum(ht & p0)].astype(np.int64)
            self.tsA = _c0(np.where(d0, t, 0.0))
            self.tnA = np.r_[0, np.cumsum(ht & d0)].astype(np.int64)
            ga = np.full(self.n_acc, -1, np.int64)
            ga[self.aidx[ht]] = grp[ht]
            self.grp_acc = ga
            self.tech_row = tech
        else:
            self.grp_acc = np.full(self.n_acc, -1, np.int64)

    # ------------------------------------------------------------------------------------------------
    def ids_ge(self, n: int) -> np.ndarray:
        """打满 n 个半庄的账号序号。"""
        return np.flatnonzero(self.G >= n)

    def seg(self, ids: np.ndarray, b: int, e: int) -> dict:
        """账号 ids 的第 [b, e) 个半庄（0 起，相对各自的起点；要求 G ≥ e）上的汇总。返回 dict（数组按 ids 对齐）：
        n；x = 修正后平均；xr = 原始平均；s2 = 修正后得分的样本方差；s2r = 原始得分的样本方差（有 vf 时 = ŷ 的样本方差 + 区间里 vf 的平均，即真实终局成绩的账号内方差）；
        nA、xA、nB、xB = 按打牌日分半的个数与平均（A = 偶数日，B = 奇数日）；nE、xE、nO、xO = 按序号分半的个数与平均（E = 偶数序号）。"""
        a = self.start[ids] + b
        z = self.start[ids] + e
        n = e - b
        S = lambda P: P[z] - P[a]
        x = S(self.cs) / n
        out = dict(n=n, x=x, xr=S(self.ys) / n)
        if n >= 2:
            s0, s2 = S(self.cs0), S(self.cs2)
            out["s2"] = (s2 - s0 ** 2 / n) / (n - 1)
            r0, r2 = S(self.ys0), S(self.ys2)
            out["s2r"] = (r2 - r0 ** 2 / n) / (n - 1) + S(self.vfs) / n
        else:
            out["s2"] = np.full(len(ids), np.nan)
            out["s2r"] = np.full(len(ids), np.nan)
        nA = S(self.nA)
        nB = n - nA
        sA = S(self.csA)
        sT = S(self.cs)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.update(nA=nA, nB=nB, xA=np.where(nA > 0, sA / np.maximum(nA, 1), np.nan), xB=np.where(nB > 0, (sT - sA) / np.maximum(nB, 1), np.nan))
        nE = S(self.nE)
        nO = n - nE
        sE = S(self.csE)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.update(nE=nE, nO=nO, xE=np.where(nE > 0, sE / np.maximum(nE, 1), np.nan), xO=np.where(nO > 0, (sT - sE) / np.maximum(nO, 1), np.nan))
        return out

    def tseg(self, ids: np.ndarray, b: int, e: int) -> dict:
        """技术分在区间 [b, e) 上的汇总：nt = 有技术分的半庄数；t = 平均；t2 = 样本方差；按序号分半 tE/tO（个数 ntE/ntO）；按打牌日分半 tA/tB。"""
        a = self.start[ids] + b
        z = self.start[ids] + e
        S = lambda P: P[z] - P[a]
        nt = S(self.tn).astype(np.float64)
        st = S(self.ts)
        out = dict(nt=nt)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["t"] = np.where(nt > 0, st / np.maximum(nt, 1), np.nan)
            s0, s2 = S(self.ts0), S(self.ts2)
            out["t2"] = np.where(nt > 1, (s2 - s0 ** 2 / np.maximum(nt, 1)) / np.maximum(nt - 1, 1), np.nan)
            ntE = S(self.tnE).astype(np.float64)
            ntO = nt - ntE
            sE = S(self.tsE)
            out.update(ntE=ntE, ntO=ntO, tE=np.where(ntE > 0, sE / np.maximum(ntE, 1), np.nan), tO=np.where(ntO > 0, (st - sE) / np.maximum(ntO, 1), np.nan))
            ntA = S(self.tnA).astype(np.float64)
            ntB = nt - ntA
            sA = S(self.tsA)
            out.update(ntA=ntA, ntB=ntB, tA=np.where(ntA > 0, sA / np.maximum(ntA, 1), np.nan), tB=np.where(ntB > 0, (st - sA) / np.maximum(ntB, 1), np.nan))
        return out

    def window_bounds(self, N: int, w: int | None) -> tuple[int, int]:
        """前 N 个半庄里最后 w 个半庄（w = None 或 ≥ N：整段）的区间 [b, e)。"""
        if w is None or w >= N:
            return 0, N
        return N - int(w), N
