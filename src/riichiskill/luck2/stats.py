"""统计：把五类修正项汇总成（对局 × 座位）的表，算方差比、零均值检验、类别间相关、每小局效用方差。

约定
  * 一个“样本”是（对局，座位）；四个座位合在一起不区分账号（匿名）。
  * 指标 m 的权重 w_m（common.METRICS）作用在名次上：Y = w_m[名次]；一类修正项在对局里的合计 C_c[对局, 座位, 名次]，
    投影到指标上 C_c·w_m。校正后的量 Z = Y − Σ_c β_c C_c·w_m。
  * 缩放系数 β_{c,m} = Cov(Y, C_c·w_m) / Var(C_c·w_m)，在验证集通道（val）上拟合，然后用在评价期；β = 1 的结果同时给出。
  * 标准误：把对局按顺序分成 100 个块的块刀切法（方差比、相关系数、每小局效用方差）；均值检验用 SD/√n。
  * 起家项是座位常数（G(开局) − 1/4），只在四个座位合起来的意义下零均值，不进“按座位分”的均值检验。
"""
from __future__ import annotations

import json

import numpy as np

from riichiskill.replay.cache import YearCache

from . import common as C
from . import gtab as GT

CATS = C.CATS                                   # start deal ind draw ura
NODE_CATS = ("deal", "ind", "draw", "ura")
W = dict(C.METRICS)
WR = W["平均顺位"]
NB = 100                                        # 刀切块数
NTYPE = 6
N_CELL = NTYPE * 5 * 3 * 3 * 5


# ---------------------------------------------------------------------------------------------------------
# 载入
# ---------------------------------------------------------------------------------------------------------
def _corr_path(tag, year):
    return C.run_dir("corr") / f"{tag}_{year}.npz"


def games_of(tag: str, year: int) -> np.ndarray:
    """某个标签某一年的选中对局序号（升序）。"""
    gt = GT.game_table(year)
    rows = np.load(_corr_path(tag, year))["rows"].astype(np.int64)
    return np.unique(np.searchsorted(gt["klo"], rows, side="right") - 1)


class YearArr:
    """某个 (标签, 年) 的数据：选中对局的名次、四类节点修正项的逐小局表与对局合计，另有起家项。"""

    def __init__(self, tag: str, year: int, gname: str, ura_sel: str):
        self.year = year
        gt = GT.game_table(year)
        z = np.load(_corr_path(tag, year))
        self.cells = {k: z[k] for k in ("cell_n", "cell_s1", "cell_s2") if k in z.files}
        self.cells_sim = {k[4:]: z[k] for k in ("sim_cell_n", "sim_cell_s1", "sim_cell_s2") if k in z.files}
        self.adj = z["adj"] if "adj" in z.files else None
        self.stats = json.loads(str(z["stats"])) if "stats" in z.files else {}
        rows = z["rows"].astype(np.int64)
        gi = np.searchsorted(gt["klo"], rows, side="right") - 1
        self.gidx, first = np.unique(gi, return_index=True)
        self.ng = len(self.gidx)
        self.rows = rows
        self.row_game = np.searchsorted(self.gidx, gi)
        self.ranks = gt["ranks"][self.gidx].astype(np.int64)
        n = len(rows)
        self.L = {c: z[c] for c in ("deal", "ind", "draw") if c in z.files}
        u = np.load(C.run_dir("ura") / f"{gname}_{ura_sel}_{year}.npz")
        ura = np.zeros((n, 4, 4), np.float32)
        ur = u["rows"].astype(np.int64)
        pos = np.minimum(np.searchsorted(rows, ur), max(n - 1, 0))
        inb = (rows[pos] == ur) if n else np.zeros(len(ur), bool)
        ura[pos[inb]] = u["L"][inb]
        self.L["ura"] = ura
        self.ura_ref, self.ura_nrc, self.ura_pos = u["ref"][inb], u["nrc"][inb], pos[inb]
        kt = YearCache(year).kyoku_table(["bakaze", "kyoku"])
        ridx_all = kt.column("bakaze").to_numpy().astype(np.int64) * 4 + kt.column("kyoku").to_numpy().astype(np.int64) - 1
        self.ridx = np.clip(ridx_all[rows], 0, 15)
        g = GT.g_tables(year, gname)
        self.m_start = g["m_start"][rows]
        self.m_end = g["m_end"][rows]
        self.Cg = {"start": (self.m_start[first].astype(np.float64) - 0.25)}
        for c in self.L:
            self.Cg[c] = np.add.reduceat(self.L[c].reshape(n, 16).astype(np.float64), first, axis=0).reshape(-1, 4, 4)


def metric_arrays(ya: YearArr, w: np.ndarray):
    """返回 Y (ng,4) 与每类的 C·w (ng,4)。"""
    return w[ya.ranks], {c: ya.Cg[c] @ w for c in ya.Cg}


# ---------------------------------------------------------------------------------------------------------
# β 的拟合（验证集通道）
# ---------------------------------------------------------------------------------------------------------
def fit_betas(tag: str, years, gname: str, ura_sel: str = "val") -> dict:
    """{(类别, 指标): β}，β = Cov(Y, C)/Var(C)，对局×座位合并。"""
    sY = {m: np.zeros(2) for m in W}
    sC = {}
    for y in years:
        ya = YearArr(tag, y, gname, ura_sel)
        for m, w in W.items():
            Y, Cm = metric_arrays(ya, w)
            sY[m] += [Y.size, Y.sum()]
            for c, v in Cm.items():
                sC.setdefault((c, m), np.zeros(4))
                sC[(c, m)] += [v.size, v.sum(), (v * v).sum(), (Y * v).sum()]
    betas = {}
    for (c, m), (n, s1, s2, sxy) in sC.items():
        ny, sy = sY[m]
        cov = sxy / n - (s1 / n) * (sy / ny)
        var = s2 / n - (s1 / n) ** 2
        betas[(c, m)] = float(cov / var) if var > 0 else 0.0
    return betas


# ---------------------------------------------------------------------------------------------------------
# 块累计
# ---------------------------------------------------------------------------------------------------------
class BlockAcc:
    """每个键一个 (NB, 3)：个数、ΣZ、ΣZ²。"""

    def __init__(self):
        self.d = {}

    def add(self, key, Z: np.ndarray, blk: np.ndarray):
        a = self.d.setdefault(key, np.zeros((NB, 3)))
        a[:, 0] += np.bincount(blk, minlength=NB) * Z.shape[1]
        a[:, 1] += np.bincount(blk, weights=Z.sum(1), minlength=NB)
        a[:, 2] += np.bincount(blk, weights=(Z * Z).sum(1), minlength=NB)

    @staticmethod
    def var(a: np.ndarray) -> float:
        n, s1, s2 = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
        return float(s2 / n - (s1 / n) ** 2)

    def ratio(self, key, base) -> tuple[float, float]:
        a, b = self.d[key], self.d[base]
        full = self.var(a) / self.var(b)
        r = []
        for i in range(NB):
            m = np.ones(NB, bool)
            m[i] = False
            r.append(self.var(a[m]) / self.var(b[m]))
        r = np.array(r)
        return full, float(np.sqrt((NB - 1) / NB * ((r - r.mean()) ** 2).sum()))


def corr_from_blocks(a: np.ndarray) -> tuple[float, float]:
    """a (NB, 6)：n, Sx, Sy, Sxx, Syy, Sxy → 相关系数与刀切标准误。"""
    def corr(v):
        n, sx, sy, sxx, syy, sxy = v
        cov = sxy / n - sx / n * sy / n
        vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0
    full = corr(a.sum(0))
    r = np.array([corr(a.sum(0) - a[i]) for i in range(NB)])
    return float(full), float(np.sqrt((NB - 1) / NB * ((r - r.mean()) ** 2).sum()))


# ---------------------------------------------------------------------------------------------------------
# 评价期汇总
# ---------------------------------------------------------------------------------------------------------
def evaluate(tag: str, years, gname: str, ura_sel: str, betas: dict, subset: dict | None = None) -> dict:
    """流式汇总一个标签的结果。subset：{年: 对局序号数组}，只统计这些对局（植入错误的对照与正常结果在同一批对局上比较）。"""
    cnt = {}
    for y in years:
        g = games_of(tag, y)
        cnt[y] = len(np.intersect1d(g, subset[y])) if subset is not None else len(g)
    ng_total = sum(cnt.values())
    acc = BlockAcc()
    seatstat = {}
    roundstat = {}
    corr_acc = {}
    util = {}
    cells = None
    cells_sim = None
    adj = np.zeros(3)
    ura_cell = np.zeros((N_CELL, 4, 2, 3))
    offset = 0
    n_rows = 0
    for y in years:
        ya = YearArr(tag, y, gname, ura_sel)
        keep_g = np.isin(ya.gidx, subset[y]) if subset is not None else np.ones(ya.ng, bool)
        sel = np.nonzero(keep_g)[0]
        blk_all = (np.arange(offset, offset + len(sel)) * NB // ng_total).astype(np.int64)
        blk = np.zeros(ya.ng, np.int64)
        blk[sel] = blk_all
        offset += len(sel)
        blk_s = blk[sel]
        for m, w in W.items():
            Y, Cm = metric_arrays(ya, w)
            Y, Cm = Y[sel], {c: v[sel] for c, v in Cm.items()}
            acc.add((m, "raw"), Y, blk_s)
            tot1, totb, nod1, nodb = np.zeros_like(Y), np.zeros_like(Y), np.zeros_like(Y), np.zeros_like(Y)
            for c in CATS:
                b = betas[(c, m)]
                acc.add((m, c, "fit"), Y - b * Cm[c], blk_s)
                acc.add((m, c, "one"), Y - Cm[c], blk_s)
                tot1 += Cm[c]
                totb += b * Cm[c]
                if c != "start":
                    nod1 += Cm[c]
                    nodb += b * Cm[c]
            acc.add((m, "total", "one"), Y - tot1, blk_s)
            acc.add((m, "total", "fit"), Y - totb, blk_s)
            acc.add((m, "nodes", "one"), Y - nod1, blk_s)
            acc.add((m, "nodes", "fit"), Y - nodb, blk_s)
        Cr = {c: (ya.Cg[c] @ WR)[sel] for c in ya.Cg}
        Cr["nodes"] = sum(Cr[c] for c in NODE_CATS)
        for c in NODE_CATS + ("nodes",):
            for s in range(4):
                a = seatstat.setdefault((c, s), np.zeros(3))
                a += [len(sel), Cr[c][:, s].sum(), (Cr[c][:, s] ** 2).sum()]
        for i, ci in enumerate(CATS):
            for cj in CATS[i + 1:]:
                a = corr_acc.setdefault((ci, cj), np.zeros((NB, 6)))
                x, z = Cr[ci], Cr[cj]
                a[:, 0] += np.bincount(blk_s, minlength=NB) * 4
                a[:, 1] += np.bincount(blk_s, weights=x.sum(1), minlength=NB)
                a[:, 2] += np.bincount(blk_s, weights=z.sum(1), minlength=NB)
                a[:, 3] += np.bincount(blk_s, weights=(x * x).sum(1), minlength=NB)
                a[:, 4] += np.bincount(blk_s, weights=(z * z).sum(1), minlength=NB)
                a[:, 5] += np.bincount(blk_s, weights=(x * z).sum(1), minlength=NB)
        # 逐小局
        rkeep = keep_g[ya.row_game]
        rg = ya.row_game[rkeep]
        rblk = blk[rg]
        u = (ya.m_end[rkeep].astype(np.float64) - ya.m_start[rkeep].astype(np.float64)) @ WR            # (n, 4)
        Lr = {c: ya.L[c][rkeep].astype(np.float64) @ WR for c in NODE_CATS}
        allL = sum(Lr.values())
        Lr["nodes"] = allL
        ridx = ya.ridx[rkeep]
        n_rows += len(u)
        for c in NODE_CATS + ("nodes",):
            for s in range(4):
                a = roundstat.setdefault((c, s), np.zeros((16, 3)))
                v = Lr[c][:, s]
                a[:, 0] += np.bincount(ridx, minlength=16)
                a[:, 1] += np.bincount(ridx, weights=v, minlength=16)
                a[:, 2] += np.bincount(ridx, weights=v * v, minlength=16)

        def addu(key, zz):
            a = util.setdefault(key, np.zeros((NB, 3)))
            a[:, 0] += np.bincount(rblk, minlength=NB) * 4
            a[:, 1] += np.bincount(rblk, weights=zz.sum(1), minlength=NB)
            a[:, 2] += np.bincount(rblk, weights=(zz * zz).sum(1), minlength=NB)
        addu(("raw",), u)
        addu(("nodes", "one"), u - allL)
        addu(("nodes", "fit"), u - sum(betas[(c, "平均顺位")] * Lr[c] for c in NODE_CATS))
        for c in NODE_CATS:
            addu((c, "one"), u - Lr[c])
            addu((c, "fit"), u - betas[(c, "平均顺位")] * Lr[c])
        if "cell_n" in ya.cells:
            if cells is None:
                cells = {k: v.copy() for k, v in ya.cells.items()}
            else:
                for k in cells:
                    cells[k] += ya.cells[k]
        if ya.cells_sim:
            if cells_sim is None:
                cells_sim = {k: v.copy() for k, v in ya.cells_sim.items()}
            else:
                for k in cells_sim:
                    cells_sim[k] += ya.cells_sim[k]
        if ya.adj is not None:
            adj += ya.adj
        # 里宝的格子：参照座位 = 第一个和了者
        pos = ya.ura_pos
        rm = keep_g[ya.row_game[pos]]
        if rm.any():
            Lu = ya.L["ura"][pos[rm]].astype(np.float64)
            ref = ya.ura_ref[rm]
            idx = (ref[:, None] + np.arange(4)[None, :]) % 4
            Lrel = np.take_along_axis(Lu, idx[:, :, None], axis=1)
            v = np.stack([Lrel @ WR, Lrel[:, :, 0]], axis=-1)                                           # (n, 4, 2)
            seg = np.minimum(ya.ridx[pos[rm]] // 4, 4)
            cell = (((4 * 5 + seg) * 3 + 1) * 3 + ya.ura_nrc[rm]) * 5
            np.add.at(ura_cell[..., 0], cell, 1.0)
            np.add.at(ura_cell[..., 1], cell, v)
            np.add.at(ura_cell[..., 2], cell, v * v)
    return dict(acc=acc, seatstat=seatstat, roundstat=roundstat, corr=corr_acc, util=util, cells=cells, cells_sim=cells_sim,
                adj=adj, ura_cell=ura_cell, ng=ng_total, n_rows=n_rows)


# ---------------------------------------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------------------------------------
CAT_NAME = {"start": "起家", "deal": "配牌", "ind": "宝牌指示牌", "draw": "摸牌", "ura": "里宝", "nodes": "节点四类合计",
            "total": "五类合计"}


def variance_rows(res: dict, betas: dict) -> list:
    """每个指标 × 每类（单独、合计）的方差比。返回行：指标、类别、β 拟合的比值与 SE、β=1 的比值与 SE、β。"""
    acc = res["acc"]
    out = []
    for m in W:
        raw = acc.var(acc.d[(m, "raw")])
        for c in list(CATS) + ["nodes", "total"]:
            rf, sf = acc.ratio((m, c, "fit"), (m, "raw"))
            r1, s1 = acc.ratio((m, c, "one"), (m, "raw"))
            b = betas.get((c, m), float("nan"))
            out.append([m, CAT_NAME[c], raw, rf, sf, r1, s1, b])
    return out


def cell_summary(res: dict, nmin: int = 200, which: str = "obs") -> list:
    """零均值检验：每种节点（含合计）× 角色（参照座位 / 另外三个座位）× 标量，z = ΣL/√ΣL² 的汇总。
    which="obs"：实际结果；which="sim"：零假设孪生（每个节点按同一组概率另抽一个结果，同样的网络、同样的格子；里宝没有孪生）。
    “全部”不含里宝（里宝的格子只有一种摸牌者状态，单独列出）。"""
    if which == "sim":
        cc = res["cells_sim"]
        uc = np.zeros_like(res["ura_cell"])
    else:
        cc = res["cells"]
        uc = res["ura_cell"]
    cn, s1, s2 = cc["cell_n"].copy(), cc["cell_s1"].copy(), cc["cell_s2"].copy()
    cn += uc[:, 0, 0, 0]
    s1 += uc[..., 1]
    s2 += uc[..., 2]
    names = ["开局宝牌指示牌", "摸牌", "岭上牌", "杠宝牌指示牌", "里宝", "配牌"]
    rows = []
    T = np.arange(N_CELL) // (5 * 3 * 3 * 5)
    for mi, mname in enumerate(["平均顺位尺度", "一位概率"]):
        for t in list(range(NTYPE)) + [-1]:
            if t == 4 and which == "sim":
                continue
            sel = (T == t) if t >= 0 else (T != 4)
            sel = sel & (cn >= nmin)
            for role, js in (("参照座位", [0]), ("另外三个座位", [1, 2, 3])):
                zs = []
                for j in js:
                    ok = sel & (s2[:, j, mi] > 0)
                    zs.append(s1[ok, j, mi] / np.sqrt(s2[ok, j, mi]))
                z = np.concatenate(zs) if zs else np.zeros(0)
                nn = int(cn[sel].sum())
                rows.append([mname, names[t] if t >= 0 else "全部（不含里宝）", role, int(sel.sum()), nn,
                             float(z.mean()) if len(z) else float("nan"), float(z.std()) if len(z) else float("nan"),
                             float((np.abs(z) > 3).mean()) if len(z) else float("nan"),
                             float(np.abs(z).max()) if len(z) else float("nan")])
    return rows
