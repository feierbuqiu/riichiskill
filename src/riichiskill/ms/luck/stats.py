"""MS-4 的统计汇总：方差比（按房间、年份、合计，三种计分，五类修正项）、VAL-3a 的 C1–C5 检验（C6 账号层在 accounts.py）。

约定（与 riichiskill.luck2.stats 相同，只换了数据来源）
  * 一个“样本”是（对局，座位）。名次指示量 e_r；计分 w 作用在名次上，Y = w[名次]；一类修正项在对局里的合计 C_c[对局, 座位, 名次]，
    投影到计分上 C_c·w；修正后的量 Z = Y − Σ_c C_c·w（β = 1，数学保证无偏的做法，不拟合缩放系数）。
  * 方差比 = Var(Z)/Var(Y)；标准误：把范围内的对局按顺序分成 100 个块的块刀切法（BlockAcc、corr_from_blocks 直接取自 luck2.stats）。
  * C1 格子零均值：luck2.stats.cell_summary（按节点种类 × 角色汇总 z）；C2 按起家座位的均值；C3 局序 × 座位的均值；
    C4 类别间相关；C5 相邻摸牌节点的修正项乘积。
"""
from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from riichiskill.luck2.stats import NB, BlockAcc, cell_summary, corr_from_blocks  # noqa: F401  (直接取用，不改)

from . import common as C

CATS = C.CATS
NODE_CATS = C.NODE_CATS
WR = C.METRICS["mean_rank"]
CAT_NAME = {"start": "起家", "deal": "配牌", "ind": "宝牌指示牌", "draw": "摸牌", "ura": "里宝", "nodes": "节点四类合计", "total": "五类合计"}
N_CELL = 1350


def read_export(path, cols=None) -> dict:
    """导出表 → 名次 (ng,4)（0..3）与各类修正项 (ng,4,4)（座位 × 名次分量）。要求行序是（对局 × 4 个座位）。"""
    t = pq.read_table(path, columns=cols)
    n = t.num_rows
    assert n % 4 == 0
    ng = n // 4
    seat = t["seat"].to_numpy().reshape(ng, 4)
    assert (seat == np.arange(4)[None, :]).all(), "导出表的行序不是（对局 × 座位 0..3）"
    out = dict(game_id=t["game_id"].to_numpy(zero_copy_only=False).reshape(ng, 4)[:, 0], ng=ng,
               ranks=t["final_rank"].to_numpy().reshape(ng, 4).astype(np.int64) - 1,
               n_kyoku=t["n_kyoku"].to_numpy().reshape(ng, 4)[:, 0].astype(np.int64))
    for c in CATS:
        if f"{c}_r1" in t.column_names:
            out[c] = np.stack([t[f"{c}_r{r}"].to_numpy().reshape(ng, 4) for r in range(1, 5)], axis=-1).astype(np.float64)
    for c in CATS:
        if f"{c}_pts" in t.column_names:
            out[f"{c}_pts"] = t[f"{c}_pts"].to_numpy().reshape(ng, 4).astype(np.float64)
    return out


def metric_arrays(d: dict, w: np.ndarray, cats=CATS):
    """Y (ng,4) 与每类的 C·w (ng,4)。"""
    return w[d["ranks"]], {c: d[c] @ w for c in cats if c in d}


class ScopeAcc:
    """一个范围（若干个房间-年份）上的方差比累计：按范围内对局顺序分成 NB 块。"""

    def __init__(self, ng_total: int):
        self.ng_total = ng_total
        self.offset = 0
        self.acc = BlockAcc()
        self.seat = {}
        self.corr = {}

    def add_year(self, d: dict, metrics=None, want_c2=False, want_c4=False):
        ng = d["ng"]
        blk = ((np.arange(ng) + self.offset) * NB // self.ng_total).astype(np.int64)
        for m, w in (metrics or C.METRICS).items():
            Y, Cm = metric_arrays(d, w)
            self.acc.add((m, "raw"), Y, blk)
            tot = np.zeros_like(Y)
            nod = np.zeros_like(Y)
            for c in CATS:
                self.acc.add((m, c), Y - Cm[c], blk)
                tot += Cm[c]
                if c != "start":
                    nod += Cm[c]
            self.acc.add((m, "nodes"), Y - nod, blk)
            self.acc.add((m, "total"), Y - tot, blk)
        if want_c2 or want_c4:
            Cr = {c: d[c] @ WR for c in CATS}
            Cr["nodes"] = sum(Cr[c] for c in NODE_CATS)
            if want_c2:
                for c in list(NODE_CATS) + ["nodes"]:
                    for s in range(4):
                        a = self.seat.setdefault((c, s), np.zeros(3))
                        a += [ng, Cr[c][:, s].sum(), (Cr[c][:, s] ** 2).sum()]
            if want_c4:
                for i, ci in enumerate(CATS):
                    for cj in CATS[i + 1:]:
                        a = self.corr.setdefault((ci, cj), np.zeros((NB, 6)))
                        x, z = Cr[ci], Cr[cj]
                        a[:, 0] += np.bincount(blk, minlength=NB) * 4
                        a[:, 1] += np.bincount(blk, weights=x.sum(1), minlength=NB)
                        a[:, 2] += np.bincount(blk, weights=z.sum(1), minlength=NB)
                        a[:, 3] += np.bincount(blk, weights=(x * x).sum(1), minlength=NB)
                        a[:, 4] += np.bincount(blk, weights=(z * z).sum(1), minlength=NB)
                        a[:, 5] += np.bincount(blk, weights=(x * z).sum(1), minlength=NB)
        self.offset += ng

    def variance_rows(self, scope: str, metrics=None) -> list:
        rows = []
        for m in (metrics or C.METRICS):
            raw = self.acc.var(self.acc.d[(m, "raw")])
            for c in list(CATS) + ["nodes", "total"]:
                r, se = self.acc.ratio((m, c), (m, "raw"))
                rows.append([scope, C.METRIC_ZH[m], CAT_NAME[c], self.ng_total, raw, r, se])
        return rows

    def seat_rows(self, scope: str) -> list:
        rows = []
        for c in list(NODE_CATS) + ["nodes"]:
            for s in range(4):
                n, s1, s2 = self.seat[(c, s)]
                m = s1 / n
                se = np.sqrt(max(s2 / n - m * m, 0) / n)
                rows.append([scope, CAT_NAME[c], f"座位{s}", int(n), m, se, m / se if se > 0 else float("nan")])
            n = sum(self.seat[(c, s)][0] for s in range(4))
            s1 = sum(self.seat[(c, s)][1] for s in range(4))
            s2 = sum(self.seat[(c, s)][2] for s in range(4))
            m = s1 / n
            se = np.sqrt(max(s2 / n - m * m, 0) / n)
            rows.append([scope, CAT_NAME[c], "合并四座位（恒等式）", int(n), m, se, m / se if se > 0 else float("nan")])
        return rows

    def corr_rows(self, scope: str) -> list:
        rows = []
        for (a, b), arr in self.corr.items():
            r, se = corr_from_blocks(arr)
            rows.append([scope, CAT_NAME[a], CAT_NAME[b], r, se, r / se if se > 0 else float("nan")])
        return rows


class RowAcc:
    """小局行层面的累计：C1 的格子（来自分片）、C3 局序 × 座位、C5 相邻摸牌乘积、里宝的格子。"""

    def __init__(self):
        self.cells = None
        self.cells_sim = None
        self.cells_e = {0: None, 1: None}
        self.cells_sim_e = {0: None, 1: None}
        self.adj = np.zeros(3)
        self.roundstat = {}
        self.ura_cell = np.zeros((N_CELL, 4, 2, 3))
        self.n_rows = 0

    @staticmethod
    def _plus(a, b):
        if b is None:
            return a
        if a is None:
            return {k: v.copy() for k, v in b.items()}
        for k in a:
            a[k] += b[k]
        return a

    def add_shard(self, z: dict, ridx_of_row: np.ndarray, ura_L: np.ndarray | None):
        """z：分片文件的内容；ridx_of_row：分片各小局行的局序（0..15）；ura_L：与分片行对齐的里宝修正 (n,4,4)（没有为 None）。"""
        def pick(prefix, suffix=""):
            if f"{prefix}cell_n{suffix}" not in z:
                return None
            return {k: z[f"{prefix}{k}{suffix}"] for k in ("cell_n", "cell_s1", "cell_s2")}
        self.cells = self._plus(self.cells, pick(""))
        self.cells_sim = self._plus(self.cells_sim, pick("sim_"))
        for e in (0, 1):
            self.cells_e[e] = self._plus(self.cells_e[e], pick("", f"_e{e}"))
            self.cells_sim_e[e] = self._plus(self.cells_sim_e[e], pick("sim_", f"_e{e}"))
        self.adj += np.asarray(z["adj"], np.float64)
        n = len(z["rows"])
        self.n_rows += n
        Lr = {c: z[c].astype(np.float64) @ WR for c in ("deal", "ind", "draw")}
        Lr["ura"] = (ura_L.astype(np.float64) @ WR) if ura_L is not None else np.zeros((n, 4))
        Lr["nodes"] = Lr["deal"] + Lr["ind"] + Lr["draw"] + Lr["ura"]
        for c in list(NODE_CATS) + ["nodes"]:
            for s in range(4):
                a = self.roundstat.setdefault((c, s), np.zeros((16, 3)))
                v = Lr[c][:, s]
                a[:, 0] += np.bincount(ridx_of_row, minlength=16)
                a[:, 1] += np.bincount(ridx_of_row, weights=v, minlength=16)
                a[:, 2] += np.bincount(ridx_of_row, weights=v * v, minlength=16)

    def merge(self, o: "RowAcc"):
        self.cells = self._plus(self.cells, o.cells)
        self.cells_sim = self._plus(self.cells_sim, o.cells_sim)
        for e in (0, 1):
            self.cells_e[e] = self._plus(self.cells_e[e], o.cells_e[e])
            self.cells_sim_e[e] = self._plus(self.cells_sim_e[e], o.cells_sim_e[e])
        self.adj += o.adj
        self.n_rows += o.n_rows
        self.ura_cell += o.ura_cell
        for k, v in o.roundstat.items():
            if k in self.roundstat:
                self.roundstat[k] += v
            else:
                self.roundstat[k] = v.copy()

    def add_ura_cells(self, ura_L: np.ndarray, ref: np.ndarray, nrc: np.ndarray, ridx: np.ndarray):
        """里宝格子（节点种类 4，摸牌者状态 1 = 立直，参照座位 = 第一个和了者；同 luck2.stats.evaluate）。"""
        if len(ura_L) == 0:
            return
        idx = (ref[:, None] + np.arange(4)[None, :]) % 4
        Lrel = np.take_along_axis(ura_L.astype(np.float64), idx[:, :, None], axis=1)
        v = np.stack([Lrel @ WR, Lrel[:, :, 0]], axis=-1)                       # (n, 4, 2)
        seg = np.minimum(ridx // 4, 4)
        cell = (((4 * 5 + seg) * 3 + 1) * 3 + nrc) * 5
        np.add.at(self.ura_cell[..., 0], cell, 1.0)
        np.add.at(self.ura_cell[..., 1], cell, v)
        np.add.at(self.ura_cell[..., 2], cell, v * v)

    def cell_rows(self, scope: str, which_cells: dict, which_sim: dict | None, use_ura: bool, nmins=(200, 5000)) -> list:
        out = []
        for nm in nmins:
            for src, key in (("实际", "obs"), ("零假设孪生", "sim")):
                if key == "sim" and which_sim is None:
                    continue
                res = dict(cells=which_cells, cells_sim=which_sim,
                           ura_cell=self.ura_cell if use_ura else np.zeros_like(self.ura_cell))
                out += [[scope, nm, src] + r for r in cell_summary(res, nm, key)]
        return out

    def round_rows(self, scope: str) -> list:
        rows = []
        for c in list(NODE_CATS) + ["nodes"]:
            zs = []
            for s in range(4):
                a = self.roundstat[(c, s)]
                for j in range(16):
                    n, s1, s2 = a[j]
                    if n < 100:
                        continue
                    m = s1 / n
                    se = np.sqrt(max(s2 / n - m * m, 0) / n)
                    z = m / se if se > 0 else float("nan")
                    zs.append(z)
                    rows.append([scope, CAT_NAME[c], f"局序{j}", f"座位{s}", int(n), m, se, z])
            zs = np.array(zs)
            rows.append([scope, CAT_NAME[c], "汇总", "局序×座位", len(zs), float(np.nanmean(zs)), float(np.nanstd(zs)),
                         float((np.abs(zs) > 3).mean())])
        return rows

    def adj_row(self, scope: str) -> list:
        n, sp, sp2 = self.adj
        return [scope, int(n), sp / max(n, 1), sp / np.sqrt(sp2) if sp2 > 0 else float("nan")]
