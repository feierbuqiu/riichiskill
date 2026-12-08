"""MS-5 第一步的零均值检验、格子检验与植入错误的分析（A 通道数据块，b5analysis.a_part 的输出）。

零均值检验的单位是（对局，座位）样本：一类修正项在计分 w 上的合计（名次部分 + 素点部分），均值与 100 块刀切的标准误、z。
  * 修正项是鞅差，只要节点算不算进去在节点发生之前就确定，任何一类、任何一组、任何座位、任何年份的合计均值都应当是 0。
  * 全体座位合并的均值对名次部分是恒等的 0（四个座位的名次概率之和恒为 1），所以真正的检验在分座位的均值上（起家座位 0..3）。
  * 零假设孪生：每个节点按同一组概率另抽一个结果，算同样的修正项；孪生满足零假设，用来看这套检验自身的 z 的分布。
植入错误的偏差 = 错误做法下修正项合计的均值（分座位），以及该做法下的方差比。
"""
from __future__ import annotations

import numpy as np

from riichiskill.luck2.stats import cell_summary

from . import b5common as C
from . import b5stats as S

NB = S.NB
N_CELL = 1350
CLS6 = ["deal0", "deal1", "ind0", "ind1", "draw0", "draw1"]
CLS_COLS = {c: [c + "_R", c + "_P"] for c in CLS6}
G0 = CLS_COLS["deal0"] + CLS_COLS["ind0"] + CLS_COLS["draw0"]
G1 = CLS_COLS["deal1"] + CLS_COLS["ind1"] + CLS_COLS["draw1"]

# (键, 中文名, {列: 系数}, 孪生可用)。起家项不是鞅差（它的分座位均值就是起家座位的优势，不是检验的对象），不在零均值检验里；
# 事先定的修正项合计 = 起家 + 第 0 组节点，其分座位均值同样含起家项，所以检验取“第 0 组节点合计”。
STATS = [
    ("deal0", "配牌·南四局之前", {c: 1.0 for c in CLS_COLS["deal0"]}, True),
    ("deal1", "配牌·南四局及以后", {c: 1.0 for c in CLS_COLS["deal1"]}, True),
    ("ind0", "开局宝牌指示牌·南四局之前", {c: 1.0 for c in CLS_COLS["ind0"]}, True),
    ("ind1", "开局宝牌指示牌·南四局及以后", {c: 1.0 for c in CLS_COLS["ind1"]}, True),
    ("draw0", "摸牌·南四局之前", {c: 1.0 for c in CLS_COLS["draw0"]}, True),
    ("draw1", "摸牌·南四局及以后", {c: 1.0 for c in CLS_COLS["draw1"]}, True),
    ("g0", "节点合计·南四局之前", {c: 1.0 for c in G0}, True),
    ("g1", "节点合计·南四局及以后", {c: 1.0 for c in G1}, True),
    ("nodes", "节点合计·全部", {c: 1.0 for c in G0 + G1}, True),
    ("ak_draw0", "开杠之后·摸牌·南四局之前（全信息）", {"ak_draw0": 1.0}, False),
    ("ak_draw1", "开杠之后·摸牌·南四局及以后（全信息）", {"ak_draw1": 1.0}, False),
    ("ak_ind", "开杠之后·杠宝牌指示牌（全信息）", {"ak_ind": 1.0}, False),
    ("ura", "里宝（MS-4）", {"ura": 1.0}, False),
    ("plant_p1", "植入错误一：只算不是最后一个小局的节点（开杠之前）", {"wrong": 1.0, "start": -1.0}, False),
]
STAT_ZH = {k: z for k, z, _, _ in STATS}
SEAT_SCOPES = ("throne", "throne_e0", "throne_e1", "jade")       # 分座位检验的范围
SEAT_STATS = {k for k, _, _, _ in STATS}                         # 所有量都分座位
YEAR_STATS = ("g0", "g1", "nodes")                               # 分年份检验的量


def scope_defs():
    """范围名 → 数据块掩码函数。"""
    d = {}
    ones = lambda p: np.ones(len(p["games"]), bool)
    d["fit"] = lambda p: p["era"] == 0
    d["fit_f0"] = lambda p: (p["era"] == 0) & (p["fold"] == 0)
    d["fit_f1"] = lambda p: (p["era"] == 0) & (p["fold"] == 1)
    d["throne"] = lambda p: ones(p) & (p["room"] == "throne")
    d["throne_e0"] = lambda p: (p["era"] == 0) & (p["room"] == "throne")
    d["throne_e1"] = lambda p: (p["era"] == 1) & (p["room"] == "throne")
    d["jade"] = lambda p: ones(p) & (p["room"] == "jade")
    for y in range(2019, 2025):
        d[f"throne_{y}"] = (lambda yy: lambda p: ones(p) & (p["room"] == "throne") & (p["year"] == yy))(y)
    for y in (2019, 2020):
        d[f"jade_{y}"] = (lambda yy: lambda p: ones(p) & (p["room"] == "jade") & (p["year"] == yy))(y)
    return d


SCOPE_ZH = {"fit": "A 指定牌时期（估系数的范围）", "throne": "王座之间 全部", "throne_e0": "王座之间 指定牌时期", "throne_e1": "王座之间 真实摸牌时期（装作旧格式）",
            "jade": "玉之间 A", "B_total": "玉之间旧格式（B 通道）合计", "B_p1": "玉之间旧格式 第一档（指定账号与 201 个半庄以上账号的对局）",
            "B_p2": "玉之间旧格式 第二档", "B_p3": "玉之间旧格式 第三档"}
B_STATS = [s for s in STATS if s[0] not in ("ak_draw0", "ak_draw1", "ak_ind", "ura", "plant_p1")]


def scope_zh(k: str) -> str:
    return SCOPE_ZH.get(k, k.replace("throne_", "王座之间 ").replace("jade_", "玉之间 A ").replace("B_", "玉之间旧格式 "))


class BlockMean:
    """（对局，座位）样本的均值，按块累计，块刀切标准误。"""

    def __init__(self):
        self.n = np.zeros(NB)
        self.s = np.zeros(NB)

    def add(self, x: np.ndarray, blk: np.ndarray):
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            x = x[:, None]
        k = x.shape[1]
        self.n += np.bincount(blk, minlength=NB) * k
        self.s += np.bincount(blk, weights=x.sum(1), minlength=NB)

    def result(self) -> tuple[float, float, float, float]:
        n = self.n.sum()
        if n == 0:
            return 0.0, float("nan"), float("nan"), float("nan")
        mean = self.s.sum() / n
        loo = (self.s.sum() - self.s) / (n - self.n)
        se = float(np.sqrt((NB - 1) / NB * ((loo - loo.mean()) ** 2).sum()))
        if abs(mean) < 1e-6 and se < 1e-6:                  # 四个座位合并时名次部分恒等于零（只剩舍入误差），z 没有意义，记 0
            return float(n), float(mean), se, 0.0
        return float(n), float(mean), se, float(mean / se) if se > 0 else float("nan")


class ZeroMean:
    """零均值检验的累计：键 = (计分, 来源, 范围, 量, 座位)；座位 = -1 为四个座位合并。
    seat_scopes 里的范围做全部量 × 分座位；skip 里的范围不做；其余范围（分年份的）只做 YEAR_STATS 里的量。"""

    def __init__(self, seat_scopes=SEAT_SCOPES, skip=("fit", "fit_f0", "fit_f1"), stats=None):
        self.acc: dict = {}
        self.seat_scopes = tuple(seat_scopes)
        self.skip = tuple(skip)
        self.stats = STATS if stats is None else stats

    def _get(self, key):
        a = self.acc.get(key)
        if a is None:
            a = self.acc[key] = BlockMean()
        return a

    def add(self, scoring: str, source: str, scope: str, Z: np.ndarray, blk: np.ndarray):
        """Z (m,4,D)，blk (m,)。"""
        if scope in self.skip:
            return
        want_seat = scope in self.seat_scopes
        want_year = not want_seat
        for key, _, coef, twin_ok in self.stats:
            if source == "twin" and not twin_ok:
                continue
            if want_year and key not in YEAR_STATS:
                continue
            x = np.zeros(Z.shape[:2])
            for c, b in coef.items():
                x += b * Z[..., S.CI[c]]
            self._get((scoring, source, scope, key, -1)).add(x, blk)
            for s in range(4):                                       # 分年份的范围也分座位（四个座位合并的行名次部分恒为零，检验不出东西）
                self._get((scoring, source, scope, key, s)).add(x[:, s], blk)

    def rows(self) -> list:
        out = []
        for (scoring, source, scope, key, seat), a in sorted(self.acc.items(), key=lambda kv: (kv[0][0], kv[0][2], list(STAT_ZH).index(kv[0][3]), kv[0][1], kv[0][4])):
            n, m, se, z = a.result()
            out.append([scope_zh(scope), C.SCORING_ZH[scoring], STAT_ZH[key], "全部座位" if seat < 0 else f"起家座位 {seat}",
                        "实际" if source == "actual" else "零假设孪生", int(n), m, se, z])
        return out


def zscope_summary(rows: list) -> list:
    """分座位的零均值检验行按（来源，范围）汇总：行数、最大 |z|、|z|>2 与 |z|>3 的比例、z 的标准差（只含配牌、指示牌、摸牌各类与各组合计，不含植入错误与全信息项）。"""
    out = []
    for src in ("实际", "零假设孪生"):
        scopes = []
        for r in rows:
            if r[0] not in scopes:
                scopes.append(r[0])
        for sc in scopes:
            z = np.array([r[8] for r in rows if r[0] == sc and r[4] == src and r[3] != "全部座位" and "植入" not in r[2] and "全信息" not in r[2] and "里宝" not in r[2] and np.isfinite(r[8])])
            if len(z):
                out.append([src, sc, len(z), float(np.abs(z).max()), float((np.abs(z) > 2).mean()), float((np.abs(z) > 3).mean()), float(z.std())])
    return out


def z_summary(rows: list) -> list:
    """零均值检验行的 z 的汇总：按（来源，量的类型）给出行数、|z|>3 的比例、最大 |z|、z 的标准差（独立样本下 ≈ 1）。"""
    out = []
    kinds = (("配牌、指示牌、摸牌各类与各组合计", lambda r: "植入" not in r[2] and "全信息" not in r[2] and "里宝" not in r[2]),
             ("开杠之后（全信息）与里宝（MS-4）", lambda r: "全信息" in r[2] or "里宝" in r[2]))
    for src in ("实际", "零假设孪生"):
        for tag, pred in (("分座位（起家座位 0..3）", lambda r: r[3] != "全部座位"), ("全部座位合并（名次部分恒等于零，只含素点部分）", lambda r: r[3] == "全部座位")):
            for pk, pz in kinds:
                z = np.array([r[8] for r in rows if r[4] == src and pred(r) and pz(r) and np.isfinite(r[8])])
                if len(z):
                    out.append([src, tag, pk, len(z), float((np.abs(z) > 3).mean()), float(np.abs(z).max()), float(z.std())])
    return out


# ---------------------------------------------------------------------------------------------------------------
# 格子检验（MS-4 的 C1 做法）与相邻摸牌乘积（C5）
# ---------------------------------------------------------------------------------------------------------------
def _sum_cells(parts: list, pick, prefix: str, g: int) -> dict | None:
    tot = None
    for p in parts:
        if not pick(p):
            continue
        d = {k: p["cells"].get(f"{prefix}{k}_g{g}") for k in ("cell_n", "cell_s1", "cell_s2")}
        if any(v is None for v in d.values()):
            return None
        if tot is None:
            tot = {k: v.astype(np.float64).copy() for k, v in d.items()}
        else:
            for k in tot:
                tot[k] += d[k]
    return tot


def cell_rows(parts: list) -> list:
    """格子 z 检验：范围 × 组 × 最小格子大小 × 来源。"""
    out = []
    ura0 = np.zeros((N_CELL, 4, 2, 3))
    scopes = (("王座之间 全部", lambda p: p["room"] == "throne"), ("玉之间 A", lambda p: p["room"] == "jade"), ("A 通道全部", lambda p: True))
    for zh, pick in scopes:
        for g in (0, 1, "合计"):
            if g == "合计":
                a0, a1 = _sum_cells(parts, pick, "", 0), _sum_cells(parts, pick, "", 1)
                s0, s1 = _sum_cells(parts, pick, "sim_", 0), _sum_cells(parts, pick, "sim_", 1)
                obs = {k: a0[k] + a1[k] for k in a0} if a0 and a1 else None
                sim = {k: s0[k] + s1[k] for k in s0} if s0 and s1 else None
            else:
                obs, sim = _sum_cells(parts, pick, "", g), _sum_cells(parts, pick, "sim_", g)
            if obs is None:
                continue
            for nmin in (200, 5000):
                for which, src in (("obs", "实际"), ("sim", "零假设孪生")):
                    cells = obs if which == "obs" else sim
                    if cells is None:
                        continue
                    res = dict(cells=cells, cells_sim=cells, ura_cell=ura0)
                    for r in cell_summary(res, nmin, which):
                        out.append([zh, "第 %s 组" % g if g != "合计" else "两组合计", nmin, src] + r)
    return out


def adj_rows(parts: list) -> list:
    out = []
    for zh, pick in (("王座之间 全部", lambda p: p["room"] == "throne"), ("玉之间 A", lambda p: p["room"] == "jade")):
        a = np.zeros(3)
        for p in parts:
            if pick(p):
                a += p["adj"]
        n, sp, sp2 = a
        out.append([zh, int(n), sp / max(n, 1), sp / np.sqrt(sp2) if sp2 > 0 else float("nan")])
    return out


def count_rows(parts: list) -> list:
    """每（范围，类别，组，开杠之前/之后）的节点个数：算进去的与略去的。"""
    out = []
    names = ["配牌", "开局宝牌指示牌 / 杠宝牌指示牌", "摸牌"]
    for zh, pick in (("王座之间 全部", lambda p: p["room"] == "throne"), ("玉之间 A", lambda p: p["room"] == "jade")):
        tot = np.zeros((3, 2, 2))
        ng = 0
        for p in parts:
            if pick(p):
                tot += p["cnt"].sum(0)
                ng += len(p["games"])
        for ci in range(3):
            for g in (0, 1):
                out.append([zh, ng, names[ci], f"第 {g} 组", int(tot[ci, g, 0]), int(tot[ci, g, 1])])
    return out
