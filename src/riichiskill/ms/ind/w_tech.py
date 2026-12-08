"""IND-3 第二步（技术分版）：有技术分的账号的人群量。

技术分只有头一段记录里有：王座之间每个账号前 min(G, 1000) 个半庄（按 200 个一块），玉之间前约 200 个抽到的半庄。
窗口 = 前 N 个半庄里整段或最近 w 个；可评价的账号 = 打满 N 个半庄且前 N 个半庄都有技术分的账号。
每格（N, w）在这批账号里估（全部账号 / 折 0 / 折 1 / 账号重抽样）：
  μ、V（修正后得分的窗口平均的均值与按打牌日分半的协方差）、μ_T、V_T（技术分窗口平均的均值与按打牌日分半的协方差，去掉“评分网络组”的组均值）、
  C_LT = ½[Cov(x̄_A, τ̄_B) + Cov(x̄_B, τ̄_A)]（一半的得分与另一半的技术分之间的协方差，两部分的半庄不重叠，协方差里没有噪声；对调后取平均）、
  σ_t² = 窗口内技术分的账号内样本方差的人群均值、s² = 同上（修正后得分）。
评分网络组（grp 0 / 1）的技术分均值有固定差（王座之间 3.7 对 4.6，玉之间 0.4 对 0.0）：每个账号的技术分减去“另一折里同组账号的窗口技术分平均”。
记录长度方向：技术分版的格只有头几档（王座之间 N = 200、500、1000；玉之间 N = 26 … 195），沿 log N 拟合不稳，做法 = 与不带技术分的人群表同形：
  评价用（prod）：L 的先验直接取全部账号的平滑表（V = V_全体(N)，μ = μ_全体(N) + 可评价账号的偏好差）；V_T = r_T·V，C_LT = r_C·V，r_T = V_T ÷ V、r_C = C_LT ÷ V 在可评价账号里逐档估、各档按 1/标准误² 加权合并；
  检验用（cell）：全部取该档在可评价账号里另一折的逐格值（可评价账号只是全部账号的一部分，玉之间 N < 99 时 V 小两成，检验要和被检验的账号同一批人）。
"""
from __future__ import annotations

import numpy as np

from . import w_paths as WP
from . import w_pop as PP
from . import w_post as PO
from .w_rec import Rec

TECH_MAX = {"throne": 1000, "jade": 195}                  # 能评价的最长记录（王座之间 1,000；玉之间 195 个抽到的）


def tech_counts(rec: Rec) -> np.ndarray:
    """每个账号有技术分的半庄数（技术分从第 0 个半庄起连续）。"""
    return (rec.tn[rec.start + rec.G] - rec.tn[rec.start]).astype(np.int64)


def _offsets(tbar, grp, fold, col):
    """每个账号的组偏移：col = 'all'（全部账号估）或 0 / 1（用该折账号估）。返回长度 len(tbar) 的数组。"""
    off = np.zeros(len(tbar))
    for g in (0, 1):
        sel = (grp == g) if col == "all" else ((grp == g) & (fold == col))
        if sel.sum() > 0:
            off[grp == g] = tbar[sel].mean()
    return off


def cell_stats_tech(rec: Rec, N: int, w: int, Wm: np.ndarray, cnt: np.ndarray) -> dict | None:
    ids = np.flatnonzero((rec.G >= N) & (cnt >= N))
    if len(ids) < PP.MIN_ACC:
        return None
    n = rec.n_acc
    sg = rec.seg(ids, N - w, N)
    tg = rec.tseg(ids, N - w, N)
    grp = rec.grp_acc[ids]
    fold = rec.fold[ids]
    mk = (sg["nA"] >= 1) & (sg["nB"] >= 1) & (tg["ntA"] >= 1) & (tg["ntB"] >= 1)
    mkf = PP._full(n, ids, mk.astype(float))
    one = PP._full(n, ids, 1.0)
    K = Wm.shape[1]
    sets = {"all": np.r_[0, np.arange(3, K)], 0: np.array([1]), 1: np.array([2])}
    out = dict(N=int(N), w=int(w), n_acc=int(len(ids)), n_day=int(mk.sum()))
    names = ("mu", "V_day", "muT", "V_T", "C_LT", "ratio_t")
    for nm in names:
        out[nm] = np.empty(K)
    xA, xB = np.where(mk, sg["xA"], 0.0), np.where(mk, sg["xB"], 0.0)
    for col, ix in sets.items():
        W = Wm[:, ix]
        off = _offsets(tg["t"], grp, fold, col)
        tA = np.where(mk, tg["tA"] - off, 0.0)
        tB = np.where(mk, tg["tB"] - off, 0.0)
        out["mu"][ix] = PP.wmean(PP._full(n, ids, sg["x"]), one, W)
        out["V_day"][ix] = PP.wcov(PP._full(n, ids, xA), PP._full(n, ids, xB), mkf, W)
        out["muT"][ix] = PP.wmean(PP._full(n, ids, tg["t"] - off), one, W)
        out["V_T"][ix] = PP.wcov(PP._full(n, ids, tA), PP._full(n, ids, tB), mkf, W)
        c1 = PP.wcov(PP._full(n, ids, xA), PP._full(n, ids, tB), mkf, W)
        c2 = PP.wcov(PP._full(n, ids, xB), PP._full(n, ids, tA), mkf, W)
        out["C_LT"][ix] = 0.5 * (c1 + c2)
        if w >= 2:
            m2 = mk & (tg["ntA"] >= 2) & (tg["ntB"] >= 2) & np.isfinite(tg["t2"])
            m2f = PP._full(n, ids, m2.astype(float))
            D2 = np.where(m2, (tg["tA"] - tg["tB"]) ** 2, 0.0)
            pr = np.where(m2, np.nan_to_num(tg["t2"]) * (1.0 / np.maximum(tg["ntA"], 1) + 1.0 / np.maximum(tg["ntB"], 1)), 0.0)
            out["ratio_t"][ix] = PP.wmean(PP._full(n, ids, D2), m2f, W) / PP.wmean(PP._full(n, ids, pr), m2f, W)
    if w >= 2:
        out["s2"] = PP.wmean(PP._full(n, ids, np.nan_to_num(sg["s2"])), one, Wm)
        out["sigt2"] = PP.wmean(PP._full(n, ids, np.nan_to_num(tg["t2"])), one, Wm)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["rT"] = out["V_T"] / out["V_day"]                      # V_T ÷ V（同一批账号）
        out["rC"] = out["C_LT"] / out["V_day"]                     # C_LT ÷ V
        out["rho"] = out["C_LT"] / np.sqrt(out["V_day"] * out["V_T"])
    return out


def within_corr(rec: Rec) -> float:
    """账号内、半庄层面的技术分与修正后得分的相关（每个账号各自去掉自己的平均）：噪声之间的相关 ρ_w。"""
    ht = ~np.isnan(rec.tech_row)
    a = rec.aidx[ht]
    t, c = rec.tech_row[ht], rec.c[ht]
    n = np.bincount(a, minlength=rec.n_acc).astype(float)
    mt = np.bincount(a, weights=t, minlength=rec.n_acc) / np.maximum(n, 1)
    mc = np.bincount(a, weights=c, minlength=rec.n_acc) / np.maximum(n, 1)
    dt, dc = t - mt[a], c - mc[a]
    return float((dt * dc).sum() / np.sqrt((dt * dt).sum() * (dc * dc).sum()))


def tech_spec(room: str) -> dict:
    sp = PP.spec(room, "main")
    Tm = TECH_MAX[room]
    sp = dict(sp)
    keep = [i for i, b in enumerate(sp["bins"]) if b <= Tm]
    sp["bins"] = [sp["bins"][i] for i in keep]
    sp["nominal_N"] = [sp["nominal_N"][i] for i in keep]
    return sp


def build_tech(rec: Rec, pop_all: PP.Pop, Wm: np.ndarray) -> dict:
    """技术分版的家族 dict：逐格统计 + 各窗口类型的合并因子（κ 等）及其重抽样区间。"""
    room = pop_all.d["spec"]["room"]
    sp = tech_spec(room)
    cnt = tech_counts(rec)
    cell_keys, series = PP.cells_of(sp)
    cs = {}
    for key in cell_keys:
        st = cell_stats_tech(rec, key[0], key[1], Wm, cnt)
        if st is not None:
            cs[key] = st
    ser = {lab: [k for k in lst if k in cs] for lab, lst in series.items()}
    ser = {lab: lst for lab, lst in ser.items() if lst and lab in pop_all.series}
    B = Wm.shape[1] - 3
    cells = []
    for key in sorted(cs):
        st = cs[key]
        d = dict(N=st["N"], w=st["w"], n_acc=st["n_acc"], n_day=st["n_day"])
        for k, v in st.items():
            if isinstance(v, np.ndarray):
                d[k] = PP._stat_dict(v)
        cells.append(d)
    pooled = {}
    K = Wm.shape[1]
    for lab, lst in ser.items():
        pooled[lab] = {}
        # 比值 r_T = V_T ÷ V、r_C = C_LT ÷ V（同一批账号），各档按 1/重抽样标准误² 加权合并；逐档值并排
        for nm, key in (("rT", "rT"), ("rC", "rC")):
            vals = np.array([cs[k][nm] for k in lst])                                   # (J, K)
            se = np.maximum(np.nanstd(vals[:, 3:], axis=1, ddof=1), 1e-6)
            wt = 1.0 / se ** 2
            v0 = np.nan_to_num(vals)
            c = (wt[:, None] * v0).sum(0) / wt.sum()
            pooled[lab][key] = dict(all=float(c[0]), f0=float(c[1]), f1=float(c[2]), lo=float(np.quantile(c[3:], 0.025)), hi=float(np.quantile(c[3:], 0.975)),
                                    per_cell=[float(z) for z in vals[:, 0]], bins=[int(k[0]) for k in lst])
        for nm in ("muT", "sigt2"):
            if nm not in cs[lst[0]]:
                continue
            vals = np.array([cs[k][nm] for k in lst])
            se = np.maximum(vals[:, 3:].std(1, ddof=1), 1e-6)
            wt = 1.0 / se ** 2
            c = (wt[:, None] * vals).sum(0) / wt.sum()
            pooled[lab][nm] = dict(all=float(c[0]), f0=float(c[1]), f1=float(c[2]), lo=float(np.quantile(c[3:], 0.025)), hi=float(np.quantile(c[3:], 0.975)))
        # μ：与全部账号的平滑 μ 之差（逐档；可评价账号比全部账号偏好一点）
        dm = {"all": [], "f0": [], "f1": []}
        for (N, w) in lst:
            c0 = cs[(N, w)]["mu"]
            for fk, col, fo in (("all", 0, "all"), ("f0", 1, 0), ("f1", 2, 1)):
                dm[fk].append(float(c0[col] - pop_all.lookup(lab, N, "mu", fo)))
        pooled[lab]["dmu"] = dict(bins=[int(k[0]) for k in lst], **dm)
    return dict(spec=sp, B=int(B), rho_w=within_corr(rec), cells=cells, series={lab: [[int(a), int(b)] for a, b in lst] for lab, lst in ser.items()}, pooled=pooled)


class TechPop:
    """读技术分版家族 dict + 全部账号的 Pop，按 (窗口类型, 记录长度, 折) 给出二元先验的各个量。"""

    def __init__(self, d: dict, pop_all: PP.Pop):
        self.d = d
        self.pop = pop_all
        self.series = {lab: [tuple(k) for k in lst] for lab, lst in d["series"].items()}
        self.cells = {(c["N"], c["w"]): c for c in d["cells"]}
        self.rho_w = d.get("rho_w", 0.0)

    def has(self, lab: str, N: int) -> bool:
        return lab in self.series and N <= max(k[0] for k in self.series[lab])

    def prior(self, lab: str, N, fold, mode: str = "prod"):
        """返回 dict(mu, V, muT, VT, C, sigt2)：fold = 'all'、0、1（用哪一折估的数）。
        mode = 'prod'（评价用）：L 的先验取全部账号的平滑表（V = V_全体(N)，μ = μ_全体(N) + 该档可评价账号的偏好差，沿 log N 插值），V_T = r_T·V、C = r_C·V（r 为各档合并值）；
        mode = 'cell'（检验用）：N 必须是档，全部取该档在可评价账号里另一折的逐格值（与检验的账号同一批人）。"""
        fk = {"all": "all", 0: "f0", 1: "f1", "0": "f0", "1": "f1"}[fold]
        pl = self.d["pooled"][lab]
        if mode == "cell":
            c = self.cells[[k for k in self.series[lab] if k[0] == N][0]]
            col = {"all": "all", "f0": "f0", "f1": "f1"}[fk]
            V, VT, C = max(c["V_day"][col], 0.1), c["V_T"][col], c["C_LT"][col]
            mu, sigt2, muT = c["mu"][col], c["sigt2"][col] if "sigt2" in c else pl["sigt2"][fk], c["muT"][col]
        else:
            V = self.pop.lookup(lab, N, "V_day", fold)
            VT, C = pl["rT"][fk] * V, pl["rC"][fk] * V
            bins, dv = np.log(pl["dmu"]["bins"]), pl["dmu"][fk]
            mu = self.pop.lookup(lab, N, "mu", fold) + float(np.interp(np.log(N), bins, dv))
            sigt2, muT = pl["sigt2"][fk], pl["muT"][fk]
        C = float(PO.clip_corr(C, V, VT))
        return dict(mu=float(mu), V=float(V), muT=float(muT), VT=float(VT), C=C, sigt2=float(sigt2))
