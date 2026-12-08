"""IND-4 第一步（人群表）：合成分 S / S₀ 的人群量，沿记录长度平滑，同 IND-3 的 w_tech 路子。

每格（N, w）= 打满 N 个半庄的账号（S 另要前 N 个半庄都有技术分），取前 N 个里最后 w 个半庄的窗口，按打牌日单双分两半 A、B。每个账号的两半各算一个合成分 S̄_A、S̄_B（每半的 z 用 k/2），
窗口的合成分 S̄ = (S̄_A + S̄_B)/2。在这批账号里（全部账号 / 折 0 / 折 1 / 账号重抽样各一列权重）估：
  μ、V     ：x̄ 的均值与两半协方差 Cov(x̄_A, x̄_B)（与 IND-3 相同，在这批账号里重估，好让比值同一批人）；
  μ_S      ：S̄ 的均值；
  V_S      ：Cov(S̄_A, S̄_B)（真实合成分的方差，两半的噪声互相独立）；
  C_LS     ：½[Cov(x̄_A, S̄_B) + Cov(x̄_B, S̄_A)]（真实水平与合成分真值的协方差；两部分的半庄不重叠，没有噪声）；
  σ_S²     ：E[(S̄_A − S̄_B)²] = σ_S² (1/n_A + 1/n_B)（每半的噪声方差 = σ_S²/n_半；整窗口的噪声方差 = σ_S²(1/n_A + 1/n_B)/4，两半相等时 = σ_S²/n）；
  c_xS     ：同一半里得分与合成分的噪声协方差 = c_xS/n_半（扣掉 C_LS 后的半内协方差 ÷ (1/n_A + 1/n_B) 的平均）；整窗口的噪声协方差 = c_xS/n。
  序号单双分半的 σ_S²、c_xS（只有王座之间的检验用）。
比值 r_S = V_S/V、r_C = C_LS/V、以及 μ_S、σ_S²、c_xS、可评价账号相对全体的 μ 偏移 dmu 沿 log N 平滑（线性连接；次数由留一档交叉验证定，最多 2 次）。
评价用（prod）：L 的先验取 IND-3 全部账号的平滑表（V = V_全体(N)，μ = μ_全体(N) + dmu(N)）；V_S = r_S(N)·V，C_LS = r_C(N)·V。检验用（cell）：全部取该格在这批账号里另一折的逐格值。
全部是 numpy；个别账号的数只在内存里；每格不少于 20 个账号。
"""
from __future__ import annotations

import numpy as np

from . import p_syn as SY
from . import w_paths as WP
from . import w_pop as PP
from . import w_post as PO
from . import w_smooth as SM

LABELS = ("whole", "w1000", "w500")
KIND = dict(muS="lin", rS="lin", rC="lin", sig2="lin", cxS="lin", dmu="lin", rV="lin", sig2p="lin", cxSp="lin")
STATS = tuple(KIND)


def _half_stats(rec: SY.PRec, ids, b, e, variant, coefs, gm, split, restrict_tech=False):
    """某种分半下每个账号的窗口输入 wf、两半的特征矩阵 FA、FB、可用标记 ok。restrict_tech：S₀ 只在“窗口内有技术分”的账号里算（与 S 同一批账号，检验里的并排比较用）。"""
    wf = SY.window_feats(rec, ids, b, e, split, tech=(variant == "S" or restrict_tech))
    F, FA, FB, ok = SY.design_feats(wf, rec, variant, gm)
    if restrict_tech and variant != "S":
        off = SY.tech_offset(rec, ids, gm)
        ok = ok & (wf["ntA"] >= 1) & (wf["ntB"] >= 1) & np.isfinite(off)
    return wf, FA, FB, ok


def cell_stats_syn(rec: SY.PRec, N: int, w: int, variant: str, coefs: SY.CoefSet, Wm: np.ndarray, gm: dict, pop_all: PP.Pop | None, lab: str, splits=("day",), restrict_tech: bool = False) -> dict | None:
    ids = rec.ids_ge(N)
    if variant == "S" or restrict_tech:
        ids = ids[rec.cnt_tech[ids] >= N]
    if len(ids) < PP.MIN_ACC:
        return None
    n = rec.n_acc
    K = Wm.shape[1]
    b = N - w
    sets = {"all": np.r_[0, np.arange(3, K)], 0: np.array([1]), 1: np.array([2])}
    fkeys = {"all": "all", 0: "0", 1: "1"}
    wf, FA, FB, ok = _half_stats(rec, ids, b, N, variant, coefs, gm, "day", restrict_tech)
    nA, nB = wf["nA"].astype(float), wf["nB"].astype(float)
    mk = ok
    mkf = PP._full(n, ids, mk.astype(float))
    if mk.sum() < PP.MIN_ACC:
        return None
    out = dict(N=int(N), w=int(w), n_acc=int(len(ids)), n_ok=int(mk.sum()))
    names = ("mu", "V_day", "muS", "V_S", "C_LS", "sig2", "cxS", "rS", "rC", "rho")
    for nm in names:
        out[nm] = np.full(K, np.nan)
    xA, xB = np.where(mk, wf["xA"], 0.0), np.where(mk, wf["xB"], 0.0)
    xall = np.where(mk, wf["x"], 0.0)
    inv = np.where(mk, 1.0 / np.maximum(nA, 1) + 1.0 / np.maximum(nB, 1), 0.0)
    par = None
    if "par" in splits:
        wfp, FAp, FBp, okp = _half_stats(rec, ids, b, N, variant, coefs, gm, "par", restrict_tech)
        nEp, nOp = wfp["nA"].astype(float), wfp["nB"].astype(float)
        mkp = okp
        mkpf = PP._full(n, ids, mkp.astype(float))
        xAp, xBp = np.where(mkp, wfp["xA"], 0.0), np.where(mkp, wfp["xB"], 0.0)
        invp = np.where(mkp, 1.0 / np.maximum(nEp, 1) + 1.0 / np.maximum(nOp, 1), 0.0)
        par = (FAp, FBp, mkp, mkpf, xAp, xBp, invp)
        out["sig2p"] = np.full(K, np.nan)
        out["cxSp"] = np.full(K, np.nan)
    ff = PP._full
    for col, ix in sets.items():
        W = Wm[:, ix]
        fk = fkeys[col]
        SA = coefs.apply(FA, fk, w)
        SB = coefs.apply(FB, fk, w)
        SAm, SBm = np.where(mk, SA, 0.0), np.where(mk, SB, 0.0)
        out["mu"][ix] = PP.wmean(ff(n, ids, xall), mkf, W)
        out["V_day"][ix] = PP.wcov(ff(n, ids, xA), ff(n, ids, xB), mkf, W)
        out["muS"][ix] = PP.wmean(ff(n, ids, 0.5 * (SAm + SBm)), mkf, W)
        VS = PP.wcov(ff(n, ids, SAm), ff(n, ids, SBm), mkf, W)
        c1 = PP.wcov(ff(n, ids, xA), ff(n, ids, SBm), mkf, W)
        c2 = PP.wcov(ff(n, ids, xB), ff(n, ids, SAm), mkf, W)
        CLS = 0.5 * (c1 + c2)
        den_inv = PP.wmean(ff(n, ids, inv), mkf, W)
        D2 = (SAm - SBm) ** 2
        sig2 = PP.wmean(ff(n, ids, D2), mkf, W) / den_inv
        exc = PP.wcov(ff(n, ids, xA), ff(n, ids, SAm), mkf, W) + PP.wcov(ff(n, ids, xB), ff(n, ids, SBm), mkf, W) - 2.0 * CLS
        out["V_S"][ix], out["C_LS"][ix], out["sig2"][ix], out["cxS"][ix] = VS, CLS, sig2, exc / den_inv
        with np.errstate(invalid="ignore", divide="ignore"):
            out["rS"][ix] = VS / out["V_day"][ix]
            out["rC"][ix] = CLS / out["V_day"][ix]
            out["rho"][ix] = CLS / np.sqrt(out["V_day"][ix] * VS)
        if par is not None:
            FAp, FBp, mkp, mkpf, xAp, xBp, invp = par
            SAp = np.where(mkp, coefs.apply(FAp, fk, w), 0.0)
            SBp = np.where(mkp, coefs.apply(FBp, fk, w), 0.0)
            dinv = PP.wmean(ff(n, ids, invp), mkpf, W)
            out["sig2p"][ix] = PP.wmean(ff(n, ids, (SAp - SBp) ** 2), mkpf, W) / dinv
            cl = 0.5 * (PP.wcov(ff(n, ids, xAp), ff(n, ids, SBp), mkpf, W) + PP.wcov(ff(n, ids, xBp), ff(n, ids, SAp), mkpf, W))
            exc_p = PP.wcov(ff(n, ids, xAp), ff(n, ids, SAp), mkpf, W) + PP.wcov(ff(n, ids, xBp), ff(n, ids, SBp), mkpf, W) - 2.0 * cl
            out["cxSp"][ix] = exc_p / dinv
    # 可评价账号的 μ 相对 IND-3 全部账号平滑 μ 的偏移；V 相对 IND-3 全部账号平滑 V 的比值（玉之间 N < 99 时有技术分的账号 V 小两成；评价用的先验里 S 版本乘上它）
    out["dmu"] = np.full(K, np.nan)
    out["rV"] = np.full(K, np.nan)
    if pop_all is not None and pop_all.has(lab, "mu"):
        for col, ix in sets.items():
            fo = "all" if col == "all" else col
            out["dmu"][ix] = out["mu"][ix] - pop_all.lookup(lab, N, "mu", fo)
            out["rV"][ix] = out["V_day"][ix] / pop_all.lookup(lab, N, "V_day", fo)
    return out


def build_syn_family(rec: SY.PRec, sp: dict, variant: str, coefs: SY.CoefSet, Wm: np.ndarray, gm: dict, pop_all: PP.Pop, splits=("day",), log=print) -> dict:
    """一个家族（房间 + p 的取值）的合成分人群表：逐格统计 + 各窗口类型、各统计量的平滑拟合（全部 / 折 0 / 折 1）。返回可存成 JSON 的 dict。"""
    cell_keys, series = PP.cells_of(sp)
    cs = {}
    for lab in LABELS:
        for (N, w) in series.get(lab, []):
            if (lab, N, w) in cs:
                continue
            if variant == "S" and N > _tech_max(sp["room"]):
                continue
            st = cell_stats_syn(rec, N, w, variant, coefs, Wm, gm, pop_all, lab, splits)
            if st is not None:
                cs[(lab, N, w)] = st
                log(f"      {variant} {lab} N={N} w={w}：账号 {st['n_acc']:,}（有效 {st['n_ok']:,}）")
    cells = []
    for key in sorted(cs, key=lambda k: (LABELS.index(k[0]), k[1], k[2])):
        st = cs[key]
        d = dict(window=key[0], N=st["N"], w=st["w"], n_acc=st["n_acc"], n_ok=st["n_ok"])
        for k, v in st.items():
            if isinstance(v, np.ndarray):
                d[k] = PP._stat_dict(v)
        cells.append(d)
    fits = {}
    series_out = {}
    for lab in LABELS:
        lst = [(k[1], k[2]) for k in cs if k[0] == lab]
        if not lst:
            continue
        lst.sort()
        series_out[lab] = [[int(a), int(b)] for a, b in lst]
        fits[lab] = {}
        for stat in STATS:
            if not all(stat in cs[(lab, k[0], k[1])] for k in lst):
                continue
            ks = [k for k in lst if np.isfinite(cs[(lab, k[0], k[1])][stat][0])]
            if len(ks) < 2:
                continue
            x = np.log([k[0] for k in ks])
            M = np.array([cs[(lab, k[0], k[1])][stat] for k in ks])
            se = np.maximum(np.nanstd(M[:, 3:], axis=1, ddof=1), 1e-6)
            md = 2 if len(ks) >= 5 else 1
            sm_all = SM.smooth_series(x, M[:, 0], se, KIND[stat], max_deg=md)
            f = {"all": sm_all}
            for fo in (0, 1):
                f[str(fo)] = SM.smooth_series(x, M[:, 1 + fo], se * np.sqrt(2.0), KIND[stat], deg=sm_all["deg"])
            fits[lab][stat] = {fk: dict(deg=s["deg"], coef=s["coef"], x0=s["x0"], fitted=[float(z) for z in s["fitted"]]) for fk, s in f.items()}
            fits[lab][stat]["bins"] = [int(k[0]) for k in ks]
    return dict(spec=sp, variant=variant, B=int(Wm.shape[1] - 3), cells=cells, series=series_out, fits=fits, splits=list(splits))


def _tech_max(room: str) -> int:
    from . import p_paths as P4
    return P4.TECH_MAX[room]


class SPop:
    """读一个合成分家族 dict：按（窗口类型, 记录长度）取平滑后的统计量；或取某格的逐格值。"""

    def __init__(self, d: dict):
        self.d = d
        self.variant = d["variant"]
        self.series = {lab: [tuple(k) for k in lst] for lab, lst in d["series"].items()}
        self.cells = {(c["window"], c["N"], c["w"]): c for c in d["cells"]}

    def has(self, lab: str, N: float | None = None) -> bool:
        if lab not in self.series:
            return False
        if N is None:
            return True
        lo, hi = self.range(lab)
        return N >= lo - 1e-6

    def range(self, lab: str) -> tuple[int, int]:
        xs = [k[0] for k in self.series[lab]]
        return min(xs), max(xs)

    def lookup(self, lab: str, N, stat: str, fold="all"):
        """平滑值（N 在档的范围之外取端点的值，不外推）。fold = 'all'、0、1（用哪一折估的数）。"""
        if stat not in self.d["fits"].get(lab, {}):
            # 拟合至少要两格；只有一格有这个统计量时（例如王座之间 S 的“最近 1000”只有 N = 1000 一格）直接取该格的逐格值
            key = {"all": "all", "0": "f0", "1": "f1"}[str(fold)]
            cl = [self.cells[(lab, k[0], k[1])] for k in self.series[lab]]
            vals = [c[stat][key] for c in cl if stat in c and np.isfinite(c[stat]["all"])]
            if len(vals) != 1:
                raise KeyError(f"{lab}/{stat}：没有拟合（有限的逐格值 {len(vals)} 个）")
            return float(vals[0])
        f = self.d["fits"][lab][stat][str(fold)]
        lo, hi = self.range(lab)
        lx = np.clip(np.log(np.asarray(N, float)), np.log(lo), np.log(hi))
        z = SM.predict(f["coef"], np.atleast_1d(lx) - f["x0"], KIND[stat])
        return float(z[0]) if np.ndim(N) == 0 else z

    def raw(self, lab: str, N: int, stat: str, key: str = "all") -> float:
        w = [k for k in self.series[lab] if k[0] == N]
        c = self.cells[(lab, w[0][0], w[0][1])]
        return c[stat][key] if stat in c else float("nan")

    def cell(self, lab: str, N: int, w: int) -> dict:
        return self.cells[(lab, N, w)]

    def prior(self, lab: str, N, fold, pop_all: PP.Pop, mode: str = "prod", w: int | None = None, own_V: bool | None = None, vfun=None) -> dict:
        """返回 dict(mu, V, muS, VS, C, sig2, cxS)：fold = 'all'、0、1（用哪一折估的数）。
        prod：μ、V 取全部账号的平滑表（μ 加 dmu；S 版本的 V 再乘 r_V = 有技术分的账号的 V ÷ 全部账号的 V，own_V = False 时不乘），V_S = r_S·V，C_LS = r_C·V，其余取平滑值；
        vfun（第三步）：给了就用 vfun(lab, N, fold, w) 代替全部账号的平滑 V（算法 a：整段的 V + 两段之差的方差的一半）；
        cell：N 必须是档，全部取该格这批账号里的逐格值。"""
        fk = {"all": "all", 0: "f0", 1: "f1", "0": "f0", "1": "f1"}[fold]
        if mode == "cell":
            ww = w if w is not None else [k for k in self.series[lab] if k[0] == N][0][1]
            c = self.cells[(lab, N, ww)]
            V = max(c["V_day"][fk], 0.1)
            VS, C = max(c["V_S"][fk], 1e-6), c["C_LS"][fk]
            return dict(mu=float(c["mu"][fk]), V=float(V), muS=float(c["muS"][fk]), VS=float(VS), C=float(PO.clip_corr(C, V, VS)), sig2=float(max(c["sig2"][fk], 1e-6)), cxS=float(c["cxS"][fk]),
                        sig2p=float(max(c["sig2p"][fk], 1e-6)) if "sig2p" in c else float("nan"), cxSp=float(c["cxSp"][fk]) if "cxSp" in c else float("nan"))
        V = pop_all.lookup(lab, N, "V_day", fold) if vfun is None else vfun(lab, N, fold, w)
        if (self.variant == "S") if own_V is None else own_V:
            V = V * max(self.lookup(lab, N, "rV", fold), 0.3)
        mu = pop_all.lookup(lab, N, "mu", fold) + self.lookup(lab, N, "dmu", fold)
        VS, C = self.lookup(lab, N, "rS", fold) * V, self.lookup(lab, N, "rC", fold) * V
        VS = max(VS, 1e-6)
        out = dict(mu=float(mu), V=float(V), muS=float(self.lookup(lab, N, "muS", fold)), VS=float(VS), C=float(PO.clip_corr(C, V, VS)),
                   sig2=float(max(self.lookup(lab, N, "sig2", fold), 1e-6)), cxS=float(self.lookup(lab, N, "cxS", fold)))
        if any("sig2p" in self.cells[(lab, k[0], k[1])] for k in self.series[lab]):
            out["sig2p"] = float(max(self.lookup(lab, N, "sig2p", fold), 1e-6))
            out["cxSp"] = float(self.lookup(lab, N, "cxSp", fold))
        return out


def post_syn(xbar, n, sbar, nu_s, mu, V, muS, VS, C, s2, cn):
    """合成分版的后验（二元正态）：x̄ = L + e₁（方差 s²/n），S̄ = S_真 + e₂（方差 ν_S），噪声协方差 cn。返回 (后验均值, 后验标准差)。"""
    xbar, n, sbar, nu_s, mu, V, muS, VS, C, s2, cn = (np.asarray(a, float) for a in (xbar, n, sbar, nu_s, mu, V, muS, VS, C, s2, cn))
    a = V + s2 / n
    c = VS + nu_s
    b = C + cn
    det = a * c - b * b
    k1 = (V * c - C * b) / det
    k2 = (a * C - V * b) / det
    m = mu + k1 * (xbar - mu) + k2 * (sbar - muS)
    var = V - (k1 * V + k2 * C)
    return m, np.sqrt(np.maximum(var, 1e-12))
