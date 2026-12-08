"""IND-4 第一步（检验）：合成分 S、S₀ 的拆半检验与向前看检验的行、汇总与并排比较。

四种预测者在同一批行上并排：
  results = 只用成绩记录（正态–正态）；tech = 加技术分（IND-3 的二元正态）；S = 加合成分 S；S0 = 只用打法特征的合成分 S₀（技术分不用）。
一批检验行 = 一组 (账号, 各预测者的后验均值 m 与后验标准差 d, 结果 y, 结果的噪声方差)；预测标准差 = √(d² + 噪声)。
汇总（覆盖、斜率、两人比较的校准、账号泊松重抽样区间）沿用 IND-3 的 w_tests（Suff、passes、sample_pairs、calibration_table），通过线事先写定：
名义 80%、95% 覆盖与名义相差不超过 3 个百分点；斜率的 95% 区间含 1；两人比较的校准每档（预测 ≥ 0.7 合并档）与实际之差在 2 个标准误内。
全部是 numpy；个别账号的数只在内存里。
"""
from __future__ import annotations

import numpy as np

from . import p_pop as PS
from . import p_syn as SY
from . import w_pop as PP
from . import w_post as PO
from . import w_tests as TT

NAMES = ("results", "tech", "S", "S0")
CN = {"results": "只用成绩记录", "tech": "加技术分", "S": "加合成分 S", "S0": "只用打法（S₀）"}


def load_context(room: str) -> dict:
    """检验用到的全部东西：账号记录（含打法计数）、IND-3 人群表与技术分版、合成分的人群表与系数、技术分的组偏移、账号内方差。"""
    import json

    from . import p_paths as P4
    from . import w_paths as WP
    from . import w_tech as TE
    rec = SY.PRec(room, with_tech=True)
    key = "all" if room == "throne" else "main"
    pop_all = TT.load_pop(room, "" if room == "throne" else "main")
    sdir = P4.syn_dir(room)                                    # 扩展技术分就绪的房间：syn_ext（扩展覆盖的表）；否则 syn（原覆盖的表）
    ld = lambda f: json.loads((sdir / f).read_text(encoding="utf-8"))
    tpath = sdir / f"tech_{room}.json"                         # 技术分版的人群表：扩展覆盖的重估（v7_31b）；没有就用 IND-3 的
    tpath = tpath if tpath.exists() else WP.RUN / "pop" / f"tech_{room}.json"
    return dict(rec=rec, pop_all=pop_all, tp=TE.TechPop(json.loads(tpath.read_text(encoding="utf-8")), pop_all),
                spS=PS.SPop(ld(f"syn_{room}_{key}_S.json")), spS0=PS.SPop(ld(f"syn_{room}_{key}_S0.json")),
                coefS=SY.CoefSet(ld(f"coefs_{room}_S.json")), coefS0=SY.CoefSet(ld(f"coefs_{room}_S0.json")),
                gm=SY.group_offsets(rec), s2f=TT.s2_params(room))


def pick(pr: dict, key: str, fold: np.ndarray) -> np.ndarray:
    """pr = {0: 折 0 的账号用的先验, 1: 折 1 的账号用的先验}（各自是另一折估的数）→ 按账号取。"""
    return np.where(fold == 0, pr[0][key], pr[1][key])


def apply_by_fold(coefs: SY.CoefSet, F: np.ndarray, fold: np.ndarray, nw: float) -> np.ndarray:
    """折 f 的账号用折 1 − f 估的系数。"""
    out = np.zeros(len(F))
    for f in (0, 1):
        m = fold == f
        if m.any():
            out[m] = coefs.apply(F[m], str(1 - f), nw)
    return out


def syn_post(xg, ng, Sg, pr, fold, k, s2, split="day", n_s=None, n_cx=None):
    """合成分版的后验。xg、ng、Sg 为账号层数组，pr = 按折的先验，k = 行掩码。split = 'par' 用序号单双分半的噪声参数。
    n_s、n_cx：噪声方差、噪声协方差除以的“个数”（默认 = ng：半窗口用半窗口的个数）。"""
    sk, ck = ("sig2p", "cxSp") if split == "par" else ("sig2", "cxS")
    g = lambda key: pick(pr, key, fold)[k]
    n_s = ng if n_s is None else n_s
    n_cx = ng if n_cx is None else n_cx
    return PS.post_syn(xg[k], ng[k], Sg[k], g(sk) / n_s[k], g("mu"), g("V"), g("muS"), g("VS"), g("C"), s2[k], g(ck) / n_cx[k])


# ------------------------------------------------------------------------------------------------------
# 并排的汇总
# ------------------------------------------------------------------------------------------------------
def ci(a: np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(a, float)
    bt = a[1:][np.isfinite(a[1:])]
    if len(bt) < 10:
        return float(a[0]), float("nan"), float("nan")
    return float(a[0]), float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))


class PairSet:
    """各预测者的平方误差、后验标准差的加权和（点估计 + 账号重抽样）。"""

    def __init__(self, names, B: int):
        self.names = list(names)
        self.sw = np.zeros(B + 1)
        self.e = {n: np.zeros(B + 1) for n in names}
        self.d = {n: np.zeros(B + 1) for n in names}

    def add(self, y, m: dict, d: dict, Wc):
        self.sw += Wc.sum(0)
        for n in self.names:
            self.e[n] += ((y - m[n]) ** 2) @ Wc
            self.d[n] += d[n] @ Wc

    def mse(self, n):
        return ci(self.e[n] / self.sw)

    def sd(self, n):
        return ci(self.d[n] / self.sw)

    def diff(self, a, b):
        """均方误差差：MSE(a) − MSE(b)（正 = b 更准）。"""
        return ci((self.e[a] - self.e[b]) / self.sw)

    def ratio(self, b, a):
        """后验标准差之比：sd(b) ÷ sd(a)。"""
        return ci(self.d[b] / self.d[a])


class Collector:
    """一批格（同一窗口类型或同一记录长度类）上各预测者的覆盖、斜率与并排比较；逐格、合并、两人校准。"""

    def __init__(self, names, B: int, calib: bool = False):
        self.names = list(names)
        self.B = B
        self.suff = {n: TT.Suff(B) for n in names}
        self.pair = PairSet(names, B)
        self.cell_pair = None
        self.cells = []
        self.groups = {n: [] for n in names} if calib else None

    def start_cell(self):
        self.cell_pair = PairSet(self.names, self.B)

    def add(self, rows: dict, Wb: np.ndarray):
        Wc = np.column_stack([np.ones(len(rows["aidx"])), Wb[rows["aidx"]]])
        for n in self.names:
            nz = rows["noise"][n] if isinstance(rows["noise"], dict) else rows["noise"]          # 噪声方差可以每个预测者各一个（IND-1 做法的噪声项带结构因子）
            psd = np.sqrt(rows["d"][n] ** 2 + nz)
            self.suff[n].add(rows["m"][n], rows["y"], psd, Wc)
            if self.groups is not None:
                self.groups[n].append(dict(aidx=rows["aidx"], m=rows["m"][n], psd=psd, y=rows["y"]))
        self.pair.add(rows["y"], rows["m"], rows["d"], Wc)
        self.cell_pair.add(rows["y"], rows["m"], rows["d"], Wc)

    def end_cell(self, meta: dict):
        res = {n: self.suff[n].end_cell() for n in self.names}
        for n in self.names:
            res[n].update(TT.passes(res[n]))
        self.cells.append(dict(meta=meta, res=res, pair=self.cell_pair))
        self.cell_pair = None

    def pooled(self) -> dict:
        out = {}
        for n in self.names:
            p = self.suff[n].pooled()
            p.update(TT.passes(p))
            out[n] = p
        return out

    def calibration(self, Wb: np.ndarray, rng, n_pairs: int = 400000) -> dict:
        out = {}
        W32 = Wb.astype(np.float32)
        for n in self.names:
            g = self.groups[n]
            if not g:
                continue
            I, J, P, H = TT.sample_pairs(g, n_pairs, rng)
            out[n] = TT.calibration_table(I, J, P, H, W32)
        return out


# ------------------------------------------------------------------------------------------------------
# 拆半检验的行
# ------------------------------------------------------------------------------------------------------
def restricted_family(rec: SY.PRec, spS: PS.SPop, coefs0: SY.CoefSet, gm: dict, pop_all: PP.Pop, Wm3: np.ndarray, splits) -> PS.SPop:
    """S₀ 在“有技术分的账号”（与 S 同一批）里的逐格统计，供 S、S₀ 并排比较用（先验与被检验的账号同一批人）。只有逐格点估计（全部 / 折 0 / 折 1）。"""
    cells, series = [], {}
    for lab, lst in spS.series.items():
        for (N, w) in lst:
            st = PS.cell_stats_syn(rec, N, w, "S0", coefs0, Wm3, gm, pop_all, lab, splits, restrict_tech=True)
            if st is None:
                continue
            d = dict(window=lab, N=st["N"], w=st["w"], n_acc=st["n_acc"], n_ok=st["n_ok"])
            for k, v in st.items():
                if isinstance(v, np.ndarray):
                    d[k] = PP._stat_dict(v)
            cells.append(d)
            series.setdefault(lab, []).append([int(N), int(w)])
    return PS.SPop(dict(variant="S0", series=series, cells=cells, fits={}, splits=list(splits)))


def tech_group_offsets(wf_t: np.ndarray, fold: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """IND-3 的做法：每个账号的技术分偏移 = 另一折里同组账号的窗口技术分平均。"""
    off = np.zeros(len(fold))
    for f in (0, 1):
        for g in (0, 1):
            ref = (fold == 1 - f) & (grp == g)
            tgt = (fold == f) & (grp == g)
            if ref.any() and tgt.any():
                off[tgt] = wf_t[ref].mean()
    return off


def split_rows(rec: SY.PRec, room: str, lab: str, N: int, w: int, split: str, P: dict, mode: str = "cell", tech_eval: bool = True, vfun=None):
    """一格（lab, N, w）的拆半检验行：一半给后验（得分 + 该半的技术分 / 合成分），另一半的得分平均当结果，再对调。
    tech_eval = True：被检验的账号 = 打满 N 个半庄且前 N 个都有技术分；四个预测者（results、tech、S、S0）；先验 = 该格在这批账号里另一折的逐格值（cell）或平滑表（prod）。
    tech_eval = False：被检验的账号 = 打满 N 个半庄的全部账号；两个预测者（results、S0）；先验取 S₀ 在全部账号里的逐格值（cell）或平滑表（prod）。
    P = dict(tp, spS, spS0t, spS0, coefS, coefS0, gm, s2f, pop_all)。返回 (被检验账号序号, 行列表)。"""
    gm, s2f, pop_all = P["gm"], P["s2f"], P["pop_all"]
    ids = np.flatnonzero((rec.G >= N) & (rec.cnt_tech >= N)) if tech_eval else rec.ids_ge(N)
    b = N - w
    wf = SY.window_feats(rec, ids, b, N, split, tech=tech_eval)
    FS = SY.design_feats(wf, rec, "S", gm) if tech_eval else None
    F0 = SY.design_feats(wf, rec, "S0", gm)
    ok = FS[3] if tech_eval else F0[3]
    if not ok.any():
        return ids, []
    fold = rec.fold[ids]
    grp = rec.grp_acc[ids]
    s2 = np.where(fold == 0, s2f["1"], s2f["0"])
    pm = "cell" if mode == "cell" else "prod"                       # prod = 平滑表（S 的 V 乘 r_V）；prod0 = 平滑表（V 取全部账号，不乘 r_V）
    own = False if mode == "prod0" else None
    if tech_eval:
        prT = {f: P["tp"].prior(lab, N, 1 - f, pm) for f in (0, 1)}
        prS = {f: P["spS"].prior(lab, N, 1 - f, pop_all, pm, w=w, own_V=own, vfun=vfun) for f in (0, 1)}
        sp0 = P["spS0t"] if mode == "cell" else P["spS0"]        # cell：S₀ 在有技术分的账号里估的逐格值（与 S 同一批人）；prod：S₀ 的平滑表（全部账号）
        prS0 = {f: sp0.prior(lab, N, 1 - f, pop_all, pm, w=w, vfun=vfun) for f in (0, 1)}
        prL = prT
        off = tech_group_offsets(wf["t"], fold, grp)
    else:
        prS0 = {f: P["spS0"].prior(lab, N, 1 - f, pop_all, pm, w=w, vfun=vfun) for f in (0, 1)}
        prL = prS0
    out = []
    for gi in (0, 1):
        if gi == 0:
            ng, xg, no, yo, FSg, F0g = wf["nA"], wf["xA"], wf["nB"], wf["xB"], (FS[1] if tech_eval else None), F0[1]
            tg_, ntg_ = (wf["tA"], wf["ntA"]) if tech_eval else (None, None)
        else:
            ng, xg, no, yo, FSg, F0g = wf["nB"], wf["xB"], wf["nA"], wf["xA"], (FS[2] if tech_eval else None), F0[2]
            tg_, ntg_ = (wf["tB"], wf["ntB"]) if tech_eval else (None, None)
        k = ok
        m, d = {}, {}
        m["results"], d["results"], _ = PO.post_normal(xg[k], ng[k], pick(prL, "mu", fold)[k], pick(prL, "V", fold)[k], s2[k])
        if tech_eval:
            tuse = tg_ - off
            m["tech"], d["tech"] = PO.post_tech(xg[k], ng[k], tuse[k], ntg_[k], pick(prT, "mu", fold)[k], pick(prT, "V", fold)[k], pick(prT, "muT", fold)[k], pick(prT, "VT", fold)[k],
                                                pick(prT, "C", fold)[k], s2[k], pick(prT, "sigt2", fold)[k], 0.0)
            Sg = apply_by_fold(P["coefS"], FSg, fold, w)
            m["S"], d["S"] = syn_post(xg, ng, Sg, prS, fold, k, s2, split)
        S0g = apply_by_fold(P["coefS0"], F0g, fold, w)
        m["S0"], d["S0"] = syn_post(xg, ng, S0g, prS0, fold, k, s2, split)
        out.append(dict(aidx=ids[k], y=yo[k], noise=s2[k] / no[k], m=m, d=d, n_given=ng[k]))
    return ids, out

def pooled_summary(col: "Collector", names) -> dict:
    """一个合并行的汇总（存成 JSON，供总表用）：各预测者的覆盖、斜率、通过、平均后验标准差、均方误差；成对的均方误差差与标准差比值（含 95% 区间）。"""
    pooled = col.pooled()
    pr = col.pair
    out = dict(pred={}, pair={}, n_cells=len(col.cells), n_acc=[int(c["meta"]["n_acc"]) for c in col.cells], cells=[(int(c["meta"]["N"]), int(c["meta"]["w"])) for c in col.cells])
    for n in names:
        p = pooled[n]
        out["pred"][n] = dict(n=float(p["n"]), cov80=p["cov80"], cov95=p["cov95"], slope=[p["slope"], p["slope_lo"], p["slope_hi"]], ok=bool(p["ok"]), ok80=bool(p["ok80"]), ok95=bool(p["ok95"]),
                              ok_slope=bool(p["ok_slope"]), sd=pr.sd(n)[0], mse=list(pr.mse(n)))
    for a, b in (("results", "tech"), ("results", "S"), ("results", "S0"), ("tech", "S"), ("tech", "S0"), ("S0", "S")):
        if a in names and b in names:
            out["pair"][f"{a}-{b}"] = dict(mse_diff=list(pr.diff(a, b)), sd_ratio=list(pr.ratio(b, a)))
    return out


# ------------------------------------------------------------------------------------------------------
# 表的格式（拆半检验与向前看检验共用）
# ------------------------------------------------------------------------------------------------------
def f3(t, d=3):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def pooled_table(col: Collector, names, title_w: str, d_mse=2) -> list:
    """合并行：每个预测者一行；再给 S 对技术分的并排。"""
    pooled = col.pooled()
    pr = col.pair
    L = []
    ref = names[0]
    for n in names:
        p = pooled[n]
        sd = pr.sd(n)
        if n == ref:
            rat, dmse = "—", "—"
        else:
            rat, dmse = f3(pr.ratio(n, ref)), f3(pr.diff(ref, n), d_mse)
        L.append(f"| {title_w} | {CN[n]} | {p['n']:,.0f} | {p['cov80']:.1%} | {p['cov95']:.1%} | {f3((p['slope'], p['slope_lo'], p['slope_hi']))} | {'是' if p['ok'] else '否'} | {sd[0]:.3f} | {rat} | {dmse} |")
    if "S" in names and "tech" in names:
        L.append(f"| {title_w} | S 对 技术分 | | | | | | | {f3(pr.ratio('S', 'tech'))} | {f3(pr.diff('tech', 'S'), d_mse)} |")
    if "S0" in names and "tech" in names:
        L.append(f"| {title_w} | S₀ 对 技术分 | | | | | | | {f3(pr.ratio('S0', 'tech'))} | {f3(pr.diff('tech', 'S0'), d_mse)} |")
    if "S" in names and "S0" in names:
        L.append(f"| {title_w} | S 对 S₀ | | | | | | | {f3(pr.ratio('S', 'S0'))} | {f3(pr.diff('S0', 'S'), d_mse)} |")
    return L


HEAD = ["| 窗口 | 预测者 | 行数 | 80% 覆盖 | 95% 覆盖 | 斜率 [95%] | 通过 | 后验标准差（平均） | 标准差比值（对只用成绩记录）[95%] | 均方误差差（只用成绩记录 − 本行）[95%] |",
        "|---|---|---|---|---|---|---|---|---|---|"]


def cell_csv(rows: list, room, test, split, mode, lab, col: Collector, names):
    base, _, cov = lab.partition("+")
    for c in col.cells:
        mt = c["meta"]
        for n in names:
            r = c["res"][n]
            row = dict(room=room, test=test, split=split, mode=mode, window=base, cover=cov or ("orig" if "four" in test else ""), N=mt["N"], w=mt["w"], n_acc=mt["n_acc"], predictor=n, n_rows=r["n"], cov80=r["cov80"], cov95=r["cov95"],
                       slope=r["slope"], slope_lo=r["slope_lo"], slope_hi=r["slope_hi"], bias=r["bias"], psd=r["psd"], ok=int(r["ok"]))
            if n != names[0]:
                dd, rr = c["pair"].diff(names[0], n), c["pair"].ratio(n, names[0])
                row.update(mse_diff_vs_results=dd[0], mse_diff_lo=dd[1], mse_diff_hi=dd[2], sd_ratio_vs_results=rr[0], sd_ratio_lo=rr[1], sd_ratio_hi=rr[2])
            rows.append(row)


def cal_lines(cal: dict, names, wl: str) -> list:
    L = []
    for n in names:
        if n not in cal:
            continue
        reg = [c for c in cal[n] if not c["high_gap"]]
        hg = [c for c in cal[n] if c["high_gap"]][0]
        cells = " | ".join(f"{c['pred']:.3f}/{c['actual']:.3f}" if c["n_pairs"] > 300 else "—" for c in reg)
        ok = all(c["within2se"] for c in cal[n] if c["n_pairs"] > 300)
        hgs = (f"{hg['pred']:.3f} / {hg['actual']:.3f}（{hg['gap']:+.3f} ± {hg['gap_se']:.3f}；{hg['n_pairs']:,} 对）" if hg["n_pairs"] >= 300 else f"—（{hg['n_pairs']:,} 对，不足）")
        L.append(f"| {wl} | {CN[n]} | {sum(c['n_pairs'] for c in reg):,} | {cells} | {hgs} | {'是' if ok else '否'} |")
    return L


CAL_HEAD = ["| 窗口 | 预测者 | 配对数 | 0.50–0.55 | 0.55–0.60 | 0.60–0.70 | 0.70–0.80 | 0.80–1.00 | 预测 ≥ 0.7 合并：预测 / 实际（差 ± 标准误） | 差在 2 个标准误内 |",
            "|---|---|---|---|---|---|---|---|---|---|"]


WLAB = {"whole": "整段", "w1000": "最近1000", "w500": "最近500"}


def cover_key(room: str, lab: str, N) -> str:
    """合并行的键：原覆盖的记录长度档 = 窗口名；新档（扩展技术分才有的更长记录）= 窗口名 + '+ext'，两类分开合并。"""
    from . import p_paths as P4
    return lab if P4.cover_of(room, int(N)) == "orig" else lab + "+ext"


def wlab(key: str) -> str:
    """合并行键 → 表里的窗口名。"""
    base, _, cov = key.partition("+")
    return WLAB[base] + ("，新档" if cov == "ext" else "")


def per_cell_lines(cols: dict) -> list:
    """每格：S 与技术分并排（覆盖、斜率、标准差比值、均方误差差）。"""
    L = ["| 窗口 | N（w） | 账号 | 技术分：80/95 覆盖，斜率 | S：80/95 覆盖，斜率 | S₀：80/95 覆盖，斜率 | 标准差比值 S/技术分 | 均方误差差（技术分 − S）[95%] | 均方误差差（只用成绩记录 − S）[95%] |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, col in cols.items():
        for c in col.cells:
            mt = c["meta"]
            f = lambda n: f"{c['res'][n]['cov80']:.1%}/{c['res'][n]['cov95']:.1%}，{c['res'][n]['slope']:.2f} [{c['res'][n]['slope_lo']:.2f}, {c['res'][n]['slope_hi']:.2f}]"
            L.append(f"| {wlab(lab)} | {mt['N']}（{mt['w']}） | {mt['n_acc']:,} | {f('tech')} | {f('S')} | {f('S0')} | {f3(c['pair'].ratio('S', 'tech'))} | {f3(c['pair'].diff('tech', 'S'), 2)} | {f3(c['pair'].diff('results', 'S'), 2)} |")
    return L
