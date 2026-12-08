"""IND-4 向前看检验的行：账号在截断点 N（只用前 N 个半庄）的窗口后验，对其后紧接着 K 个半庄的修正后平均（IND-1 的 o25、o100）。

截断点格子、结果、账号折沿用 IND-1 / IND-3 检验 5 的做法（IND-1 做法 2 的行；玉之间去掉有没修正项的半庄的账号；玉之间 200、250、300 的重复行只算一次；人群表的最长档以内）。
窗口 = 前 N 个半庄的整段，或其中最近 w 个（王座之间 500 / 1000；玉之间抽样 65 / 130，相当于完整记录的 500 / 1000 个）；窗口后验没有漂移项，预测标准差 = √(后验方差 + s²/K)。
预测者：results（只用成绩记录）、tech（IND-3 的技术分二元正态，窗口整段的技术分，噪声协方差按 IND-3 评价函数里的取法）、S（合成分）、S0（只用打法的合成分）。
全部是 numpy；个别账号的数只在内存里。
"""
from __future__ import annotations

import numpy as np

from . import p_paths as P4
from . import p_syn as SY
from . import p_tests as PT
from . import w_post as PO

NMAX = {"throne": 3000, "jade": 650}                       # 人群表平滑的最长记录档（再长不外推）
BAND_EDGES = {"throne": [(200, 800), (1000, 1800), (2000, 2600), (2800, 3000)], "jade": [(100, 200), (225, 400), (450, 650)]}
WDATA = {"throne": {"w1000": 1000, "w500": 500}, "jade": {"w1000": 130, "w500": 65}}
NEED_E = 20                                                  # 窗口短于记录时，窗口之前至少这么多个半庄（与 IND-3 检验 5 相同）
LONG_N = {"throne": 1500, "jade": 260}


def load_co(room: str) -> dict:
    if room == "jade":
        return dict(np.load(P4.RUN1 / "v3" / "co_e4_jade.npz"))
    return dict(np.load(P4.RUN3 / "co_throne_v4_notech.npz"))


def clean_co(room: str, co: dict, bad: np.ndarray) -> dict:
    key = co["a"].astype(np.int64) * 100000 + co["N"]
    _, first = np.unique(key, return_index=True)               # 玉之间 200、250、300 在相邻两档里各出现一次（行完全相同），只留一行
    first.sort()
    keep = np.zeros(len(key), bool)
    keep[first] = True
    keep &= co["N"] <= NMAX[room]
    keep &= ~bad[co["a"]]
    out = {k: v[keep] for k, v in co.items()}
    band = np.full(len(out["N"]), -1)
    for j, (lo, hi) in enumerate(BAND_EDGES[room]):
        band[(out["N"] >= lo) & (out["N"] <= hi)] = j
    out["band"] = band
    return out


def window_len(room: str, lab: str, N: int) -> int:
    return int(N) if lab == "whole" else WDATA[room][lab]


def fwd_group(rec: SY.PRec, room: str, lab: str, N: int, a: np.ndarray, P: dict, K: int, tech_eval: bool) -> dict | None:
    """同一截断点 N、同一窗口类型的行 a（账号序号）：各预测者对窗口水平的后验（prod 先验）。
    tech_eval = True：只留前 N 个半庄都有技术分的账号，预测者 results、tech、S、S0（results 与 S 用同一个 L 先验，即 S 的先验里的 μ、V）；
    tech_eval = False：全部账号，预测者 results、S0（L 先验取 S₀ 的先验里的 μ、V）。返回 dict(aidx, m, d, noise, w) 或 None。"""
    pop_all, s2f, gm = P["pop_all"], P["s2f"], P["gm"]
    w = window_len(room, lab, N)
    b = N - w
    if tech_eval:
        a = a[rec.cnt_tech[a] >= N]
    if len(a) < 20:
        return None
    fold = rec.fold[a]
    grp = rec.grp_acc[a]
    s2 = np.where(fold == 0, s2f["1"], s2f["0"])
    wf = SY.window_feats(rec, a, b, N, "day", tech=tech_eval)
    x = wf["x"]
    n = np.full(len(a), float(w))
    ok = (wf["nA"] >= 1) & (wf["nB"] >= 1)
    F0, _, _, ok0 = SY.design_feats(wf, rec, "S0", gm)
    ok = ok & ok0
    pr0 = {f: P["spS0"].prior(lab, N, 1 - f, pop_all, "prod") for f in (0, 1)}
    m, d = {}, {}
    nu_n = 4.0 / (1.0 / np.maximum(wf["nA"], 1) + 1.0 / np.maximum(wf["nB"], 1))          # 整窗口 S̄ 的噪声方差 = σ_S² (1/nA + 1/nB)/4 = σ_S²/nu_n
    if tech_eval:
        FS, _, _, okS = SY.design_feats(wf, rec, "S", gm)
        ok = ok & okS
        prS = {f: P["spS"].prior(lab, N, 1 - f, pop_all, "prod") for f in (0, 1)}
        prL = prS
        prT = {f: P["tp"].prior(lab, N, 1 - f, "prod") for f in (0, 1)}
    else:
        prL = pr0
    k = ok
    if k.sum() < 20:
        return None
    m["results"], d["results"], _ = PO.post_normal(x[k], n[k], PT.pick(prL, "mu", fold)[k], PT.pick(prL, "V", fold)[k], s2[k])
    if tech_eval:
        tbar = wf["t"] - SY.tech_offset(rec, a, gm)
        sigt2 = PT.pick(prT, "sigt2", fold)[k]
        cn = P["tp"].rho_w * np.sqrt(s2[k] * sigt2) / n[k]
        m["tech"], d["tech"] = PO.post_tech(x[k], n[k], tbar[k], wf["nt"][k], PT.pick(prT, "mu", fold)[k], PT.pick(prT, "V", fold)[k], PT.pick(prT, "muT", fold)[k], PT.pick(prT, "VT", fold)[k],
                                            PT.pick(prT, "C", fold)[k], s2[k], sigt2, cn)
        Sb = PT.apply_by_fold(P["coefS"], FS, fold, w)
        m["S"], d["S"] = PT.syn_post(x, n, Sb, prS, fold, k, s2, "day", n_s=nu_n, n_cx=n)
    S0b = PT.apply_by_fold(P["coefS0"], F0, fold, w)
    m["S0"], d["S0"] = PT.syn_post(x, n, S0b, pr0, fold, k, s2, "day", n_s=nu_n, n_cx=n)
    raw = dict(x=x[k], S0=S0b[k])                     # 原始特征（回归的“原始特征”版用）：窗口得分平均、S₀ 的窗口平均、（有技术分时）S 的窗口平均
    if tech_eval:
        raw["S"] = Sb[k]
    return dict(aidx=a[k], m=m, d=d, noise=s2[k] / K, w=w, raw=raw, fold=fold[k], s2=s2[k])


def fwd_cells(rec: SY.PRec, room: str, co: dict, K: int, P: dict, tech_eval: bool, labs=PT.PS.LABELS):
    """所有 (窗口类型, N) 的行：生成器，产出 (lab, N, rows)。rows['y'] = 其后 K 个半庄的修正后平均。"""
    o = co[f"o{K}"]
    base = np.isfinite(o) & (co["band"] >= 0)
    Ns = np.unique(co["N"][base])
    for lab in labs:
        if lab not in P["spS0"].series:
            continue
        lo, hi = P["spS"].range(lab) if (tech_eval and lab in P["spS"].series) else P["spS0"].range(lab)
        if tech_eval and lab not in P["spS"].series:
            continue
        for N in Ns:
            w = window_len(room, lab, int(N))
            if lab != "whole" and N < w + NEED_E:
                continue
            if N < lo:
                continue
            if tech_eval and N > P4.TECH_MAX[room]:
                continue
            sel = base & (co["N"] == N)
            a = co["a"][sel]
            if len(a) < 40:
                continue
            r = fwd_group(rec, room, lab, int(N), a, P, K, tech_eval)
            if r is None:
                continue
            yy = dict(zip(co["a"][sel], o[sel]))
            r["y"] = np.array([yy[i] for i in r["aidx"]])
            yield lab, int(N), r
