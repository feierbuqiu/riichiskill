"""IND-4（总控 2026-12-05 17:35 的补充）：技术分版（IND-3 的二元正态）的人群表在扩展覆盖上重估。

IND-3 的 w_tech.build_tech 只做到技术分原覆盖的记录长度档（王座之间 ≤ 1,000；玉之间 ≤ 195）。这里照同一套算法（w_tech.cell_stats_tech 逐格、同样的合并因子与区间），
把记录长度档放宽到扩展覆盖（p_paths.TECH_MAX：王座之间 ≤ 3,000；玉之间 ≤ 650），其余一字不改；IND-3 的代码与表不动。
"""
from __future__ import annotations

import numpy as np

from . import p_paths as P4
from . import w_pop as PP
from . import w_tech as TE
from .w_rec import Rec


def tech_spec_ext(room: str) -> dict:
    sp = dict(PP.spec(room, "main"))
    Tm = P4.TECH_MAX[room]
    keep = [i for i, b in enumerate(sp["bins"]) if b <= Tm]
    sp["bins"] = [sp["bins"][i] for i in keep]
    sp["nominal_N"] = [sp["nominal_N"][i] for i in keep]
    return sp


def build_tech_ext(rec: Rec, pop_all: PP.Pop, Wm: np.ndarray) -> dict:
    """w_tech.build_tech 的同样算法，记录长度档取到扩展覆盖。"""
    room = pop_all.d["spec"]["room"]
    sp = tech_spec_ext(room)
    cnt = TE.tech_counts(rec)
    cell_keys, series = PP.cells_of(sp)
    cs = {}
    for key in cell_keys:
        st = TE.cell_stats_tech(rec, key[0], key[1], Wm, cnt)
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
    for lab, lst in ser.items():
        pooled[lab] = {}
        for nm, key in (("rT", "rT"), ("rC", "rC")):
            vals = np.array([cs[k][nm] for k in lst])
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
        dm = {"all": [], "f0": [], "f1": []}
        for (N, w) in lst:
            c0 = cs[(N, w)]["mu"]
            for fk, col, fo in (("all", 0, "all"), ("f0", 1, 0), ("f1", 2, 1)):
                dm[fk].append(float(c0[col] - pop_all.lookup(lab, N, "mu", fo)))
        pooled[lab]["dmu"] = dict(bins=[int(k[0]) for k in lst], **dm)
    return dict(spec=sp, B=int(B), rho_w=TE.within_corr(rec), cells=cells, series={lab: [[int(a), int(b)] for a, b in lst] for lab, lst in ser.items()}, pooled=pooled)
