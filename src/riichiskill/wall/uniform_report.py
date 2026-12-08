"""整山均匀性检验的汇总：把一个 WallTables 变成一组「统计量、自由度、p 值」的行。

headline(tables) 给出每个检验族一行（真数据和蒙特卡罗对照共用同一份代码）：
    name   检验名
    stat   统计量（χ² 类是 Pearson 统计量按零分布校正后的值；z 类是标准化偏差）
    df     自由度（z 类为 0）
    p      主 p 值：χ² 类是右尾；z 类是双侧
    p_lo   左尾（χ² 类，检查「过于均匀」）；z 类为 nan
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from . import stats as S
from .tabulate import CONSEC_ROWS, WallTables


def _row(name, stat, df, p, p_lo=float("nan"), note=""):
    return dict(name=name, stat=float(stat), df=int(df), p=float(p), p_lo=float(p_lo), note=note)


def hand_tests(t: WallTables) -> list[dict]:
    rows = []
    P = S.hand_suit_probs()
    valid = P > 0
    Pd = S.hand_distinct_probs()
    for b in range(4):
        r = S.binned_chi2(t.hand_suit[b][valid], P[valid], 20.0)
        rows.append(_row(f"hand_suit_block{b}", r["T"], r["df"], r["p_upper"], r["p_lower"], f"bins={r['nbin']}"))
    for b in range(4):
        r = S.binned_chi2(t.hand_distinct[b], Pd, 20.0)
        rows.append(_row(f"hand_distinct_block{b}", r["T"], r["df"], r["p_upper"], r["p_lower"], f"bins={r['nbin']}"))
    return rows


def headline(t: WallTables, shanten_min_exp: float = 50.0) -> list[dict]:
    rows = []
    for level in ("id136", "type34", "type37"):
        O = S.collapse_pos_tile(t.pos_tile, level)
        r = S.pearson_pos_cat(O, S.type_sizes(level))
        rows.append(_row(f"pos_{level}", r["T_adj"], r["df"], r["p_upper"], r["p_lower"], f"N={int(r['N'])}"))
        rows.append(_row(f"pos_{level}_row_ks", r["ks_row_p"], 0, r["ks_row_p"], note="KS of 136 row p-values"))
        rows.append(_row(f"pos_{level}_col_ks", r["ks_col_p"], 0, r["ks_col_p"], note="KS of column p-values"))
    sizes_type = np.full(34, 4.0)
    sizes_suit = np.array([36.0, 36.0, 36.0, 28.0])
    for nm, C, sz in (("type", t.pair_type, sizes_type), ("suit", t.pair_suit, sizes_suit)):
        f = S.pair_family(C, t.n, sz)
        rows.append(_row(f"pair_{nm}_family", f["T"] / f["c"], round(f["nu"]), f["p_upper"], f["p_lower"],
                         f"mean={f['mean']:.0f} var={f['var']:.0f} c={f['c']:.5f}"))
        z1 = float(f["lag"][0, 5])
        rows.append(_row(f"pair_{nm}_lag1_z", z1, 0, 2 * sps.norm.sf(abs(z1)), note="adjacent positions pooled"))
        rows.append(_row(f"pair_{nm}_lag_maxabs", f["max_abs_z_lag"], 0, f["p_lag_bonf"], note=f"argmax lag {f['argmax_lag']}, Bonferroni over 135 lags"))
    rows.extend(hand_tests(t))
    for nm, tab in (("block", t.sh_block), ("seat", t.sh_seat)):
        r = S.shanten_perm_test(tab, t.s1, t.s2, shanten_min_exp)
        rows.append(_row(f"shanten_by_{nm}", r["Q"], r["df"], r["p_upper"], r["p_lower"], f"cols={len(r['groups'])}"))
    d = S.dice_tests(t.dice)
    for k in ("joint_uniform", "d0_uniform", "d1_uniform", "independence", "sum_triangular"):
        rows.append(_row(f"dice_{k}", d[k]["T"], d[k]["df"], d[k]["p_upper"], d[k]["p_lower"]))
    for i, (kind, lag) in enumerate(CONSEC_ROWS):
        c = S.consec_summary(t.consec[i])
        if c["n"] == 0:
            continue
        rows.append(_row(f"consec_{kind}_lag{lag}_id_z", c["z_id"], 0, 2 * sps.norm.sf(abs(c["z_id"])), note=f"pairs={c['n']}"))
        rows.append(_row(f"consec_{kind}_lag{lag}_type_z", c["z_type"], 0, 2 * sps.norm.sf(abs(c["z_type"])), note=f"pairs={c['n']}"))
    return rows
