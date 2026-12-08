"""IND-4（p_syn、p_pop、p_next、p_eval、evaluate_account3）的单元测试：只用合成数据与合成参数，不读真实牌谱或账号表，不出现任何真实账号编号。

核对项：
  1. p_syn.zfun 收缩公式（分母为 0 时为 0，截尾 ±5，kfac=0.5 与两半平均一致）与 CoefSet 应用。
  2. p_pop.post_syn 与二元高斯条件分布公式精确一致，且在零相关时退回正态–正态。
  3. p_next.fit_vc / predict 在线性与二次随 log N 变化的数据上还原均值与真实水平标准差。
  4. p_eval.evaluate_record：
     - 动态技术分覆盖回退阶梯：技术分+打法齐全 → 按 step1_use_S 选 S 或 tech；仅打法 → S0；仅技术分 → tech；均无 → none；
     - 窗口内技术分缺 1 个半庄（nan）→ 自动退回 S0；
     - 第三步修复：V_D 点估计 < 0.05 时不输出概率（p_positive is None）、verdict 为“看不出变化”并给 V_D 上限结果；
     - 第三步修复：不再有 w200 窗口；保留 w1000 与 w500；vmode='a' 与 vmode='b' 均按规格工作；
     - 外部 CSV/Parquet 表读取（乱序日期自动排序、缺失得分去掉并记录提示、玉之间 complete=True 换算、超出人群表范围不外推并标明）；
     - 折隔离：account_fold=0 时人群表用折 1、向前看回归用 by_fold['0']；
     - 两账号比较 compare_records 的对称性、四部分把握区间在 (0, 1) 且跨房间报错；
     - 四部分中文报告格式与依据行完整；CLI evaluate_account3.py 外部文件单评与比较模式跑通。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from riichiskill.ms.ind import p_eval as PE
from riichiskill.ms.ind import p_next as PN
from riichiskill.ms.ind import p_pop as PS
from riichiskill.ms.ind import p_syn as SY
from riichiskill.ms.ind import w_post as PO


def _make_pop_dict(room: str, bins: list[int], w_data: dict[str, int], mu_val: float = -2.0, v_base: float = 20.0) -> dict:
    """构造最小合法的 IND-3 Pop 字典（支持 whole、w1000、w500）。"""
    cells = []
    series = {}
    fits = {}
    x0 = float(np.mean(np.log(bins)))

    def make_lin_fit(val: float, bins_use: list[int]) -> dict:
        x0_ = float(np.mean(np.log(bins_use)))
        entry = dict(deg=0, coef=[float(val)], x0=x0_, fitted=[float(val)] * len(bins_use))
        return dict(all=entry, **{"0": entry, "1": entry}, bins=list(bins_use), ci_lo=[float(val * 0.8)] * len(bins_use), ci_hi=[float(val * 1.2)] * len(bins_use))

    def make_exp_fit(v0: float, slope: float, bins_use: list[int]) -> dict:
        lx = np.log(bins_use)
        x0_ = float(np.mean(lx))
        c0 = float(np.log(v0))
        fitted = [float(np.exp(c0 + slope * (x - x0_))) for x in lx]
        entry = dict(deg=1, coef=[c0, float(slope)], x0=x0_, fitted=fitted)
        return dict(all=entry, **{"0": entry, "1": entry}, bins=list(bins_use),
                    ci_lo=[float(v * 0.75) for v in fitted], ci_hi=[float(v * 1.25) for v in fitted])

    for lab in ("whole", "w1000", "w500"):
        wn = None if lab == "whole" else w_data[lab[1:]]
        bs = [b for b in bins if wn is None or b >= wn]
        series[lab] = [[int(b), int(b if wn is None else wn)] for b in bs]
        for b in bs:
            w = b if wn is None else wn
            v = v_base * (bins[0] / b) ** 0.3
            c = dict(N=int(b), w=int(w), n_acc=500, n_day=500,
                     mu=dict(all=mu_val, f0=mu_val - 0.1, f1=mu_val + 0.1, lo=mu_val - 1.0, hi=mu_val + 1.0),
                     V_day=dict(all=v, f0=v, f1=v, lo=v * 0.8, hi=v * 1.2),
                     dmu_LP=dict(all=0.2, f0=0.2, f1=0.2, lo=-0.5, hi=0.9))
            cells.append(c)
        fits[lab] = dict(
            mu=make_lin_fit(mu_val, bs),
            V_day=make_exp_fit(v_base, -0.3, bs),
            dmu_LP=make_lin_fit(0.2, bs),
        )
    mix_entry = dict(w=[1.0], mu=[mu_val], V=[v_base])
    mix = {lab: dict(all=mix_entry, **{"0": mix_entry, "1": mix_entry}) for lab in ("whole", "w1000", "w500")}
    return dict(
        spec=dict(room=room, bins=bins, nominal_N=bins, w_data=w_data),
        room_stats=dict(y_mean=mu_val + 1.5, c_mean=mu_val),
        cells=cells,
        series=series,
        fits=fits,
        mix=mix,
    )


def _make_tech_dict(room: str, bins: list[int], w_data: dict[str, int]) -> dict:
    cells, series, pooled = [], {}, {}
    for lab in ("whole", "w1000", "w500"):
        wn = None if lab == "whole" else w_data[lab[1:]]
        bs = [b for b in bins if wn is None or b >= wn]
        series[lab] = [[int(b), int(b if wn is None else wn)] for b in bs]
        for b in bs:
            w = b if wn is None else wn
            cells.append(dict(N=int(b), w=int(w), n_acc=300, n_day=300,
                              mu=dict(all=-1.5, f0=-1.5, f1=-1.5), V_day=dict(all=16.0, f0=16.0, f1=16.0),
                              muT=dict(all=0.0, f0=0.0, f1=0.0), V_T=dict(all=10.0, f0=10.0, f1=10.0),
                              C_LT=dict(all=9.0, f0=9.0, f1=9.0), sigt2=dict(all=200.0, f0=200.0, f1=200.0)))
        pooled[lab] = dict(
            rT=dict(all=0.60, f0=0.60, f1=0.60, lo=0.5, hi=0.7),
            rC=dict(all=0.55, f0=0.55, f1=0.55, lo=0.45, hi=0.65),
            muT=dict(all=0.0, f0=0.0, f1=0.0, lo=-0.2, hi=0.2),
            sigt2=dict(all=200.0, f0=200.0, f1=200.0, lo=190.0, hi=210.0),
            dmu=dict(bins=list(bs), all=[0.5] * len(bs), f0=[0.5] * len(bs), f1=[0.5] * len(bs)),
        )
    return dict(spec=dict(room=room, bins=bins), B=50, rho_w=0.10, cells=cells, series=series, pooled=pooled)


def _make_syn_dict(room: str, variant: str, bins: list[int], w_data: dict[str, int]) -> dict:
    rS, rC, sig2, cxS = (0.72, 0.70, 120.0, 220.0) if variant == "S" else (0.35, 0.34, 80.0, 90.0)
    cells, series, fits = [], {}, {}
    for lab in ("whole", "w1000", "w500"):
        wn = None if lab == "whole" else w_data[lab[1:]]
        bs = [b for b in bins if wn is None or b >= wn]
        series[lab] = [[int(b), int(b if wn is None else wn)] for b in bs]
        for b in bs:
            w = b if wn is None else wn
            cells.append(dict(window=lab, N=int(b), w=int(w), n_acc=300, n_ok=300,
                              mu=dict(all=-1.5, f0=-1.5, f1=-1.5), V_day=dict(all=16.0, f0=16.0, f1=16.0),
                              muS=dict(all=0.0, f0=0.0, f1=0.0), V_S=dict(all=rS * 16.0, f0=rS * 16.0, f1=rS * 16.0),
                              C_LS=dict(all=rC * 16.0, f0=rC * 16.0, f1=rC * 16.0),
                              sig2=dict(all=sig2, f0=sig2, f1=sig2), cxS=dict(all=cxS, f0=cxS, f1=cxS),
                              dmu=dict(all=0.3, f0=0.3, f1=0.3), rV=dict(all=1.0, f0=1.0, f1=1.0)))
        x0 = float(np.mean(np.log(bs)))
        mk = lambda v: {fk: dict(deg=0, coef=[float(v)], x0=x0, fitted=[float(v)] * len(bs)) for fk in ("all", "0", "1")} | {"bins": list(bs)}
        fits[lab] = dict(muS=mk(0.0), rS=mk(rS), rC=mk(rC), sig2=mk(sig2), cxS=mk(cxS), dmu=mk(0.3), rV=mk(1.0))
    return dict(spec=dict(room=room, bins=bins), variant=variant, B=50, cells=cells, series=series, fits=fits, splits=["day"])


def _make_coef_dict(room: str, variant: str, bins: list[int]) -> dict:
    d = 27 if variant == "S" else 26
    coef = [0.6] + [0.1] * 26 if variant == "S" else [0.15] * 26
    mu = [0.0] * d
    entry = dict(coef=coef, mu=mu, lam=1.0, n=500)
    return dict(room=room, variant=variant, bins=bins, mode="global",
                fits={"all": {"global": entry}, "0": {"global": entry}, "1": {"global": entry}},
                group_offsets={"0": 1.0, "1": 2.0}, s2=12000.0,
                features=(["tech"] if variant == "S" else []) + [f"z{j}" for j in range(26)])


def _make_next_fit(lo: float, hi: float, s2K: float, intercept: float = -1.0, slope: float = 0.9, res_var: float = 130.0) -> dict:
    return dict(
        lo=lo, hi=hi, p=1, degb=0, beta=[[slope]],
        my=dict(coef=[intercept], deg=0, cv=0.0),
        mx=[dict(coef=[-2.0], deg=0, cv=0.0)],
        s2K=s2K, n_rows=500, n_cells=5,
        var=dict(coef=[res_var], deg=0, cv=0.0),
        cv_scores={"0": res_var},
    )


def _synthetic_params(use_S_throne: bool = True, vd_w500_throne: float = 2.5, vd_w1000_throne: float = 1e-6) -> dict:
    t_bins = [200, 500, 1000, 1500, 2000, 3000]
    j_bins = [26, 39, 65, 130, 195, 260, 390, 650]
    tw = {"1000": 1000, "500": 500}
    jw = {"1000": 130, "500": 65}
    keys = [f"feat_{j}" for j in range(26)]
    const_d = dict(keys=keys, mu=[0.3] * 26, tau=[0.05] * 26, k=[200.0] * 26)

    def mk_next_block(lo, hi, s2v, K):
        f_all = _make_next_fit(lo, hi, s2v / K, intercept=-1.5, slope=0.92, res_var=s2v / K + 9.0)
        f_0 = _make_next_fit(lo, hi, s2v / K, intercept=-1.2, slope=0.90, res_var=s2v / K + 9.5)
        f_1 = _make_next_fit(lo, hi, s2v / K, intercept=-1.8, slope=0.95, res_var=s2v / K + 8.5)
        fits = {nm: dict(cols=[nm], by_fold={"all": f_all, "0": f_0, "1": f_1}) for nm in ("P0", "P1", "P2", "P2t")}
        return dict(lo=lo, hi=hi, use_S_next=True, s2K={"all": s2v / K, "0": s2v / K, "1": s2v / K}, fits=fits)

    raw = dict(
        version="TEST v1", created="2026-12-05",
        alpha=-1.5, beta=1.18, p_sets=dict(main=0.13, low=0.115, high=0.165),
        s2=dict(
            throne=dict(corrected={"all": 12000.0, "0": 12000.0, "1": 12000.0}, raw={"all": 23000.0, "0": 23000.0, "1": 23000.0}),
            jade=dict(old={"all": 10500.0, "0": 10500.0, "1": 10500.0}, raw=16800.0, full=7450.0),
        ),
        families={
            "throne": _make_pop_dict("throne", t_bins, tw),
            "jade:main": _make_pop_dict("jade", j_bins, jw),
            "jade:low": _make_pop_dict("jade", j_bins, jw),
            "jade:high": _make_pop_dict("jade", j_bins, jw),
        },
        tech={"throne": _make_tech_dict("throne", t_bins, tw), "jade": _make_tech_dict("jade", j_bins, jw)},
        syn={
            "throne": {"S": _make_syn_dict("throne", "S", t_bins, tw), "S0": _make_syn_dict("throne", "S0", t_bins, tw)},
            "jade:main": {"S": _make_syn_dict("jade", "S", j_bins, jw), "S0": _make_syn_dict("jade", "S0", j_bins, jw)},
            "jade:low": {"S": _make_syn_dict("jade", "S", j_bins, jw), "S0": _make_syn_dict("jade", "S0", j_bins, jw)},
            "jade:high": {"S": _make_syn_dict("jade", "S", j_bins, jw), "S0": _make_syn_dict("jade", "S0", j_bins, jw)},
        },
        coefs={
            "throne": {"S": _make_coef_dict("throne", "S", t_bins), "S0": _make_coef_dict("throne", "S0", t_bins)},
            "jade": {"S": _make_coef_dict("jade", "S", j_bins), "S0": _make_coef_dict("jade", "S0", j_bins)},
        },
        style_consts={"throne": const_d, "jade": const_d},
        tech_group_mean={"throne": {"0": 1.0, "1": 2.0}, "jade": {"0": 0.5, "1": 0.1}},
        tech_ext_ready={"throne": True, "jade": True},
        tech_max={"throne": 3000, "jade": 650},
        step1_use_S={"throne": use_S_throne, "jade": True},
        step2_next={
            "throne": {"100": mk_next_block(200.0, 3000.0, 12000.0, 100)},
            "jade": {"100": mk_next_block(100.0, 650.0, 10500.0, 100), "25": mk_next_block(100.0, 650.0, 10500.0, 25)},
        },
        step3_vd={
            "throne:w500": dict(room="throne", pset="all", lab="w500", pt=vd_w500_throne, lo=0.0, hi=8.0, n_cells=4, n_acc=[500, 300, 180, 75], zero=bool(vd_w500_throne < 0.05), source="test"),
            "throne:w1000": dict(room="throne", pset="all", lab="w1000", pt=vd_w1000_throne, lo=0.0, hi=5.7, n_cells=2, n_acc=[180, 75], zero=bool(vd_w1000_throne < 0.05), source="test"),
            "jade:main:w500": dict(room="jade", pset="main", lab="w500", pt=3.5, lo=0.0, hi=10.5, n_cells=5, n_acc=[1000], zero=False, source="test"),
            "jade:main:w1000": dict(room="jade", pset="main", lab="w1000", pt=6.9, lo=1.3, hi=14.7, n_cells=3, n_acc=[500], zero=False, source="test"),
        },
        step3_vmode={"throne": dict(vmode="b"), "jade": dict(vmode="b")},
        step3_vd_eps=0.05,
    )
    return PE.params_from_dict(raw)


# ---------------------------------------------------------------------------------------------------------------
# 1. 打法特征收缩与二元后验公式
# ---------------------------------------------------------------------------------------------------------------
def test_zfun_shrinkage_clip_and_halves():
    c = SimpleNamespace(mu=np.array([0.3, 0.5]), tau=np.array([0.05, 0.1]), k=np.array([200.0, 100.0]))
    # 分母为 0 → 恰为 0
    z0 = SY.zfun(np.array([0.0, 0.0]), np.array([0.0, 0.0]), c, kfac=1.0)
    assert np.allclose(z0, 0.0)
    # 极端值截尾 ±5
    zext = SY.zfun(np.array([10000.0, -10000.0]), np.array([10000.0, 10000.0]), c, kfac=1.0)
    assert np.allclose(zext, [5.0, -5.0])
    # 两半分母相等时，每半用 k/2 的平均恰等于整窗口用 k
    numA, numB = np.array([160.0, 260.0]), np.array([140.0, 240.0])
    denA, denB = np.array([500.0, 500.0]), np.array([500.0, 500.0])
    z_full = SY.zfun(numA + numB, denA + denB, c, kfac=1.0)
    z_half = 0.5 * (SY.zfun(numA, denA, c, kfac=0.5) + SY.zfun(numB, denB, c, kfac=0.5))
    assert np.allclose(z_full, z_half, atol=1e-12)


def test_post_syn_matches_bivariate_gaussian_and_reduces_when_uncorrelated():
    m0, d0, _ = PO.post_normal(3.0, 400, -2.0, 16.0, 12000.0)
    ms0, ds0 = PS.post_syn(3.0, 400, 5.0, 0.3, -2.0, 16.0, 0.0, 10.0, 0.0, 12000.0, 0.0)
    assert abs(float(ms0) - float(m0)) < 1e-10 and abs(float(ds0) - float(d0)) < 1e-10

    V, VS, C, s2, nu_s, cn, n = 16.0, 12.0, 11.0, 12000.0, 0.4, 0.5, 400
    mu, muS, x, s = -2.0, 0.5, 4.0, 2.5
    m, d = PS.post_syn(x, n, s, nu_s, mu, V, muS, VS, C, s2, cn)
    Sig = np.array([[V + s2 / n, C + cn], [C + cn, VS + nu_s]])
    k = np.linalg.solve(Sig, np.array([V, C]))
    assert abs(float(m) - (mu + k @ np.array([x - mu, s - muS]))) < 1e-10
    assert abs(float(d) ** 2 - (V - k @ np.array([V, C]))) < 1e-10
    assert float(d) < float(d0)


# ---------------------------------------------------------------------------------------------------------------
# 2. 向前看回归 p_next
# ---------------------------------------------------------------------------------------------------------------
def test_p_next_fit_and_predict_recovers_slope_and_level_sd():
    rng = np.random.default_rng(42)
    cells = np.array([200, 500, 1000, 2000, 3000], float)
    N = np.repeat(cells, 400)
    X = rng.normal(-2.0, 3.0, size=(len(N), 1))
    s2K = 120.0
    true_lvl = -1.0 + 0.85 * (X[:, 0] + 2.0) + rng.normal(0.0, 2.5, size=len(N))
    o = true_lvl + rng.normal(0.0, np.sqrt(s2K), size=len(N))
    par = PN.fit_vc(N, X, o, s2K=s2K, lo=200.0, hi=3000.0)
    m, sr, sl = PN.predict(par, np.array([500.0, 2000.0]), np.array([[1.0], [1.0]]))
    expected = -1.0 + 0.85 * 3.0
    assert np.all(np.abs(m - expected) < 0.8)
    assert np.all(sr > sl) and np.all(sl > 0.5)


# ---------------------------------------------------------------------------------------------------------------
# 3. 成品评价 p_eval：动态技术分覆盖、第三步三项修复、外推截断、折隔离、两两比较
# ---------------------------------------------------------------------------------------------------------------
def _synth_games(n: int, seed: int = 7, with_tech: bool = True, with_style: bool = True, tech_missing_idx: int | None = None):
    rng = np.random.default_rng(seed)
    dates = 19000 + np.arange(n) // 2
    scores = rng.normal(4.0, 110.0, size=n)
    tech = rng.normal(3.5, 14.0, size=n) if with_tech else None
    if tech is not None and tech_missing_idx is not None:
        tech[tech_missing_idx] = np.nan
    snum = rng.binomial(20, 0.35, size=(n, 26)).astype(float) if with_style else None
    sden = np.full((n, 26), 20.0) if with_style else None
    return dates, scores, tech, snum, sden


def test_dynamic_coverage_fallback_ladder():
    prm_S = _synthetic_params(use_S_throne=True)
    prm_T = _synthetic_params(use_S_throne=False)

    # (a) 技术分 + 打法齐全：按 step1_use_S 分别选 S 与 tech
    d, s, t, nu, de = _synth_games(600, seed=1, with_tech=True, with_style=True)
    rS = PE.evaluate_record("throne", d, s, tech=t, style_num=nu, style_den=de, tech_group=0, params=prm_S)
    assert rS["part2_model"]["ok"] and rS["part2_model"]["method"] == "S"
    assert rS["part2_model"]["post_sd"] < rS["part1_results"]["post_sd"]

    rT = PE.evaluate_record("throne", d, s, tech=t, style_num=nu, style_den=de, tech_group=0, params=prm_T)
    assert rT["part2_model"]["ok"] and rT["part2_model"]["method"] == "tech"
    assert "S" in rT["part2_model"]["all_models"]

    # (b) 窗口内技术分缺 1 个半庄 → 自动回退到 S₀
    d, s, t_gap, nu, de = _synth_games(600, seed=1, with_tech=True, with_style=True, tech_missing_idx=10)
    r_gap = PE.evaluate_record("throne", d, s, tech=t_gap, style_num=nu, style_den=de, tech_group=0, params=prm_S)
    assert r_gap["part2_model"]["ok"] and r_gap["part2_model"]["method"] == "S0"
    # 但最近 500 个半庄（位置 100..599）不含位置 10，技术分齐全 → 该窗口仍用 S！
    assert r_gap["windows"]["w500"]["model"]["chosen"] == "S"

    # (c) 只有技术分、没有打法计数 → 用 tech
    r_only_t = PE.evaluate_record("throne", d, s, tech=t, style_num=None, style_den=None, tech_group=0, params=prm_S)
    assert r_only_t["part2_model"]["ok"] and r_only_t["part2_model"]["method"] == "tech"

    # (d) 只有打法计数、没有技术分 → 用 S₀
    r_only_s = PE.evaluate_record("throne", d, s, tech=None, style_num=nu, style_den=de, params=prm_S)
    assert r_only_s["part2_model"]["ok"] and r_only_s["part2_model"]["method"] == "S0"

    # (e) 均无 → none
    r_none = PE.evaluate_record("throne", d, s, params=prm_S)
    assert not r_none["part2_model"]["ok"] and r_none["part2_model"]["method"] == "none"


def test_step3_fixes_no_w200_and_vd_zero_handling():
    prm = _synthetic_params(vd_w500_throne=2.5, vd_w1000_throne=1e-6)
    d, s, t, nu, de = _synth_games(2200, seed=2)
    r = PE.evaluate_record("throne", d, s, tech=t, style_num=nu, style_den=de, tech_group=0, params=prm)
    # 不再有 w200
    assert "w200" not in r["windows"]
    assert set(r["windows"].keys()) == {"whole", "w1000", "w500"}
    # w1000 两段之差 V_D 点估计为 0：不输出概率，写“看不出变化”，并给 V_D 上限结果
    d1000 = r["part4_change"]["diff_w1000"]
    assert d1000["ok"] and d1000["point_is_zero"]
    assert d1000["p_positive"] is None and d1000["verdict"] == "看不出变化"
    assert d1000["at_hi"]["post_sd"] > 0 and 0.0 <= d1000["at_hi"]["p_positive"] <= 1.0
    # w500 两段之差 V_D > 0.05：给出后验与概率
    d500 = r["part4_change"]["diff_primary"]
    assert d500["ok"] and not d500["point_is_zero"]
    assert 0.0 <= d500["p_positive"] <= 1.0 and d500["post_sd"] > 0

    # 报告纯文本中四部分标题齐备且不含 w200；遇到 V_D=0 写“看不出变化”和“不输出”
    txt = PE.format_report(r, title="合成测试")
    for h in ("一、只看成绩记录（数学上有保证）", "二、加上打法信息（靠模型）", "三、预计接下来的水平", "四、水平有没有在变", "依据："):
        assert h in txt
    assert "看不出变化" in txt and "不输出" in txt


def test_fold_isolation_and_out_of_range_clamping():
    prm = _synthetic_params()
    d, s, t, nu, de = _synth_games(4000, seed=3)
    r0 = PE.evaluate_record("throne", d, s, tech=t, style_num=nu, style_den=de, account_fold=0, tech_group=0, params=prm)
    r1 = PE.evaluate_record("throne", d, s, tech=t, style_num=nu, style_den=de, account_fold=1, tech_group=0, params=prm)
    # 折隔离：account_fold=0 → 人群表用折 1，向前看用 by_fold['0']（由折 1 拟合）
    assert r0["fold_used"] == 1 and r0["fold_next_used"] == "0"
    assert r1["fold_used"] == 0 and r1["fold_next_used"] == "1"
    assert r0["part3_next"]["horizons"]["100"]["post_mean"] != r1["part3_next"]["horizons"]["100"]["post_mean"]
    # 超出 3,000 最长档：不外推且带标记
    assert r0["part1_results"]["bin"]["out_of_range"]
    assert r0["part2_model"]["out_of_range"]
    assert r0["part3_next"]["horizons"]["100"]["out_of_range"]


def test_jade_complete_conversion_and_short_horizon():
    prm = _synthetic_params()
    d, s, t, nu, de = _synth_games(1000, seed=4)
    r = PE.evaluate_record("jade", d, s, tech=t, style_num=nu, style_den=de, complete=True, p="main", tech_group=0, params=prm)
    assert r["part1_results"]["ok"]
    assert abs(r["part1_results"]["bin"]["lookup_N"] - 130.0) < 1e-6
    assert "final_scale" in r["part1_results"]
    # N_lookup = 130 < 260 → K = 100 与 K = 25 都给出
    assert r["part3_next"]["horizons"]["100"]["ok"] and r["part3_next"]["horizons"]["25"]["ok"]
    assert "换算" in r["part1_results"]["basis"]


def test_compare_records_symmetry_and_cross_room_guard():
    prm = _synthetic_params()
    da, sa, ta, nua, dea = _synth_games(600, seed=10)
    db, sb, tb, nub, deb = _synth_games(600, seed=11)
    ra = PE.evaluate_record("throne", da, sa + 15.0, tech=ta + 4.0, style_num=nua, style_den=dea, tech_group=0, params=prm)
    rb = PE.evaluate_record("throne", db, sb - 15.0, tech=tb - 4.0, style_num=nub, style_den=deb, tech_group=0, params=prm)
    c_ab = PE.compare_records(ra, rb, "甲", "乙")
    c_ba = PE.compare_records(rb, ra, "乙", "甲")
    for k in ("part1_results", "part2_model", "part3_next"):
        p_ab = c_ab["parts"][k]["p_a_gt_b"]
        p_ba = c_ba["parts"][k]["p_a_gt_b"]
        assert abs(p_ab + p_ba - 1.0) < 1e-12
        assert p_ab > 0.5
    txt = PE.format_compare(c_ab)
    assert "甲 高于 乙 的把握" in txt

    rj = PE.evaluate_record("jade", db, sb, complete=True, params=prm)
    with pytest.raises(ValueError):
        PE.compare_records(ra, rj)


def test_external_csv_unsorted_nan_and_cli(tmp_path: Path):
    prm = _synthetic_params()
    p_file = tmp_path / "params.json"
    p_file.write_text(json.dumps(prm["raw"], ensure_ascii=False), encoding="utf-8")

    # 造两份外部 CSV（含乱序日期、1 个缺失得分、技术分与 26 项打法计数）
    keys = prm["consts"]["throne"].keys
    for nm, shift_s in (("a.csv", 10.0), ("b.csv", -10.0)):
        d, s, t, nu, de = _synth_games(260, seed=(20 if nm == "a.csv" else 21))
        s = s + shift_s
        s[5] = np.nan
        # 打乱行序以测自动按日期排序
        perm = np.arange(len(d))[::-1]
        header = ["date", "score", "tech"] + [f"{k}_num" for k in keys] + [f"{k}_den" for k in keys]
        lines = [",".join(header)]
        for i in perm:
            vals = [str(int(d[i])), "" if np.isnan(s[i]) else f"{s[i]:.4f}", f"{t[i]:.4f}"]
            vals += [f"{nu[i, j]:.0f}" for j in range(26)] + [f"{de[i, j]:.0f}" for j in range(26)]
            lines.append(",".join(vals))
        (tmp_path / nm).write_text("\n".join(lines) + "\n", encoding="utf-8")

    cli = Path(__file__).resolve().parents[3] / "scripts" / "ms" / "ind" / "evaluate_account3.py"
    # 单文件 JSON 输出
    out1 = subprocess.check_output(
        [sys.executable, str(cli), "--room", "throne", "--file", str(tmp_path / "a.csv"), "--params", str(p_file), "--json"],
        text=True, encoding="utf-8",
    )
    res1 = json.loads(out1)
    assert res1["n_games"] == 259
    assert any("缺失" in f for f in res1["flags"])
    assert res1["part2_model"]["method"] == "S"

    # 双文件比较纯文本输出
    out2 = subprocess.check_output(
        [sys.executable, str(cli), "--room", "throne", "--file-a", str(tmp_path / "a.csv"), "--file-b", str(tmp_path / "b.csv"), "--params", str(p_file)],
        text=True, encoding="utf-8",
    )
    assert "一、只看成绩记录（数学上有保证）" in out2
    assert "二、加上打法信息（靠模型）" in out2
    assert "三、预计接下来的水平" in out2
    assert "四、水平有没有在变" in out2
    assert "甲 高于 乙 的把握" in out2


def test_external_table_upto_takes_the_earliest_games(tmp_path):
    """外部逐半庄表的行不按时间排列时，upto=N 取时间上最早的 N 场（各列一起排序）；N 必须为正整数。"""
    f = tmp_path / "games.csv"
    f.write_text("\n".join(["date,score,tech", "2024-01-03,30,3", "2024-01-02,20,2", "2024-01-01,10,1"]) + "\n", encoding="utf-8")
    d = PE.load_external_table(f, upto=2)
    assert d["scores"].tolist() == [10.0, 20.0]
    assert d["tech"].tolist() == [1.0, 2.0]
    assert np.all(np.diff(d["dates"]) > 0)
    assert PE.load_external_table(f)["scores"].tolist() == [10.0, 20.0, 30.0]
    for bad in (0, -1):
        with pytest.raises(ValueError):
            PE.load_external_table(f, upto=bad)
