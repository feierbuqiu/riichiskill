"""IND-1d 的测试：玉之间按窗口取参数（blend.py、evaluate2.evaluate 的 blend 分支与报告文字）、斜率表的 200–300 档、人群平均路径按档取（bracket.py）。
全部是合成数据与手写参数，不读任何真实数据、不出现真实账号编号。"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from riichiskill.ms.ind import blend as BL
from riichiskill.ms.ind import bracket as BR
from riichiskill.ms.ind import evaluate2 as E2
from riichiskill.ms.ind import slope as SL
from riichiskill.ms.ind import struct_eval as SE
from riichiskill.ms.ind.window import Games

from conftest import synth_games
from test_ind_evaluate2 import toy_account, toy_par, toy_params, toy_tp


# ---------------------------------------------------------------------------------------------------------------
# 公式
# ---------------------------------------------------------------------------------------------------------------
def test_weight_is_zero_up_to_200_one_from_300_and_linear_between():
    N = np.array([20, 100, 200, 201, 225, 250, 275, 299, 300, 301, 650, 3000])
    w = BL.weight(N)
    assert w[0] == w[1] == w[2] == 0.0 and w[-1] == w[-2] == w[-3] == w[8] == 1.0
    assert w[4] == pytest.approx(0.25) and w[5] == pytest.approx(0.5) and w[6] == pytest.approx(0.75)
    assert np.all(np.diff(w) >= 0)
    assert float(BL.weight(260, lo=200, hi=300)) == pytest.approx(0.6)


def test_mix_has_the_variance_of_the_weighted_mixture_of_two_normals():
    rng = np.random.default_rng(1)
    me, ve, ml, vl, w = -1.0, 4.0, 2.5, 9.0, 0.3
    m, v = BL.mix(w, me, ve, ml, vl)
    pick = rng.random(2_000_000) < w
    x = np.where(pick, rng.normal(ml, np.sqrt(vl), pick.size), rng.normal(me, np.sqrt(ve), pick.size))
    assert m == pytest.approx(x.mean(), abs=0.01) and v == pytest.approx(x.var(), rel=0.01)
    assert BL.mix(0.0, me, ve, ml, vl) == (me, ve) and BL.mix(1.0, me, ve, ml, vl) == (ml, vl)
    m2, v2 = BL.mix(0.4, 1.0, 5.0, 1.0, 5.0)                           # 两版一致时没有额外方差
    assert (m2, v2) == (pytest.approx(1.0), pytest.approx(5.0))


def _tgt(m, d, pm, psd, fl, nv=100.0):
    return dict(m=m, d=d, prior_m=pm, prior_sd=psd, floor=fl, n_valid=nv)


def test_mix_target_endpoints_population_moments_and_floor():
    e, l = _tgt(1.0, 3.0, -2.0, 4.0, 2.0), _tgt(2.0, 2.5, -1.0, 3.5, 1.8)
    r0, r1 = BL.mix_target(0.0, e, l), BL.mix_target(1.0, e, l)
    assert (r0["m"], r0["d"], r0["prior_m"], r0["prior_sd"]) == pytest.approx((1.0, 3.0, -2.0, 4.0))
    assert (r1["m"], r1["d"], r1["prior_m"], r1["prior_sd"]) == pytest.approx((2.0, 2.5, -1.0, 3.5))
    r = BL.mix_target(0.5, e, l)
    assert r["m"] == pytest.approx(1.5) and r["d"] ** 2 == pytest.approx(0.5 * 9.0 + 0.5 * 6.25 + 0.25 * 1.0)
    assert r["prior_m"] == pytest.approx(-1.5) and r["prior_sd"] ** 2 == pytest.approx(0.5 * 16.0 + 0.5 * 12.25 + 0.25 * 1.0)
    assert r["floor"] == pytest.approx(np.sqrt(0.5 * 4.0 + 0.5 * 3.24)) and r["d"] >= r["floor"]


def _co(n=6, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    N = np.array([100, 200, 225, 250, 300, 400])[:n]
    co = dict(a=np.arange(n), N=N, bin=np.zeros(n, int), fold=np.zeros(n, int), has3=np.ones(n, np.int8), rem=np.full(n, 500), f=np.full(n, 0.02),
              m2=rng.normal(size=n) + shift, d2=2.0 + rng.random(n), s2T2=np.full(n, 10000.0), m3=rng.normal(size=n) + shift, d3=2.0 + rng.random(n), s2T3=np.full(n, 9000.0),
              o25=rng.normal(size=n), o100=rng.normal(size=n))
    return co


def test_blend_co_matches_formulas_and_checks_row_alignment():
    ce, cl = _co(seed=1), _co(seed=2, shift=0.5)
    for k in ("a", "N", "bin", "fold", "has3", "rem", "o25", "o100"):
        cl[k] = ce[k].copy()
    cl["f"] = np.full(6, 0.05)
    out = BL.blend_co(ce, cl)
    w = BL.weight(ce["N"])
    for tag in ("2", "3"):
        m = w * cl[f"m{tag}"] + (1 - w) * ce[f"m{tag}"]
        v = w * cl[f"d{tag}"] ** 2 + (1 - w) * ce[f"d{tag}"] ** 2 + w * (1 - w) * (cl[f"m{tag}"] - ce[f"m{tag}"]) ** 2
        noise = w * 1.05 * cl[f"s2T{tag}"] + (1 - w) * 1.02 * ce[f"s2T{tag}"]
        assert np.allclose(out[f"m{tag}"], m) and np.allclose(out[f"d{tag}"] ** 2, v) and np.allclose(out[f"s2T{tag}"], noise)
    assert np.all(out["f"] == 0.0)
    # 预测 sd² = d² + (1 + f) s2T / K：f 置 0 后等于两版预测方差的混合
    ok, m, d, sd, o = SL.method_arrays(out, "2", 100)
    assert np.allclose(sd ** 2, out["d2"] ** 2 + out["s2T2"] / 100)
    # 端点：N ≤ 200 的行等于第二版，N ≥ 300 的行等于第三版
    assert np.allclose(out["m2"][w == 0], ce["m2"][w == 0]) and np.allclose(out["d2"][w == 1], cl["d2"][w == 1])
    bad = copy.deepcopy(cl)
    bad["N"] = bad["N"][::-1].copy()
    with pytest.raises(ValueError):
        BL.blend_co(ce, bad)
    bad = copy.deepcopy(cl)
    bad["o25"][0] += 1.0
    with pytest.raises(ValueError):
        BL.blend_co(ce, bad)


def test_blend_holdout_endpoints_and_mixture():
    rng = np.random.default_rng(3)
    n = 50

    def h(shift):
        d2, d3 = 2.0 + rng.random(n), 2.0 + rng.random(n)
        return dict(a=np.arange(n), m2=rng.normal(size=n) + shift, d2=d2, sd2=np.sqrt(d2 ** 2 + 4.0), m3=rng.normal(size=n) + shift, d3=d3, sd3=np.sqrt(d3 ** 2 + 5.0), o=rng.normal(size=n), has3=np.ones(n, np.int8), nH=np.full(n, 50.0))
    he, hl = h(0.0), h(1.0)
    assert np.allclose(BL.blend_holdout(he, hl, 150)["m2"], he["m2"]) and np.allclose(BL.blend_holdout(he, hl, 650)["sd3"], hl["sd3"])
    r = BL.blend_holdout(he, hl, 250)
    v = 0.5 * hl["d2"] ** 2 + 0.5 * he["d2"] ** 2 + 0.25 * (hl["m2"] - he["m2"]) ** 2
    assert np.allclose(r["d2"] ** 2, v) and np.allclose(r["sd2"] ** 2, v + 0.5 * 4.0 + 0.5 * 4.0)
    he["a"] = he["a"][::-1].copy()
    with pytest.raises(ValueError):
        BL.blend_holdout(he, hl, 250)


# ---------------------------------------------------------------------------------------------------------------
# 单个账号的评价
# ---------------------------------------------------------------------------------------------------------------
def blend_params():
    p = toy_params()
    late = copy.deepcopy(p["rooms"]["jade"])
    early = copy.deepcopy(p["rooms"]["jade"])
    for k in ("fold0", "fold1", "all"):
        early["sets"][k]["par"] = toy_par(tau2=9.0, w1=6.0, f=0.04, mu=np.array([-1.0, 0.3, 0.0])).as_dict()
        early["sets"][k]["s2"] = 11000.0
        early["sets"][k]["sl"] = dict(a0=11000.0, b=-50.0, L0=-1.0)
    early["form_c"], early["form_t"] = "F1", "T2"
    late["form_c"], late["form_t"] = "Z1w12l40", "Tzw0"
    p["rooms"]["jade"] = late
    p.update(file="params_v4.json", version="test v4", created="2026-12-05 00:00:00",
             blend=dict(room="jade", lo=200, hi=300, early=early, early_meta=dict(file="params_v2.json", version="v2", created="x"), late_meta=dict(file="params_v3.json", version="v3", created="y")))
    return p


@pytest.mark.parametrize("n, kind, w", [(150, "第二版", 0.0), (200, "第二版", 0.0), (225, "过渡", 0.25), (250, "过渡", 0.5), (300, "第三版", 1.0), (350, "第三版", 1.0)])
def test_evaluate_blend_segment_and_formulas(n, kind, w):
    p = blend_params()
    df = toy_account(n=n, tech_n=min(n, 300))
    res = E2.evaluate("jade", 7, p, df=df)
    seg = res["segment"]
    assert seg["kind"] == kind and seg["w"] == pytest.approx(w) and seg["n"] == n
    e = E2._evaluate_one("jade", 7, E2._view(p, "early"), df=df)
    l = E2._evaluate_one("jade", 7, E2._view(p, "late"), df=df)
    assert set(seg["parts"]) == ({"early"} if w == 0 else {"late"} if w == 1 else {"early", "late"})
    for m in res["methods"]:
        for t in ("now", "rec"):
            r, a, b = res["methods"][m][t], e["methods"][m][t], l["methods"][m][t]
            mm = w * b["m"] + (1 - w) * a["m"]
            vv = w * b["d"] ** 2 + (1 - w) * a["d"] ** 2 + w * (1 - w) * (b["m"] - a["m"]) ** 2
            assert r["m"] == pytest.approx(mm) and r["d"] ** 2 == pytest.approx(vv) and r["d"] >= r["floor"] - 1e-9
            assert r["prior_m"] == pytest.approx(w * b["prior_m"] + (1 - w) * a["prior_m"])
            assert r["pct"] == pytest.approx(__import__("scipy.stats", fromlist=["norm"]).norm.cdf((r["m"] - r["prior_m"]) / r["prior_sd"]))
        lo, hi = E2.forecast80(res, p, m)
        noise = w * l["methods"][m]["noise_fc"] + (1 - w) * e["methods"][m]["noise_fc"]
        half = E2.Z80 * np.sqrt(res["methods"][m]["now"]["d"] ** 2 + noise / 100)
        assert (hi - lo) / 2 == pytest.approx(half)
    assert res["primary"] == e["primary"] == l["primary"]


def test_blend_equals_the_pure_parts_outside_the_transition_zone():
    p = blend_params()
    df = toy_account(n=350, tech_n=300)
    res = E2.evaluate("jade", 7, p, df=df, upto=150)
    e = E2._evaluate_one("jade", 7, E2._view(p, "early"), df=df, upto=150)
    assert res["methods"]["3b"]["now"]["m"] == e["methods"]["3b"]["now"]["m"] and res["methods"]["2"]["rec"]["d"] == e["methods"]["2"]["rec"]["d"]
    res2 = E2.evaluate("jade", 7, p, df=df)
    l = E2._evaluate_one("jade", 7, E2._view(p, "late"), df=df)
    assert res2["methods"]["3b"]["rec"]["m"] == l["methods"]["3b"]["rec"]["m"]
    assert E2._view(p, "late")["rooms"]["jade"] is p["rooms"]["jade"] and E2._view(p, "early")["rooms"]["jade"] is p["blend"]["early"]


def test_other_room_and_files_without_blend_are_untouched():
    p = blend_params()
    p["rooms"]["throne"] = copy.deepcopy(p["rooms"]["jade"])
    df = toy_account(n=250, tech_n=0)
    r = E2.evaluate("throne", 3, p, df=df)
    assert "segment" not in r
    q = toy_params()
    r2 = E2.evaluate("jade", 3, q, df=toy_account(n=250, tech_n=250))
    assert "segment" not in r2
    assert r2["methods"]["2"]["now"]["m"] == E2._evaluate_one("jade", 3, q, df=toy_account(n=250, tech_n=250))["methods"]["2"]["now"]["m"]


def test_report_states_the_segment_and_lists_the_parameters_used():
    p = blend_params()
    for n, kind in ((150, "第二版"), (250, "过渡"), (320, "第三版")):
        res = E2.evaluate("jade", 7, p, df=toy_account(n=n, tech_n=min(n, 300)))
        txt = E2.fmt_report(res, p)
        assert "参数段：玉之间按窗口取参数" in txt and (f"整个评价用{kind}" in txt if kind != "过渡" else "两版线性过渡：w = (N − 200) ÷ 100 = 0.50" in txt)
        assert ("【第二版的参数】" in txt) == (kind != "第三版") and ("【第三版的参数】" in txt) == (kind != "第二版")
        assert ("params_v2.json" in txt) == (kind != "第三版") and ("params_v3.json" in txt) == (kind != "第二版")
    flat = E2.fmt_report(E2.evaluate("jade", 7, toy_params(), df=toy_account(n=250, tech_n=250)), toy_params())
    assert "参数段" not in flat and "【第二版的参数】" not in flat


# ---------------------------------------------------------------------------------------------------------------
# 斜率表的 200–300 档、getset 随截断点变
# ---------------------------------------------------------------------------------------------------------------
def test_jade_grid_has_the_200_300_bin_and_getset_n_gets_the_cutpoint():
    assert (200, 300, 25) in SL.GRIDS["jade"] and SL.GRIDS["jade"][3] == (200, 300, 25)
    assert [x for x in range(200, 301, 25)] == [200, 225, 250, 275, 300]
    df, _ = synth_games(n_acc=400, N=100, n2_mean=300.0, n2_min=250, seed=5)
    G = Games(df)
    cum = SE.Cum(G)
    seen = []
    base = dict(par=toy_par(tau2=15.0, mu=np.array([20.0])), s2=10000.0, sl=dict(a0=10000.0, b=0.0, L0=0.0), tp=toy_tp())

    def getset(f, N):
        seen.append(N)
        return base
    co = SL.collect(G, cum, getset, [(200, 300, 25)], tech=False, getset_n=True)
    assert sorted(set(seen)) == [200, 225, 250, 275, 300] and set(np.unique(co["N"])) == {200, 225, 250, 275, 300}


# ---------------------------------------------------------------------------------------------------------------
# 人群平均路径按档（任务 2）
# ---------------------------------------------------------------------------------------------------------------
def test_bracket_of_picks_the_largest_bracket_not_above_n():
    assert [BR.bracket_of(n) for n in (30, 50, 99, 100, 199, 200, 499, 500, 999, 1000, 1999, 2000, 5000)] == [None, 50, 50, 100, 100, 200, 200, 500, 500, 1000, 1000, 2000, 2000]


def test_survivor_path_uses_only_accounts_with_enough_games_in_the_training_fold():
    df, _ = synth_games(n_acc=3000, N=100, tau2=15.0, n2_mean=200.0, n2_min=20, seed=8)
    G = Games(df)
    cum = SE.Cum(G)
    vals, n_acc = BR.survivor_path(G, cum, 200, 1)
    assert len(vals) == 2 and n_acc == int(((G.G >= 200) & (G.fold == 1)).sum())
    c, o = cum.block(np.flatnonzero((G.G >= 200) & (G.fold == 1)), 0, 100)
    assert vals[0] == pytest.approx(float(o[c >= 95].mean()))
    v50, _ = BR.survivor_path(G, cum, 50, 0)
    assert len(v50) == 1
    paths = BR.Paths(G, cum)
    st = dict(par=toy_par(mu=np.array([1.0, 2.0, 3.0, 4.0])), s2=1.0, sl={}, tp=toy_tp())
    out = paths.get(st, 0, 250)                                         # T = 200：路径前两项换成折 1 里至少打满 200 个半庄的账号的
    assert np.allclose(out["par"].mu[:2], paths.path(200, 1)[0]) and np.allclose(out["par"].mu[2:], [3.0, 4.0])
    assert paths.get(st, 0, 30) is st                                  # 不到 50 个半庄：不改
    assert list(st["par"].mu) == [1.0, 2.0, 3.0, 4.0]                  # 原参数集不被改动
