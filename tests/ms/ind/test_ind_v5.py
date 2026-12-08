"""IND-2（c_axis、c_post、c_convert、完整记录评价入口）的测试：只用合成账号，不读任何真实数据，不出现任何账号编号。
核对项：块的时间统计与逐半庄暴力求和一致（半庄序号轴与日历轴）；半庄序号轴上的协方差、似然、后验与 IND-1 的 struct / struct_fit / struct_eval 逐位一致；
换算（抽样记录 → 完整记录）的长度、μ 序号、f 的规则；完整记录评价入口与 IND-1 的结果在不换算时一致。
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from riichiskill.ms.ind import c_axis as CA
from riichiskill.ms.ind import c_convert as CV
from riichiskill.ms.ind import c_post as CPO
from riichiskill.ms.ind import struct as S
from riichiskill.ms.ind import struct_eval as SE
from riichiskill.ms.ind import struct_fit as SF


def synth_dates(n_acc: int = 60, seed: int = 0, gmin: int = 130, gmax: int = 420):
    """合成账号：每个账号 gmin..gmax 个半庄，日期不减；成绩 y 与修正项 L 随机（L 全部非空）。"""
    rng = np.random.default_rng(seed)
    Gs = rng.integers(gmin, gmax, n_acc)
    acc = np.repeat(np.arange(n_acc) + 7000, Gs)
    start = np.r_[0, np.cumsum(Gs)[:-1]]
    pos = np.arange(len(acc)) - np.repeat(start, Gs)
    gaps = rng.choice([0, 0, 0, 1, 1, 2, 5, 11], len(acc))
    gaps[start] = 0
    date = np.cumsum(gaps) - np.repeat(np.cumsum(gaps)[start], Gs) + 18000
    y = rng.normal(0, 100, len(acc))
    L = rng.normal(0, 30, len(acc))
    df = pl.DataFrame(dict(acc=acc.astype(np.int32), pos=pos.astype(np.int32), G=np.repeat(Gs, Gs).astype(np.int32), date=date.astype(np.int32), y=y.astype(np.float32), L=L.astype(np.float32),
                           tech=np.full(len(acc), np.nan, np.float32), grp=np.full(len(acc), -1, np.int8)))
    return df


@pytest.fixture(scope="module")
def gd():
    return CA.GamesD(synth_dates())


@pytest.mark.parametrize("ax", ["g", "d"])
@pytest.mark.parametrize("length", [3.0, 40.0, 600.0])
def test_block_stats_bruteforce(gd, ax, length):
    bk = CA.make_blocks(gd)
    t = gd.axis(ax)
    L = 1.0 / length
    A, B, W, Sx, Tx = CA.ou_block_stats(t, bk["lo"], bk["hi"], L)
    for b in np.random.default_rng(1).choice(bk["nb"], 12, replace=False):
        tt = t[bk["lo"][b]:bk["hi"][b]]
        K = np.exp(-L * np.abs(tt[:, None] - tt[None, :]))
        assert abs(W[b] - K.sum()) < 1e-8 * K.sum()
        assert abs(A[b] - np.exp(-L * (tt[-1] - tt)).sum()) < 1e-9 * len(tt)
        assert abs(B[b] - np.exp(-L * (tt - tt[0])).sum()) < 1e-9 * len(tt)
        assert Sx[b] == tt[0] and Tx[b] == tt[-1]


@pytest.mark.parametrize("ax", ["g", "d"])
def test_cov_matches_bruteforce_two_blocks(gd, ax):
    """相邻两块、隔一块的块平均协方差 = 逐半庄协方差矩阵的块平均。"""
    bk = CA.make_blocks(gd)
    form = CA.Form("t", ou=(ax,), dec=(ax,))
    par = dict(tau2=7.0, w0=12.0, lu0=35.0, x0=20.0, ld0=90.0, f=0.0)
    sc = CA.StatsCache(gd, bk)
    ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D = CA.stat_arrays(sc, form, par)
    a = 3
    b0, b1 = bk["ptr"][a], bk["ptr"][a + 1]
    J = int(b1 - b0)
    Sg = np.zeros((J, J))
    CA.fill_cov(Sg, int(b0), J, par["tau2"], ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, np.ascontiguousarray(bk["n"]))
    t = gd.axis(ax)
    rows = np.concatenate([np.arange(bk["lo"][b], bk["hi"][b]) for b in range(b0, b1)])
    tt = t[rows]
    Kb = par["tau2"] + par["w0"] * np.exp(-np.abs(tt[:, None] - tt[None, :]) / par["lu0"]) + par["x0"] * np.exp(-(tt[:, None] + tt[None, :]) / par["ld0"])
    off = np.r_[0, np.cumsum(bk["hi"][b0:b1] - bk["lo"][b0:b1])]
    ref = np.zeros((J, J))
    for i in range(J):
        for j in range(J):
            ref[i, j] = Kb[off[i]:off[i + 1], off[j]:off[j + 1]].mean()
    assert np.allclose(Sg, ref, rtol=1e-9, atol=1e-9)


def test_games_axis_equals_ind1_kernel_and_nll(gd):
    """半庄序号轴：协方差、−2logL 与 IND-1 的 kernel_c、struct_fit.Lik 一致（IND-1 的块噪声分母是块长）。"""
    par1 = S.Par(tau2=9.0, w1=11.0, l1=45.0, w2=1e-4, l2=3000.0, xi2=25.0, l0=140.0, f=0.01, mu=np.zeros(1))
    Pn = SF.build_panel(gd)
    s2 = SF.s2_within(Pn)
    v_ref = SF.Lik(Pn, s2).nll(par1.vec())
    form = CA.Form("t", ou=("g", "g"), dec=("g",))
    par = dict(tau2=9.0, w0=11.0, lu0=45.0, w1=1e-4, lu1=3000.0, x0=25.0, ld0=140.0, f=0.01)
    bk = CA.make_blocks(gd)
    assert abs(CA.s2_pooled(bk) - s2) < 1e-9 * s2
    v = CA.Lik(gd, bk, form, s2).nll(par)
    assert abs(v - v_ref) < 1e-6 * abs(v_ref) and abs(v - v_ref) < 1e-4


def test_posterior_games_axis_equals_ind1(gd):
    """半庄序号轴：批量后验（now、rec 的均值与标准差）与 SE.posterior_batch 一致。"""
    par1 = S.Par(tau2=9.0, w1=11.0, l1=45.0, w2=1e-4, l2=3000.0, xi2=25.0, l0=140.0, f=0.01, mu=np.array([-3.0, 0.5, 1.0, 0.2]))
    form = CA.Form("t", ou=("g", "g"), dec=("g",))
    par = dict(tau2=9.0, w0=11.0, lu0=45.0, w1=1e-4, lu1=3000.0, x0=25.0, ld0=140.0, f=0.01)
    cum = SE.Cum(gd)
    N = 100
    idx = np.flatnonzero(gd.G >= N + 25)[:20]
    s, n, cnt, mean = SE.blocks_for(cum, idx, N)
    s2 = np.full(len(idx), 10000.0)
    o1 = SE.posterior_batch(par1, s, n, mean, cnt, s2, dict(now=(N, 100), rec=("rec",)))
    bt = CPO.Batch(gd, cum, idx, N)
    o2 = CPO.posterior(bt, form, par, par1.mu, s2)
    for t in ("now", "rec"):
        assert np.allclose(o1[t]["m"], o2[t]["m"], atol=1e-8)
        assert np.allclose(o1[t]["d"], o2[t]["d"], atol=1e-8)
        assert np.allclose(o1[t]["prior_sd"], o2[t]["prior_sd"], atol=1e-8)


def test_calendar_axis_posterior_is_finite_and_above_floor(gd):
    form = CA.Form("t", ou=("d",), dec=("d",))
    par = dict(tau2=9.0, w0=11.0, lu0=120.0, x0=25.0, ld0=400.0, f=0.01)
    cum = SE.Cum(gd)
    N = 100
    idx = np.flatnonzero(gd.G >= N + 25)[:25]
    bt = CPO.Batch(gd, cum, idx, N)
    o = CPO.posterior(bt, form, par, np.zeros(3), np.full(len(idx), 10000.0))
    assert np.isfinite(o["now"]["m"]).all() and (o["now"]["d"] >= o["floor"] - 1e-9).all()


def test_mu_blocks_scale():
    mu = np.array([0.0, 10.0, 20.0, 30.0])
    assert np.allclose(CPO.mu_blocks(mu, [0], [100]), [0.0])
    assert np.allclose(CPO.mu_blocks(mu, [100], [100]), [10.0])
    assert np.allclose(CPO.mu_blocks(mu, [0, 400], [100, 100]), [0.0, 30.0])
    # 完整记录（scale = p）：前 100/p 个半庄用 μ[0]
    p = 0.125
    assert np.allclose(CPO.mu_blocks(mu, [0], [800], p), [0.0])
    assert np.allclose(CPO.mu_blocks(mu, [800], [800], p), [10.0])


def test_convert_rules():
    form = CA.Form("t", ou=("g", "d"), dec=("g",))
    st = dict(form=form, par=dict(tau2=9.0, w0=11.0, lu0=45.0, w1=3.0, lu1=200.0, x0=25.0, ld0=140.0, f=0.004, mu=np.zeros(3)), s2=10000.0, sl={}, scale=1.0)
    c = CV.convert_to_complete(st, 0.125)
    assert c["par"]["lu0"] == pytest.approx(45.0 * 8) and c["par"]["ld0"] == pytest.approx(140.0 * 8)
    assert c["par"]["lu1"] == 200.0                              # 日历轴上的长度不变
    assert c["par"]["tau2"] == 9.0 and c["par"]["w0"] == 11.0 and c["par"]["x0"] == 25.0
    assert c["par"]["f"] == pytest.approx(0.004 * 8)
    assert c["scale"] == pytest.approx(0.125)
    k = CV.convert_to_complete(st, 0.125, "keep")
    assert k["par"]["f"] == 0.004
    back = CV.convert_by_ratio(c, 1.0 / 8.0)
    assert back["par"]["lu0"] == pytest.approx(45.0) and back["scale"] == pytest.approx(1.0)


def test_thinned_ou_matches_converted_kernel():
    """完整记录上的 OU（长度 ℓc）每个半庄以概率 p 抽到：抽到的半庄序号轴上的平均相关 ≈ exp(−Δg/(p ℓc))（随机间隔使相差很小）。"""
    rng = np.random.default_rng(5)
    p, lc, T, R = 0.125, 400.0, 8000, 300
    lags = np.array([10, 40, 120])
    acc = np.zeros(len(lags))
    cnt = 0
    for _ in range(R):
        keep = rng.random(T) < p
        t = np.flatnonzero(keep).astype(float)
        g = np.arange(len(t))
        for k, lag in enumerate(lags):
            j = np.searchsorted(g, g[: len(g) - lag] + lag)
            acc[k] += np.exp(-np.abs(t[j] - t[: len(j)]) / lc).mean()
        cnt += 1
    got = acc / cnt
    ref = np.exp(-lags / (p * lc))
    assert np.allclose(got, ref, rtol=0.08)


# ---------------------------------------------------------------------------------------------------------------
# 第三步：完整记录的参数换算与评价入口（合成参数、合成记录；不读任何真实数据）
# ---------------------------------------------------------------------------------------------------------------
from riichiskill.ms.ind import c_complete as CC          # noqa: E402
from riichiskill.ms.ind import c_evaluate as CEV         # noqa: E402
from riichiskill.ms.ind import evaluate2 as E2           # noqa: E402


def synth_params():
    mu = [float(x) for x in np.linspace(-2.0, 2.0, 30)]
    tp = dict(lam_a=0.88, lam_1=0.58, sg2=2.1, nv2=0.001, lv=100.0, ft=0.07, lam_z=0.5, s2t=185.0, stc=72.0, nu=[[0.0] * 8, [1.0] * 8])
    sl = dict(a0=10500.0, b=-90.0, L0=-1.6, se_a0=8.0, se_b=5.0, s2_pooled=10490.0)
    late = dict(par=dict(tau2=8.0, w1=12.0, l1=40.0, w2=1e-4, l2=3000.0, xi2=28.0, l0=165.0, f=0.006, mu=mu), s2=10530.0, sl=sl, se=None, n_acc=1000, tp=tp)
    early = dict(par=dict(tau2=13.7, w1=18.0, l1=58.0, w2=1e-4, l2=3000.0, xi2=1e-4, l0=50.0, f=0.014, mu=mu), s2=10530.0, sl=sl, se=None, n_acc=1000, tp=tp)
    mk = lambda st: dict(name="玉之间", form_c="Z1w12l40", form_t="Tzw0", tech_cap=500, sets=dict(fold0=st, fold1=st, all=st), calibration={}, split_half={}, slow_drift_upper={})
    return dict(version="synth", file="synth.json", created="", note="",
                conversion=dict(pooled=dict(beta=1.12, beta_se=0.05, alpha=0.37, alpha_se=0.2, source="synth")), cross_room={},
                rooms=dict(jade=mk(late), throne=mk(late)),
                blend=dict(room="jade", lo=200, hi=300, early=mk(early), early_meta=dict(file="e", version="v2", created=""), late_meta=dict(file="l", version="v3", created="")))


def synth_record(n=900, seed=3, sd=100.0):
    rng = np.random.default_rng(seed)
    gaps = rng.choice([0, 0, 0, 1, 1, 2, 5], n)
    return np.cumsum(gaps) + 18000, rng.normal(0.0, sd, n)


def test_expand_path():
    mu = np.arange(30.0)
    e = CC.expand_path(mu, 0.125)
    assert len(e) == int(np.ceil(30 / 0.125)) + 1
    assert e[0] == 0 and e[7] == 0 and e[8] == 1 and e[-1] == 29
    assert np.allclose(CC.expand_path(mu, 1.0)[:30], mu)


def test_convert_params_rules():
    P = synth_params()
    c = CC.convert_params(P, 0.125, ratio=0.7)
    a, a0 = c["rooms"]["jade"]["sets"]["all"], P["rooms"]["jade"]["sets"]["all"]
    assert a["par"]["l1"] == pytest.approx(40.0 * 8) and a["par"]["l0"] == pytest.approx(165.0 * 8)
    assert a["par"]["tau2"] == a0["par"]["tau2"] and a["par"]["w1"] == a0["par"]["w1"] and a["par"]["f"] == a0["par"]["f"]
    assert a["tp"]["lv"] == pytest.approx(800.0) and a["tp"]["stc"] == a0["tp"]["stc"] and len(a["tp"]["nu"][0]) > 8
    assert a["s2"] == pytest.approx(0.7 * a0["s2"]) and a["sl"]["a0"] == pytest.approx(0.7 * a0["sl"]["a0"]) and a["sl"]["L0"] == a0["sl"]["L0"]
    assert c["blend"]["lo"] == pytest.approx(1600.0) and c["blend"]["hi"] == pytest.approx(2400.0)
    assert c["blend"]["early"]["sets"]["all"]["par"]["l1"] == pytest.approx(58.0 * 8)
    assert P["rooms"]["jade"]["sets"]["all"]["par"]["l1"] == 40.0                 # 不改原来的


def test_evaluate_record_identity_at_p1_and_default_unchanged():
    P = synth_params()
    dates, sc = synth_record(900)
    pc = dict(sets={"main": {"old": CC.convert_params(P, 1.0)}}, p={"main": 1.0})
    r1 = CEV.evaluate_record("jade", dates, sc, complete=True, params=pc)
    r0 = E2.evaluate("jade", 0, P, df=CEV.record_frame(dates, sc), use_all=True)
    for t in ("now", "rec"):
        assert r1["methods"]["2"][t]["m"] == pytest.approx(r0["methods"]["2"][t]["m"], abs=1e-6)
        assert r1["methods"]["2"][t]["d"] == pytest.approx(r0["methods"]["2"][t]["d"], abs=1e-6)
    r2 = E2.evaluate_record("jade", dates, sc, complete=False, params=P)           # 抽样记录用 IND-1 参数 = evaluate
    assert r2["methods"]["2"]["now"]["d"] == pytest.approx(r0["methods"]["2"]["now"]["d"], abs=1e-9)


def test_complete_record_is_more_informative_than_its_sample():
    """同一个人的 800 个完整半庄 vs 其中每 8 个抽 1 个（100 个）：换算后的完整记录的后验标准差不大于抽样记录的，且都不低于结构下限。"""
    P = synth_params()
    dates, sc = synth_record(800)
    pc = dict(sets={"main": {"old": CC.convert_params(P, 0.125)}}, p={"main": 0.125})
    rc = CEV.evaluate_record("jade", dates, sc, complete=True, params=pc)
    rs = CEV.evaluate_record("jade", dates[::8], sc[::8], complete=False, params=P)
    for t in ("now", "rec"):
        assert rc["methods"]["2"][t]["d"] <= rs["methods"]["2"][t]["d"] + 1e-9
        assert rc["methods"]["2"][t]["d"] >= rc["methods"]["2"][t]["floor"] - 1e-9


def test_evaluate_record_with_tech_and_day_component():
    P = synth_params()
    dates, sc = synth_record(600, seed=5)
    tech = np.random.default_rng(1).normal(0.0, 14.0, 600)
    pc = dict(sets={"main": {"old": CC.convert_params(P, 0.125)}}, p={"main": 0.125})
    r = CEV.evaluate_record("jade", dates, sc, tech, complete=True, params=pc, tech_group=0)
    assert "3b" in r["methods"] and r["primary"] == "3b" and r["methods"]["3b"]["now"]["d"] <= r["methods"]["2"]["now"]["d"] + 1e-9
    form = CA.form_by_name("Z1dg")
    dc = dict(form=form.spec(), par=dict(tau2=7.0, w0=80.0, lu0=1.5, x0=30.0, ld0=1300.0, f=0.0, mu=[0.0] * 30), s2=10500.0, sl=dict(a0=10500.0, b=0.0, L0=0.0), scale=0.125)
    pcd = dict(day_component={"main": {"old": dc}}, p={"main": 0.125}, file="synth")
    rd = CEV.evaluate_record("jade", dates, sc, complete=True, params=pcd, axis="games+day")
    m = rd["methods"]["2"]
    assert np.isfinite(m["now"]["m"]) and m["now"]["d"] >= m["now"]["floor"] - 1e-9 and m["rec"]["d"] >= m["rec"]["floor"] - 1e-9
    assert E2.conf_pair(rd, rd) == pytest.approx(0.5)
