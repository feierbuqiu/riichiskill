"""IND-1：评价命令的库（evaluate）、换算（convert）、结构曲线（curves）、跨房间（crossroom）的单元测试。合成数据与手写参数，不读任何真实数据、不出现真实账号编号。"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from riichiskill.ms.ind import convert as CV
from riichiskill.ms.ind import crossroom as CR
from riichiskill.ms.ind import curves as CU
from riichiskill.ms.ind import evaluate as EV
from riichiskill.ms.ind import model as M


# ---------------------------------------------------------------------------------------------------------------
# 手写参数：房间 jade，视野 h100，记录类与技术分类各两档窗口（100、200），两折各一套（值略不同，好验证“折”选对了）
# ---------------------------------------------------------------------------------------------------------------
def _rec(N, shift=0.0):
    s = dict(n=1000 + N, mu_o=-1.0 + shift, mu_xr=-2.0 + shift, mu_xc=-1.5 + shift, sr2=16000.0, sc2=10000.0, tau2_r=12.0 + N / 100, tau2_c=14.0 + N / 100, V_r=1.0, V_c=2.0, S_r=20.0, S_c=22.0,
             omega2=dict(r=3.0, c=2.0))
    return s


def _tech(N, shift=0.0):
    s = _rec(N, shift)
    s["omega2"] = dict(r=3.0, c=2.0, **{"3a": 2.5, "3b": 2.5})
    s.update(st2=180.0, sig_tc=60.0, rho_tc=0.045, S_tt=14.0 - N / 100, c_t=9.0, V_tech=5.0, b=0.65, tau2_res=7.0, V_comb_reg=6.0, Vinf_t=10.0, off0=0.5, off1=-0.4)
    return s


def make_params():
    def block(f, kind, N):
        shift = {0: 0.0, 1: 0.7, "all": 0.35}[f]
        return (_rec if kind == "rec" else _tech)(N, shift)
    fits = {"h100": {}, "all": {}}
    for hz in fits:
        for kind in ("rec", "tech"):
            fits[hz][kind] = {str(N): dict(n=1000 + N, fold0=block(0, kind, N), fold1=block(1, kind, N), all=block("all", kind, N)) for N in (100, 200)}
    return dict(version="test", created="2026-01-01 00:00:00", rooms=dict(jade=dict(weights=[125, 60, -5, -195], grid_N=[100, 200], fits=fits)),
                conversion=dict(pooled=dict(beta=1.1, beta_se=0.05, alpha=0.4, alpha_se=0.2, source="测试")),
                population_quantiles=dict(jade=[dict(N=200, method="2 只用修正后记录", n_acc=500, mean_pred=-1.0, sd_th=1.0, q01="", q05=-3.0, q10=-2.5, q25=-1.8, q50=-1.0, q75=-0.2, q90=0.5, q95=1.0, q99="")]),
                calibration=dict(jade=dict(h100={"200": {"c": dict(n_acc=3000, cov80=0.801, cov80_lo=0.79, cov80_hi=0.81, cov95=0.95, z_sd=1.0, omega2=2.0)}})))


def make_account(n=150, seed=3, tech_n=None, grp=1, nan_L=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 100.0, n)
    L = rng.normal(0.0, 70.0, n)
    L[:nan_L] = np.nan
    tech = np.full(n, np.nan)
    k = n if tech_n is None else tech_n
    tech[:k] = rng.normal(2.0, 13.0, k)
    return pl.DataFrame(dict(pos=np.arange(n, dtype=np.int32), y=y, L=L, tech=tech, grp=np.full(n, grp if k > 0 else -1, np.int8)))


# ---------------------------------------------------------------------------------------------------------------
def test_get_set_interpolation_and_extrapolation():
    p = make_params()
    a = EV.get_set(p, "jade", "h100", "rec", 100, 0)
    assert a["tau2_c"] == pytest.approx(15.0) and not a["extrapolated"]
    b = EV.get_set(p, "jade", "h100", "rec", 200, 0)
    mid = EV.get_set(p, "jade", "h100", "rec", float(np.sqrt(100 * 200)), 0)        # 对数中点：两档的平均
    assert mid["tau2_c"] == pytest.approx(0.5 * (a["tau2_c"] + b["tau2_c"]))
    assert mid["omega2"]["c"] == pytest.approx(2.0)
    assert mid["w_hi"] == pytest.approx(0.5) and (mid["N_lo"], mid["N_hi"]) == (100, 200)
    far = EV.get_set(p, "jade", "h100", "rec", 450, 1)
    assert far["extrapolated"] and far["tau2_c"] == pytest.approx(16.0) and far["mu_o"] == pytest.approx(-0.3)    # 折 1 的 μo = −1 + 0.7
    low = EV.get_set(p, "jade", "h100", "rec", 30, 0)
    assert low["tau2_c"] == pytest.approx(15.0) and not low["extrapolated"]
    assert EV.get_set(p, "jade", "h100", "rec", 150, None)["mu_o"] == pytest.approx(-0.65)    # 折号不是 0/1：用合并的一套


def test_tech_prefix():
    h = np.r_[np.ones(200, bool), np.zeros(100, bool)]
    assert EV.tech_prefix(h) == 200                       # 第 201 个起没有技术分：前缀停在最后一个有技术分的半庄
    assert EV.tech_prefix(np.zeros(50, bool)) == 0
    assert EV.tech_prefix(np.ones(10, bool)) == 0         # 不足 20 个
    g = np.ones(100, bool)
    g[::8] = False                                        # 每 8 个缺 1 个（12.5% 缺口）：任何前缀都不到 0.9 倍线
    assert EV.tech_prefix(g) == 0
    k = np.ones(100, bool)
    k[50:60] = False                                      # 中间缺 10 个：前 100 个里有 90 个（刚好 0.9 倍线以上），且第 100 个有技术分
    assert EV.tech_prefix(k) >= 99


def test_evaluate_matches_closed_form_and_fold():
    p = make_params()
    df = make_account(150)
    res = EV.evaluate("jade", 12345, p, df=df, fold=0)
    assert res["fold"] == 0 and res["n_games"] == 150 and res["n_valid"] == 150
    y = df["y"].to_numpy()
    c = y - df["L"].to_numpy()
    pr = EV.get_set(p, "jade", "h100", "rec", 150, 0)
    kap = pr["tau2_c"] / (pr["tau2_c"] + pr["sc2"] / 150)
    th = kap * (c.mean() - pr["mu_xc"])
    m = res["methods"]["c"]
    assert m["theta"] == pytest.approx(th) and m["m"] == pytest.approx(pr["mu_o"] + th)
    assert m["d"] == pytest.approx(np.sqrt(pr["tau2_c"] * (1 - kap)))
    assert m["d_eff"] == pytest.approx(np.sqrt(m["d"] ** 2 + pr["omega2"]["c"]))
    assert m["ci80"][1] - m["m"] == pytest.approx(EV.Z80 * m["d_eff"]) and m["m"] - m["ci95"][0] == pytest.approx(EV.Z95 * m["d_eff"])
    assert m["sig_pop"] == pytest.approx(np.sqrt(pr["tau2_c"] + pr["omega2"]["c"]))
    assert m["pct"] == pytest.approx(norm.cdf(th / m["sig_pop"]))
    assert m["pct_ci80"][0] < m["pct"] < m["pct_ci80"][1] and m["pct_ci95"][0] < m["pct_ci80"][0]
    assert m["R"] == pytest.approx(kap)                      # 做法 2：R = 1 − d²/τ² = κ
    # 做法 1：用原始记录平均与原始账号内方差
    r = res["methods"]["r"]
    kap1 = pr["tau2_r"] / (pr["tau2_r"] + pr["sr2"] / 150)
    assert r["theta"] == pytest.approx(kap1 * (y.mean() - pr["mu_xr"]))
    # 做法 3：窗口 = 技术分覆盖的最长前缀 = 150；窗口落在 100 与 200 之间，参数内插
    t = res["methods"]["3b"]
    pt = EV.get_set(p, "jade", "h100", "tech", 150, 0)
    par = dict(S_tt=pt["S_tt"], c_t=pt["c_t"], tau2=pt["tau2_c"], s2=pt["sc2"], sig_tc=pt["sig_tc"])
    A_t, A_x, d2 = M.m3_weights(par, np.array([150.0]), corr=True)
    tt = df["tech"].to_numpy().mean() - pt["off1"]           # 分组 1
    assert t["theta"] == pytest.approx(A_t[0] * tt + A_x[0] * (c.mean() - pt["mu_xc"])) and t["d"] == pytest.approx(np.sqrt(d2[0]))
    assert res["primary"] == min(res["methods"], key=lambda k: res["methods"][k]["d_eff"])
    assert "fc80" in t and t["fc80"][1] - t["fc80"][0] > t["ci80"][1] - t["ci80"][0]       # 预测接下来 100 个半庄的区间含那 100 个半庄的牌运，比实力区间宽
    # 折 1 的参数不同 → 结果不同
    res1 = EV.evaluate("jade", 12345, p, df=df, fold=1)
    assert res1["methods"]["c"]["mu_o"] == pytest.approx(pr["mu_o"] + 0.7)
    # 玉之间：换算
    assert res["conversion"]["beta"] == pytest.approx(1.1)


def test_evaluate_without_tech_and_upto_and_realized():
    p = make_params()
    df = make_account(150, tech_n=0, grp=0)
    res = EV.evaluate("jade", 7, p, df=df, fold=0)
    assert set(res["methods"]) == {"r", "c"}
    res2 = EV.evaluate("jade", 7, p, df=make_account(150), upto=100, fold=0)
    assert res2["n_games"] == 100 and res2["upto"] == 100 and res2["realized"]["n"] == 50
    assert "3b" in res2["methods"] and res2["methods"]["3b"]["window"] == 100
    with pytest.raises(ValueError):
        EV.evaluate("jade", 7, p, df=make_account(60, nan_L=50), fold=0)       # 有修正项的半庄只有 10 个
    with pytest.raises(ValueError):
        EV.evaluate("jade", 7, p, df=pl.DataFrame(dict(pos=[], y=[], L=[], tech=[], grp=[])), fold=0)      # 账号不在表里


def test_conf_pair_is_antisymmetric_and_report_text():
    p = make_params()
    a = EV.evaluate("jade", 1, p, df=make_account(150, seed=1), fold=0)
    b = EV.evaluate("jade", 2, p, df=make_account(180, seed=2), fold=1)
    assert EV.conf_pair(a, b) + EV.conf_pair(b, a) == pytest.approx(1.0)
    txt = EV.fmt_report(a, p, vs=[b], vs_names=["乙"], name="账号 甲")
    for s in ("账号 甲", "主结果", "80% 区间", "95% 区间", "人群百分位", "真实终局成绩口径", "同类检验", "本次评价用到的参数", "σtc", "τ²剩", "换算", "对 乙"):
        assert s in txt
    assert "账号 1 " not in txt                                  # 用了称呼就不出现编号
    mat = EV.fmt_matrix([a, b], names=["甲", "乙"])
    assert "| 甲 | — |" in mat and "| 乙 |" in mat


def test_calib_line_picks_nearest_window():
    p = make_params()
    assert "窗口 200" in EV.calib_line(p, "jade", "h100", 150, "c")
    assert EV.calib_line(p, "jade", "all", 150, "c") == ""


# ---------------------------------------------------------------------------------------------------------------
def test_curves_inverse_relations():
    for gap in (0.6, 0.674, 1.349):
        for conf in (0.8, 0.9, 0.95):
            Rc = CU.R_needed(conf, gap, "correct")
            assert CU.p_correct(Rc, gap) == pytest.approx(conf, abs=1e-9)
            Rr = CU.R_needed(conf, gap, "reported")
            assert CU.p_reported(Rr, gap) == pytest.approx(conf, abs=1e-9)
    assert CU.percentile_width(0.0) == pytest.approx(0.0)
    assert CU.percentile_width(1.0) == pytest.approx(0.8, abs=1e-6)        # 后验标准差 = 人群标准差：80% 区间 ±1.2816 个 τ，宽 2Φ(1.2816) − 1 = 80%
    assert CU.percentile_width(10.0) == pytest.approx(1.0, abs=1e-6)


def _p200():
    return dict(fc=dict(tau2=13.0), fr=dict(V=1.4), ft=dict(c_t=8.4, S_tt=11.9), pw=dict(sc2=10400.0, sr2=16800.0, st2=180.0, stc=60.0))


def test_ref_curves_monotone_and_games_needed():
    cur = CU.RefCurves(_p200())
    Ns = np.array([20, 50, 100, 200, 500, 1000, 5000])
    for m in ("c", "r", "t", "3b"):
        R = cur.R(m, Ns)
        assert np.all(np.diff(R) >= -1e-12) and np.all((R >= 0) & (R < 1))
    n = CU.games_needed(cur, "c", 0.5)
    assert cur.R("c", n) == pytest.approx(0.5, abs=1e-3)
    assert CU.games_needed(cur, "3b", 0.5) < n                              # 加上技术分用得更少
    assert CU.games_needed(cur, "t", 0.999) == float("inf")                 # 技术分单用有信息上限
    assert np.allclose(cur.d("c", 200), np.sqrt(13.0 * (1 - cur.R("c", 200))))


# ---------------------------------------------------------------------------------------------------------------
def test_iv_recovers_slope_and_intercept():
    rng = np.random.default_rng(11)
    n = 40000
    theta = rng.normal(0, 5.0, n)                          # 每个账号的期望截断成绩（人群里的差距）
    beta, alpha = 1.12, 0.4
    nT = rng.integers(20, 200, n)
    Traw = -2.0 + theta + rng.normal(0, 60, n) / np.sqrt(nT)
    Fraw = alpha + beta * (-2.0 + theta) + rng.normal(0, 70, n) / np.sqrt(nT)
    z = theta + rng.normal(0, 3.0, n)                      # 工具：另一批半庄的修正后平均
    w = 1.0 / (30.0 + 10000.0 / nT)
    fit = CV.iv_fit(z, Fraw, Traw, Fraw, Traw, w)
    assert fit["beta"] == pytest.approx(beta, abs=0.06)
    # 截距 = F̄ 平均 − β × T̄ 平均（原始成绩）：真值 α + (β − β) × … = α（Traw 平均 −2，Fraw 平均 α − 2β）→ 平均意义下回到 α
    assert fit["alpha"] == pytest.approx(alpha, abs=0.15)
    assert 0.1 < CV.first_stage(z, Traw, w) < 0.9
    bt = CV.iv_boot(z[:4000], Fraw[:4000], Traw[:4000], Fraw[:4000], Traw[:4000], w[:4000], boot=50)
    assert bt["beta_lo"] < bt["beta"] < bt["beta_hi"] and bt["beta_se"] > 0


# ---------------------------------------------------------------------------------------------------------------
def test_crossroom_map_and_relation_fit():
    rel = dict(intercept=-12.5, beta=0.94, tau2_true=24.0, share=0.5)
    m, d = CR.map_to_throne(2.0, rel)
    assert m == pytest.approx(-12.5 + 0.94 * 2.0) and d == pytest.approx(np.sqrt(12.0))
    rng = np.random.default_rng(5)
    n = 3000
    acc = np.arange(n)
    grp = rng.integers(0, 2, n)
    xs = rng.normal(0, 3.5, n) + np.where(grp == 1, 0.4, -0.2)
    win = np.full(n, 200.0)
    js = dict(acc=acc, grp=grp, n_s=win.copy(), win=win, single=xs)
    G = rng.integers(200, 2000, n).astype(float)
    true_beta, sd_gap, sd_noise = 0.9, 5.0, 110.0
    gm = CR.group_means(js)
    xc = xs - np.array([gm[int(g)] for g in grp])
    y = -12.0 + true_beta * xc + rng.normal(0, sd_gap, n) + rng.normal(0, sd_noise, n) / np.sqrt(G)
    # 账号内的和与平方和：每局噪声标准差 sd_noise，所以 Σ(c−均值)² = (G−1) σ²
    th = dict(acc=acc, G=G, ybar=y, n_c=G.copy(), s_c=G * y, ss_c=G * y ** 2 + (G - 1) * sd_noise ** 2, has_tech=np.ones(n, bool))
    rel2 = CR.fit_relation(js, th, gm)
    assert rel2["n_acc"] == n and rel2["beta"] == pytest.approx(true_beta, abs=0.08) and rel2["intercept"] == pytest.approx(-12.0, abs=0.4)
    assert gm[0] == pytest.approx(js["single"][grp == 0].mean())
    # 账号内方差还原；真实差距的方差与被解释的比例与构造值一致
    assert rel2["s2_within"] == pytest.approx(sd_noise ** 2, rel=1e-9)
    v_pred = true_beta ** 2 * float(np.var(xc))
    assert rel2["tau2_true"] == pytest.approx(v_pred + sd_gap ** 2, rel=0.08)
    assert rel2["share"] == pytest.approx(v_pred / (v_pred + sd_gap ** 2), abs=0.05)
    assert rel2["excluded"] == 0
    # 排除若干账号：账号数与组均值都不含它们（交叉拟合：指定账号自己的数据不进它用的关系）
    ex = np.array([0, 1, 2, 5, 17])
    gm_ex = CR.group_means(js, exclude=ex)
    keep = ~np.isin(acc, ex)
    assert gm_ex[0] == pytest.approx(js["single"][keep & (grp == 0)].mean()) and gm_ex[1] == pytest.approx(js["single"][keep & (grp == 1)].mean())
    rel3 = CR.fit_relation(js, th, exclude=ex)
    assert rel3["n_acc"] == n - len(ex) and rel3["excluded"] == len(ex)
    assert rel3["group_means"][0] == pytest.approx(gm_ex[0])
    assert rel3["beta"] == pytest.approx(rel2["beta"], abs=0.02)
