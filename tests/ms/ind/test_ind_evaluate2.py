"""IND-1b：技术分后验与逐半庄的高斯条件分布一致、名义账号的后验标准差与逐账号计算一致、账号内方差随水平的估计、评价函数（做法 2 与 3b、两个对象、下限断言、预测区间、两两把握）。
全部是合成数据与手写参数，不读任何真实数据、不出现真实账号编号。"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from riichiskill.ms.ind import evaluate2 as E2
from riichiskill.ms.ind import struct as S
from riichiskill.ms.ind import struct_eval as SE
from riichiskill.ms.ind.struct_tech import TPar
from riichiskill.ms.ind.window import Games

from test_ind_struct import avg_mat, brute_kernel


def toy_par(**kw):
    d = dict(tau2=13.0, w1=15.0, l1=60.0, w2=1e-4, l2=3000.0, xi2=1e-4, l0=50.0, f=0.0, mu=np.zeros(1))
    d.update(kw)
    return S.Par(**d)


def toy_tp(**kw):
    d = dict(lam_a=0.8, lam_1=0.5, sg2=3.0, nv2=2.0, lv=40.0, ft=0.0, s2t=190.0, stc=70.0, nu=np.zeros((2, 4)))
    d.update(kw)
    return TPar(**d)


def test_tech_posterior_matches_game_level_gp():
    rng = np.random.default_rng(5)
    par, tp = toy_par(), toy_tp()
    G, Kf = 230, 100
    s, n = S.partition(G)
    J = len(s)
    T = G + Kf
    t = np.arange(1, T + 1, dtype=np.float64)
    d = np.abs(t[:, None] - t[None, :])
    Kc = brute_kernel(par, T)
    Kct = tp.lam_a * par.tau2 + tp.lam_1 * par.w1 * np.exp(-d / par.l1)
    Ktt = tp.lam_a ** 2 * par.tau2 + tp.sg2 + tp.lam_1 ** 2 * par.w1 * np.exp(-d / par.l1) + tp.nv2 * np.exp(-d / tp.lv)
    A = avg_mat(s, n, T)
    s2 = 11000.0
    Sig = np.block([[A @ Kc @ A.T + np.diag(s2 / n), A @ Kct @ A.T + np.diag(tp.stc / n)],
                    [(A @ Kct @ A.T + np.diag(tp.stc / n)).T, A @ Ktt @ A.T + np.diag(tp.s2t / n)]])
    cbar = rng.normal(0, 8, J)
    tbar = rng.normal(0, 5, J)
    out = SE.posterior_batch_t(par, tp, s, n, cbar[None], n.astype(float)[None], tbar[None], n.astype(float)[None], np.array([0]), np.array([s2]), dict(nxt=(G, Kf), rec=("rec",)))
    W = np.zeros(T)
    for a, b in zip(s, n):
        W[a:a + b] = 1.0
    tg = dict(nxt=np.r_[np.zeros(G), np.full(Kf, 1.0 / Kf)], rec=W / W.sum())
    y = np.r_[cbar, tbar]
    for name, w in tg.items():
        k = np.r_[A @ Kc @ w, A @ Kct @ w]
        v = w @ Kc @ w - k @ np.linalg.solve(Sig, k)
        m = k @ np.linalg.solve(Sig, y)
        assert abs(out[name]["m"][0] - m) < 1e-6 * max(1.0, abs(m))
        assert abs(out[name]["d"][0] - np.sqrt(v)) < 1e-6
    assert (out["nxt"]["d"] >= out["floor"] - 1e-9).all()


@pytest.mark.parametrize("method,cap", [("2", None), ("3b", 500), ("3b", 100)])
def test_nominal_equals_account_posterior(method, cap):
    par, tp = toy_par(f=0.02), toy_tp(ft=0.03)
    N, s2 = 800, 10500.0
    s, n = S.partition(N)
    cnt = n.astype(float)
    mean = np.zeros(len(s))
    tc = np.where(s + n <= (cap or 0), n, 0).astype(float)
    sl = dict(a0=s2, b=0.0, L0=0.0)
    po = E2.posterior_one(par, tp, sl, s2, s, n, cnt, mean, tc, np.where(tc > 0, 0.0, np.nan), 0, method == "3b", N)
    nom = E2.nominal(par, tp, s2, N, cap, method)
    for t in ("now", "rec"):
        assert abs(po["methods"][method][t]["d"] - nom[t][0]) < 1e-9
        assert abs(po["methods"][method][t]["prior_sd"] - nom[t][1]) < 1e-9
        assert nom[t][0] >= nom[t][2] - 1e-9


def test_3b_never_wider_than_2():
    par, tp = toy_par(), toy_tp()
    for N in (50, 200, 700, 2000):
        a = E2.nominal(par, tp, 10500.0, N, 500, "2")
        b = E2.nominal(par, tp, 10500.0, N, 500, "3b")
        assert b["now"][0] <= a["now"][0] + 1e-9 and b["rec"][0] <= a["rec"][0] + 1e-9


def test_floor_holds_for_long_records():
    par, tp = toy_par(w1=0.5, tau2=25.0), toy_tp()
    for N in (500, 2000, 3700, 6000):
        r = E2.nominal(par, tp, 12000.0, N, 1000, "3b")
        assert r["now"][0] >= r["now"][2] - 1e-9
        r = E2.nominal(par, tp, 12000.0, N, None, "2")
        assert r["rec"][0] >= r["rec"][2] - 1e-9
        assert abs(r["rec"][2] - np.sqrt(1.0 / (1.0 / 25.0 + N / 12000.0))) < 0.02 * r["rec"][2]


def synth_s2_level(n_acc=9000, G=100, tau2=15.0, a0=10000.0, b=-300.0, seed=2):
    rng = np.random.default_rng(seed)
    theta = rng.normal(0, np.sqrt(tau2), n_acc)
    sd = np.sqrt(np.maximum(a0 + b * theta, 100.0))
    acc = np.repeat(np.arange(n_acc) + 1, G)
    pos = np.tile(np.arange(G), n_acc)
    c = 20.0 + np.repeat(theta, G) + rng.normal(0, 1, n_acc * G) * np.repeat(sd, G)
    df = pl.DataFrame(dict(acc=acc.astype(np.int32), pos=pos.astype(np.int32), y=c.astype(np.float64), L=np.zeros(n_acc * G), tech=np.full(n_acc * G, np.nan), grp=np.full(n_acc * G, -1, np.int8)))
    return df


def test_s2_level_fit_recovers_slope():
    df = synth_s2_level()
    G = Games(df)
    sl = SE.fit_s2_level(G, np.arange(G.n_acc), pop_var=15.0, f=0.0)
    assert abs(sl["a0"] - 10000.0) < 150.0
    assert abs(sl["b"] - (-300.0)) < 4.0 * sl["se_b"] + 10.0
    assert sl["b"] < -150.0
    v = SE.s2_of(sl, np.array([-30.0, 0.0, 30.0]))
    assert (v >= 0.5 * sl["a0"] - 1e-9).all()


def toy_params(room="jade"):
    par, tp = toy_par(f=0.02, mu=np.array([-1.0, 0.0, 0.5])), toy_tp(ft=0.05, nu=np.array([[0.5, 0.6, 0.6, 0.6], [-0.4, -0.3, -0.3, -0.3]]))
    st = dict(par=par.as_dict(), s2=10500.0, sl=dict(a0=10500.0, b=-60.0, L0=-1.0), se=[None] * 8, n_acc=5000, tp=tp.as_dict())
    rm = dict(name="测试", form_c="F1", form_t="T2", tech_cap=500, sets={"fold0": st, "fold1": st, "all": st},
              calibration={"2": [dict(N_c=100, W=0, K=100, n_acc=900, N_mean=100.0, cov80=0.8, cov95=0.95, z_mean=0.0, z_sd=1.0)],
                           "3b": [dict(N_c=100, W=0, K=100, n_acc=900, N_mean=100.0, cov80=0.8, cov95=0.95, z_mean=0.0, z_sd=1.0)]},
              split_half=[dict(N=100, n_acc=900, cov80=0.8, cov95=0.95, z_mean=0.0, z_sd=1.0)], slow_drift_upper={"1000": 4.0, "3000": None})
    return dict(version="test", created="2026-01-01 00:00:00", rooms={room: rm}, conversion=dict(pooled=dict(beta=1.1, beta_se=0.05, alpha=0.4, alpha_se=0.2, source="测试")))


def toy_account(n=350, tech_n=300, seed=4, grp=1):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 100.0, n)
    L = rng.normal(0.0, 70.0, n)
    tech = np.full(n, np.nan)
    tech[:tech_n] = rng.normal(2.0, 13.0, tech_n)
    return pl.DataFrame(dict(pos=np.arange(n, dtype=np.int32), y=y, L=L, tech=tech, grp=np.full(n, grp if tech_n > 0 else -1, np.int8)))


def test_evaluate_two_methods_two_targets():
    p = toy_params()
    r = E2.evaluate("jade", 123456, p, fold=0, df=toy_account())
    assert r["primary"] == "3b" and set(r["methods"]) == {"2", "3b"}
    for m in ("2", "3b"):
        for t in ("now", "rec"):
            x = r["methods"][m][t]
            assert x["d"] >= x["floor"] - 1e-9
            assert x["ci80"][0] < x["m"] < x["ci80"][1] and x["ci95"][0] < x["ci80"][0] and x["ci80"][1] < x["ci95"][1]
            assert 0 < x["pct"] < 1 and 0 < x["pct_ci80"][0] < x["pct"] < x["pct_ci80"][1] < 1
            assert 0 <= x["R"] < 1
    assert r["methods"]["3b"]["now"]["d"] < r["methods"]["2"]["now"]["d"]
    lo, hi = E2.forecast80(r, p)
    assert lo < r["methods"]["3b"]["now"]["m"] < hi
    assert hi - lo > 2 * E2.Z80 * r["methods"]["3b"]["now"]["d"]
    txt = E2.fmt_report(r, p, name="测试")
    assert "真实终局成绩口径" in txt and "主结果" in txt and "现在的水平" in txt and "整段记录期间的平均水平" in txt


def test_evaluate_without_tech_uses_method_2():
    p = toy_params()
    r = E2.evaluate("jade", 7, p, fold=1, df=toy_account(tech_n=0))
    assert r["primary"] == "2" and set(r["methods"]) == {"2"}
    assert "没有可用的技术分" in E2.fmt_report(r, p, name="测试")
    # 技术分只在前 10 个半庄：没有一个块有九成覆盖 → 不用
    r = E2.evaluate("jade", 7, p, fold=1, df=toy_account(tech_n=10, n=200))
    assert r["primary"] == "2"


def test_pair_confidence_is_complementary():
    p = toy_params()
    a = E2.evaluate("jade", 1, p, fold=0, df=toy_account(seed=1))
    b = E2.evaluate("jade", 2, p, fold=0, df=toy_account(seed=2, tech_n=0))
    for t in ("now", "rec"):
        assert abs(E2.conf_pair(a, b, t) + E2.conf_pair(b, a, t) - 1.0) < 1e-12


def test_upto_gives_realized_and_uses_prefix_only():
    p = toy_params()
    df = toy_account(n=400, tech_n=400)
    r = E2.evaluate("jade", 5, p, fold=0, upto=250, df=df)
    assert r["n_games"] == 250 and "realized" in r and r["realized"]["n"] == 100
    r2 = E2.evaluate("jade", 5, p, fold=0, upto=250, df=df.with_columns(pl.when(pl.col("pos") >= 250).then(pl.col("y") + 1000.0).otherwise(pl.col("y")).alias("y")))
    for m in r["methods"]:
        assert abs(r["methods"][m]["now"]["m"] - r2["methods"][m]["now"]["m"]) < 1e-9       # 前缀之后的数据不影响评价
    assert abs(r["realized"]["mean"] - r2["realized"]["mean"]) > 100.0


def test_too_few_games_raises():
    p = toy_params()
    with pytest.raises(ValueError):
        E2.evaluate("jade", 9, p, fold=0, df=toy_account(n=15, tech_n=0))
