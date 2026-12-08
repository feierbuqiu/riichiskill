"""IND-1c 的测试：斜率检验的批量版（slope.py）、技术分对“账号开头的偏离 z”的载荷 λz（struct_tech.py）、位置不挪的留出块检验（holdout.py 与 ("w", 权重) 目标）、
跨房间关系（crossroom3.py）、默认参数文件（evaluate2.py）。全部是合成数据与手写参数，不读任何真实数据、不出现真实账号编号。"""
from __future__ import annotations

import json

import numpy as np
import pytest

from riichiskill.ms.ind import crossroom3 as CR3
from riichiskill.ms.ind import evaluate2 as E2
from riichiskill.ms.ind import holdout as HO
from riichiskill.ms.ind import slope as SL
from riichiskill.ms.ind import struct as S
from riichiskill.ms.ind import struct_eval as SE
from riichiskill.ms.ind import struct_tech as ST
from riichiskill.ms.ind.window import Games

from conftest import synth_games
from test_ind_evaluate2 import toy_account, toy_par, toy_params, toy_tp
from test_ind_struct import avg_mat, brute_kernel


# ---------------------------------------------------------------------------------------------------------------
# 技术分对账号开头的偏离 z 的载荷
# ---------------------------------------------------------------------------------------------------------------
def test_tpar_lam_z_defaults_and_roundtrip():
    d = toy_tp().as_dict()
    old = {k: v for k, v in d.items() if k != "lam_z"}           # 第二版的参数文件没有 lam_z
    tp0 = ST.TPar.from_dict(old)
    assert tp0.lam_z == 0.0 and tp0.lam_a == pytest.approx(0.8)
    tp1 = ST.TPar.from_dict(toy_tp(lam_z=0.45).as_dict())
    assert tp1.lam_z == pytest.approx(0.45)
    v = toy_tp(lam_z=-0.3).vec()
    assert len(v) == len(ST.TNAMES) == 7
    assert ST.TPar.from_vec(v, 190.0, 70.0, np.zeros((2, 4))).lam_z == pytest.approx(-0.3)
    assert ST.TPar.from_vec(v[:6], 190.0, 70.0, np.zeros((2, 4))).lam_z == 0.0       # 六个分量的旧向量


def z_brute_kernels(par, tp, T):
    """逐半庄（1..T）的成绩与技术分潜在水平协方差，含 z 项：z(t) = ζ exp(−t/ℓ0)，成绩载荷 1，技术分载荷 λz。"""
    t = np.arange(1, T + 1, dtype=np.float64)
    d = np.abs(t[:, None] - t[None, :])
    Z = par.xi2 * np.exp(-(t[:, None] + t[None, :]) / par.l0)
    Kc = brute_kernel(par, T)
    Kct = tp.lam_a * par.tau2 + tp.lam_1 * par.w1 * np.exp(-d / par.l1) + tp.lam_z * Z
    Ktt = tp.lam_a ** 2 * par.tau2 + tp.sg2 + tp.lam_1 ** 2 * par.w1 * np.exp(-d / par.l1) + tp.nv2 * np.exp(-d / tp.lv) + tp.lam_z ** 2 * Z
    return Kc, Kct, Ktt


@pytest.mark.parametrize("lam_z", [0.0, 0.5, -0.4])
def test_tech_kernels_with_z_match_bruteforce_and_are_psd(lam_z):
    par, tp = toy_par(xi2=14.0, l0=90.0), toy_tp(lam_z=lam_z)
    s, n = S.partition(330)
    T = 330
    A = avg_mat(s, n, T)
    Kc, Kct, Ktt = z_brute_kernels(par, tp, T)
    assert np.allclose(ST.kernel_ct(par, tp, s, n, s, n), A @ Kct @ A.T, atol=1e-9, rtol=1e-9)
    assert np.allclose(ST.kernel_tt(par, tp, s, n), A @ Ktt @ A.T, atol=1e-9, rtol=1e-9)
    joint = np.block([[Kc, Kct], [Kct.T, Ktt]])
    assert np.linalg.eigvalsh(joint).min() > -1e-6 * np.abs(joint).max()


def test_tech_posterior_with_z_matches_game_level_gp():
    rng = np.random.default_rng(6)
    par, tp = toy_par(xi2=14.0, l0=90.0, f=0.02), toy_tp(lam_z=0.5)
    G, Kf = 230, 100
    s, n = S.partition(G)
    J = len(s)
    T = G + Kf
    Kc, Kct, Ktt = z_brute_kernels(par, tp, T)
    A = avg_mat(s, n, T)
    s2 = 11000.0
    nz_c, nz_t = (1.0 + par.f) * s2 / n, (1.0 + tp.ft) * tp.s2t / n
    nz_ct = (1.0 + tp.ft) * tp.stc / n
    Sig = np.block([[A @ Kc @ A.T + np.diag(nz_c), A @ Kct @ A.T + np.diag(nz_ct)],
                    [(A @ Kct @ A.T + np.diag(nz_ct)).T, A @ Ktt @ A.T + np.diag(nz_t)]])
    cbar, tbar = rng.normal(0, 8, J), rng.normal(0, 5, J)
    out = SE.posterior_batch_t(par, tp, s, n, cbar[None], n.astype(float)[None], tbar[None], n.astype(float)[None], np.array([0]), np.array([s2]), dict(nxt=(G, Kf)))
    w = np.r_[np.zeros(G), np.full(Kf, 1.0 / Kf)]
    k = np.r_[A @ Kc @ w, A @ Kct @ w]
    mu = np.r_[S.mu_of(par.mu, s, n), tp.nu[0][np.minimum(s // 100, tp.nu.shape[1] - 1)]]
    y = np.r_[cbar, tbar]
    m = S.mu_of(par.mu, [G], [Kf])[0] + k @ np.linalg.solve(Sig, y - mu)
    v = w @ Kc @ w - k @ np.linalg.solve(Sig, k)
    assert abs(out["nxt"]["m"][0] - m) < 1e-6 * max(1.0, abs(m))
    assert abs(out["nxt"]["d"][0] - np.sqrt(v)) < 1e-6


# ---------------------------------------------------------------------------------------------------------------
# 留出块检验
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("J", [6, 9, 12, 33])
def test_held_masks_are_complementary(J):
    a, b = HO.held_mask(J, 0), HO.held_mask(J, 1)
    assert (a ^ b).all() and not (a & b).any()
    assert list(np.flatnonzero(HO.held_mask(9, 0))) == [1, 3, 4, 6, 8]
    assert list(np.flatnonzero(HO.held_mask(9, 1))) == [0, 2, 5, 7]


def test_weighted_target_equals_rec_when_weights_are_block_lengths():
    rng = np.random.default_rng(1)
    par = toy_par(xi2=10.0, l0=80.0, f=0.01, mu=np.array([-1.0, 0.0, 0.4]))
    s, n = S.partition(230)
    nb = 7
    cbar = rng.normal(0, 8, (nb, len(s)))
    cnt = np.tile(n.astype(float), (nb, 1))
    s2 = np.full(nb, 10500.0)
    o = SE.posterior_batch(par, s, n, cbar, cnt, s2, dict(a=("rec",), b=("w", n / n.sum())))
    assert np.allclose(o["a"]["m"], o["b"]["m"], atol=1e-10) and np.allclose(o["a"]["d"], o["b"]["d"], atol=1e-10)


def test_weighted_target_with_masked_blocks_matches_game_level_gp():
    """留出的块不给模型（观测个数 0，块平均的数值被忽略），目标 = 留出块平均水平的加权平均，与逐半庄的高斯条件分布一致。"""
    rng = np.random.default_rng(8)
    par = S.Par(tau2=13.0, w1=15.0, l1=60.0, w2=1e-4, l2=3000.0, xi2=12.0, l0=90.0, f=0.02, mu=np.array([-2.0, -1.0, 0.5, 0.5]))
    G = 330
    s, n = S.partition(G)
    J = len(s)
    held = HO.held_mask(J, 0)
    obs = ~held
    cbar = rng.normal(0, 8, (1, J))
    cnt = np.where(held[None, :], 0.0, n[None, :].astype(float))
    s2 = 11000.0
    w = np.where(held, n, 0.0).astype(float)
    w /= w.sum()
    out = SE.posterior_batch(par, s, n, cbar, cnt, np.array([s2]), dict(H=("w", w)))
    A = avg_mat(s, n, G)
    Kb = brute_kernel(par, G)
    wt = A.T @ w                                              # 块权重 → 逐半庄权重
    Ao = A[obs]
    Sig = Ao @ Kb @ Ao.T + np.diag((1.0 + par.f) * s2 / n[obs])
    k = Ao @ Kb @ wt
    mu_o = S.mu_of(par.mu, s, n)
    m = w @ mu_o + k @ np.linalg.solve(Sig, cbar[0, obs] - mu_o[obs])
    v = wt @ Kb @ wt - k @ np.linalg.solve(Sig, k)
    assert abs(out["H"]["m"][0] - m) < 1e-6 * max(1.0, abs(m))
    assert abs(out["H"]["d"][0] - np.sqrt(v)) < 1e-6
    cbar2 = cbar.copy()
    cbar2[0, held] += 500.0                                   # 留出块里的数值改了，后验不变
    out2 = SE.posterior_batch(par, s, n, cbar2, cnt, np.array([s2]), dict(H=("w", w)))
    assert abs(out2["H"]["m"][0] - out["H"]["m"][0]) < 1e-9


# ---------------------------------------------------------------------------------------------------------------
# 斜率检验的批量版：用真值参数的合成账号
# ---------------------------------------------------------------------------------------------------------------
TRUE_TAU2, TRUE_S2, TRUE_MU = 15.0, 2500.0, 20.0


def true_set(tau2=TRUE_TAU2):
    par = S.Par(tau2=tau2, w1=1e-4, l1=60.0, w2=1e-4, l2=3000.0, xi2=1e-4, l0=50.0, f=0.0, mu=np.array([TRUE_MU]))
    return dict(par=par, s2=TRUE_S2, sl=dict(a0=TRUE_S2, b=0.0, L0=0.0), tp=toy_tp())


@pytest.fixture(scope="module")
def synth_panel():
    df, info = synth_games(n_acc=5000, N=100, tau2=TRUE_TAU2, s2=TRUE_S2, luck_var=900.0, n2_mean=350.0, n2_min=150, seed=11)
    G = Games(df)
    return G, SE.Cum(G)


GRIDS_TEST = [(200, 300, 100)]


def test_collect_with_true_parameters_is_calibrated(synth_panel):
    G, cum = synth_panel
    co = SL.collect(G, cum, lambda f: true_set(), GRIDS_TEST, tech=False)
    assert set(np.unique(co["N"])) == {200, 300} and len(co["a"]) > 3000
    rows = {r["K"]: r for r in SL.summarize(co, GRIDS_TEST, methods=("2",), nboot=300)}
    for K in (25, 100):
        r = rows[K]
        assert r["lo"] < r["slope"] < r["hi"]
        assert abs(r["slope"] - 1.0) < 0.12 or r["lo"] < 1.0 < r["hi"]
        assert abs(r["cov80"] - 0.80) < 0.04 and abs(r["cov95"] - 0.95) < 0.03
        assert abs(r["z_mean"]) < 0.06
    assert rows[100]["lo"] < 1.0 < rows[100]["hi"]


def test_slope_detects_too_little_shrinkage(synth_panel):
    """先验方差取 4 倍真值：后验均值铺得太开，斜率 < 1（理论值 = 真实权重 ÷ 错误权重）。"""
    G, cum = synth_panel
    co_t = SL.collect(G, cum, lambda f: true_set(), GRIDS_TEST, tech=False)
    co_w = SL.collect(G, cum, lambda f: true_set(4 * TRUE_TAU2), GRIDS_TEST, tech=False)
    r_t = SL.summarize(co_t, GRIDS_TEST, methods=("2",), Ks=(100,), nboot=200)[0]
    r_w = SL.summarize(co_w, GRIDS_TEST, methods=("2",), Ks=(100,), nboot=200)[0]
    assert r_w["hi"] < 0.9 and r_w["slope"] < r_t["slope"] - 0.2
    pd = SL.paired_diff(co_w, co_t, "2", 100, nboot=200)
    assert pd["mse_lo"] > 0 and pd["ls_hi"] < 0                       # 错的模型：均方误差更大、对数得分更低
    same = SL.paired_diff(co_t, co_t, "2", 100, nboot=100)
    assert same["mse_diff"] == 0.0 and same["ls_diff"] == 0.0


def test_slope_stats_demeans_within_cutpoints_and_clusters_by_account():
    rng = np.random.default_rng(3)
    n_acc, cuts = 800, np.array([100, 150, 200])
    a = np.repeat(np.arange(n_acc), len(cuts))
    N = np.tile(cuts, n_acc)
    m = rng.normal(0.0, 3.0, len(a))
    o = 0.8 * m + 5.0 * (N / 50.0) + rng.normal(0.0, 6.0, len(a))        # 每个截断点有不同的整体水平
    r = SL.slope_stats(a, N, m, o, nboot=300)
    assert r["lo"] < 0.8 < r["hi"] and abs(r["slope"] - 0.8) < 0.1 and r["n_acc"] == n_acc and r["n_pairs"] == len(a)
    assert abs(r["sd_m"] - 3.0) < 0.2
    r2 = SL.slope_stats(a, N, m, o + 40.0 * (N == 150), nboot=300)       # 某个截断点整体平移，斜率不变
    assert abs(r2["slope"] - r["slope"]) < 1e-9
    cs = SL.cover_stats(m + rng.normal(0, 2.0, len(m)), m, np.full(len(m), 2.0))
    assert abs(cs["cov80"] - 0.8) < 0.03 and abs(cs["cov95"] - 0.95) < 0.02 and abs(cs["z_sd"] - 1.0) < 0.05


def test_method_arrays_masks():
    co = dict(o25=np.array([1.0, np.nan, 2.0, 3.0]), o100=np.array([1.0, 1.0, 2.0, 3.0]), m2=np.array([0.0, 0.0, 1.0, np.nan]), d2=np.ones(4), s2T2=np.full(4, 100.0), m3=np.array([np.nan, 0.5, 1.5, 2.5]),
              d3=np.ones(4), s2T3=np.full(4, 100.0), has3=np.array([0, 1, 1, 1], np.int8), f=np.zeros(4))
    ok, m, d, sd, o = SL.method_arrays(co, "2", 25)
    assert list(ok) == [True, False, True, False] and np.allclose(sd, np.sqrt(1.0 + 100.0 / 25))
    ok, *_ = SL.method_arrays(co, "3b", 100)
    assert list(ok) == [False, True, True, True]
    ok, *_ = SL.method_arrays(co, "2t", 100)
    assert list(ok) == [False, True, True, False]
    with pytest.raises(ValueError):
        SL.method_arrays(co, "x", 25)


def test_holdout_run_with_true_parameters_is_calibrated(synth_panel):
    G, cum = synth_panel
    st = true_set()
    rows = [HO.run(G, cum, lambda f: st, 200, variant, 0, tech=False) for variant in (0, 1)]
    o = np.concatenate([r["o"] for r in rows])
    m = np.concatenate([r["m2"] for r in rows])
    sd = np.concatenate([r["sd2"] for r in rows])
    assert len(o) > 3000
    r = HO.stats(o, m, sd)
    assert abs(r["z_mean"]) < 4.5 * r["z_mean_se"] + 0.02 and abs(r["cov80"] - 0.80) < 0.04 and abs(r["cov95"] - 0.95) < 0.03 and abs(r["z_sd"] - 1.0) < 0.06
    assert 0.8 < r["slope"] < 1.25
    # 两个变体互补：同一账号两次的对象不同、结果不同
    assert set(rows[0]["a"]) == set(rows[1]["a"]) and not np.allclose(np.sort(rows[0]["o"]), np.sort(rows[1]["o"]))


# ---------------------------------------------------------------------------------------------------------------
# 跨房间关系
# ---------------------------------------------------------------------------------------------------------------
def test_crossroom3_fit_recovers_relation_and_floor():
    rng = np.random.default_rng(2)
    n = 6000
    m = rng.normal(1.5, 2.5, n)
    noise_var = 120.0
    o = -9.0 + 1.6 * m + rng.normal(0.0, 3.0, n) + rng.normal(0.0, np.sqrt(noise_var), n)         # 没解释的真实水平方差 9
    r = CR3.fit(m, o, noise_var)
    assert abs(r["beta"] - 1.6) < 0.12 and abs(r["alpha"] - (-9.0)) < 0.5 and r["n_pairs"] == n
    assert abs(r["unexplained_level_var"] - 9.0) < 5.0
    low = CR3.fit(m, -9.0 + 1.6 * m + rng.normal(0.0, np.sqrt(noise_var), n), 130.0)             # 噪声方差设得比残差还大 → 取下限
    assert low["unexplained_level_var"] == CR3.MIN_UNEXPLAINED
    mean, sd = CR3.map_jade_to_throne(2.0, 3.0, r)
    assert mean == pytest.approx(r["alpha"] + 2.0 * r["beta"]) and sd == pytest.approx(np.sqrt(r["beta"] ** 2 * 9.0 + r["unexplained_level_var"]))


# ---------------------------------------------------------------------------------------------------------------
# 参数文件与报告文字
# ---------------------------------------------------------------------------------------------------------------
def test_default_params_file_is_v4(tmp_path, monkeypatch):
    """IND-1d 起默认参数文件是 params_v4.json（玉之间按窗口取参数）；params_v3.json 与 params_v2.json 仍可用路径指定。"""
    assert E2.PARAMS_DEFAULT == "params_v4.json"
    p = toy_params()
    json.dump(p, open(tmp_path / "params_v4.json", "w", encoding="utf-8"))
    monkeypatch.setattr(E2.P, "RUN", tmp_path)
    d = E2.load_params()
    assert d["file"] == "params_v4.json" and "jade" in d["rooms"]
    json.dump(p, open(tmp_path / "params_v3.json", "w", encoding="utf-8"))
    assert E2.load_params(tmp_path / "params_v3.json")["file"] == "params_v3.json"
    json.dump(p, open(tmp_path / "params_v2.json", "w", encoding="utf-8"))
    assert E2.load_params(tmp_path / "params_v2.json")["file"] == "params_v2.json"


def test_report_with_z_component_and_holdout_text():
    p = toy_params()
    st = p["rooms"]["jade"]["sets"]["fold0"]
    st["par"] = toy_par(xi2=12.0, l0=150.0, f=0.02, mu=np.array([-1.0, 0.0, 0.5])).as_dict()
    st["tp"] = toy_tp(lam_z=0.5, ft=0.05, nu=np.array([[0.5, 0.6, 0.6, 0.6], [-0.4, -0.3, -0.3, -0.3]])).as_dict()
    p["rooms"]["jade"]["form_c"] = "Z1w12l40"
    p["rooms"]["jade"]["split_half_kind"] = "holdout_blocks"
    p["rooms"]["jade"]["split_half"] = [dict(N=100, n_acc=900, cov80=0.80, cov95=0.95, z_mean=0.07, z_sd=1.0), dict(N=650, n_acc=270, cov80=0.80, cov95=0.95, z_mean=-0.01, z_sd=1.0)]
    p["rooms"]["jade"]["calibration"]["3b"][0].update(slope=1.02, slope_lo=0.9, slope_hi=1.1)
    r = E2.evaluate("jade", 123, p, fold=0, df=toy_account())
    txt = E2.fmt_report(r, p, name="测试")
    assert "留出块检验" in txt and "N = 100：+0.07" in txt and "N = 650：-0.01" in txt
    assert "回归斜率 1.02 [0.90, 1.10]" in txt
    assert "账号开头的偏离" in txt and "λz = 0.500" in txt and "不是最大似然估出的" in txt
    assert "奇偶拆半" not in txt
