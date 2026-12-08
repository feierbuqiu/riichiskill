"""IND-1：模型与检验的单元测试（合成数据，真值已知）。"""
from __future__ import annotations

import numpy as np
import pytest

from riichiskill.ms.ind import fit as F
from riichiskill.ms.ind import model as M
from riichiskill.ms.ind.window import Games, fold_of
from conftest import synth_games


def test_tau2_inversion():
    for tau2, s2, N in ((15.0, 10000.0, 100), (4.0, 10000.0, 500), (30.0, 12000.0, 50)):
        V = tau2 ** 2 / (tau2 + s2 / N)
        assert M.tau2_from_V(V, s2, N) == pytest.approx(tau2, rel=1e-9)


def test_wilson_and_coverage_normal():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200000)
    r = M.coverage(z, np.zeros_like(z), np.ones_like(z))
    assert r["cov80"] == pytest.approx(0.8, abs=0.004)
    assert r["cov95"] == pytest.approx(0.95, abs=0.003)
    assert r["cov50"] == pytest.approx(0.5, abs=0.005)
    assert abs(r["z_mean"]) < 4 * r["z_mean_se"]
    assert r["z_sd"] == pytest.approx(1.0, abs=0.01)
    assert r["cov80_lo"] < 0.8 < r["cov80_hi"]


def test_m3_matches_task_formula_when_independent():
    """做法 3a 的二维正态后验 = 任务单的写法：先验 b·t̃、剩余方差 τ²剩，后验精度 1/τ²剩 + N/s²。"""
    par = dict(S_tt=22.4, c_t=10.5, tau2=15.0, s2=10000.0, sig_tc=0.0)
    n1 = np.array([100.0, 100.0])
    A_t, A_x, d2 = M.m3_weights(par, n1, corr=False)
    b = par["c_t"] / par["S_tt"]
    tau2_res = par["tau2"] - par["c_t"] ** 2 / par["S_tt"]
    prec = 1.0 / tau2_res + n1 / par["s2"]
    assert d2 == pytest.approx(1.0 / prec, rel=1e-9)
    # θ̂ = d²(b t̃ / τ²剩 + N x̃ / s²)
    assert A_t == pytest.approx(d2 * b / tau2_res, rel=1e-9)
    assert A_x == pytest.approx(d2 * n1 / par["s2"], rel=1e-9)


def test_m3_correlated_noise_changes_weights():
    par = dict(S_tt=22.4, c_t=10.5, tau2=15.0, s2=10000.0, sig_tc=0.0)
    n1 = np.array([100.0])
    a0 = M.m3_weights(par, n1, corr=True)
    par["sig_tc"] = 300.0
    a1 = M.m3_weights(par, n1, corr=True)
    assert a1[1] < a0[1]          # 噪声正相关：成绩记录的权重变小
    assert a1[2] > a0[2]          # 后验方差变大


def _run(df, N=100, with_tech=True, fixed=False):
    G = Games(df)
    W = G.window(N, need_tech=with_tech)
    res = F.crossfit(G, W, with_tech=with_tech, fixed=fixed)
    return G, W, res


def test_crossfit_calibrated_on_exact_model(synth):
    """数据真是模型生成的：覆盖率应当等于名义值（容许抽样起伏），三种做法都一样。"""
    df, info = synth
    G, W, res = _run(df)
    assert len(W["idx"]) == 4000
    for m in ("r", "c", "3b"):
        sd = F.sd_out(res, W, m, fixed=False)
        r = M.coverage(W["o"], res["pred"][m], sd)
        assert r["cov80"] == pytest.approx(0.8, abs=0.025), (m, r["cov80"])
        assert r["cov95"] == pytest.approx(0.95, abs=0.015), (m, r["cov95"])
        assert abs(r["z_mean"]) < 4 * r["z_mean_se"]
        assert r["z_sd"] == pytest.approx(1.0, abs=0.06), (m, r["z_sd"])


def test_posterior_beats_record_only_and_matches_truth_scale(synth):
    """技术分加记录的后验标准差应小于只用记录；后验均值与真值的相关高于只用记录。"""
    df, info = synth
    G, W, res = _run(df)
    assert res["d"]["3b"].mean() < res["d"]["c"].mean() < res["d"]["r"].mean() + 1e-9
    theta = info["theta"][W["idx"]]
    r3 = np.corrcoef(res["th"]["3b"], theta)[0, 1]
    rc = np.corrcoef(res["th"]["c"], theta)[0, 1]
    assert r3 > rc


def test_noise_correlation_is_picked_up():
    """技术分的账号内噪声与成绩噪声正相关时，独立处理（3a）过度自信，带相关项的 3b 更接近名义覆盖。"""
    df, info = synth_games(n_acc=6000, rho_noise=0.6, st2=2500.0, a=0.5, v_u=2.0, seed=5)
    G, W, res = _run(df)
    z = {}
    for m in ("3a", "3b"):
        sd = F.sd_out(res, W, m, fixed=False)
        z[m] = M.coverage(W["o"], res["pred"][m], sd)
    assert abs(z["3b"]["z_sd"] - 1.0) <= abs(z["3a"]["z_sd"] - 1.0) + 0.01
    assert res["params"][0]["ft"]["sig_tc"] > 0


def test_drift_is_detected_and_fixed():
    """真实实力其后有漂移（方差 15）：朴素区间覆盖偏低；加 ω² 的补救版覆盖回到名义值附近，ω² 的估计接近 15。"""
    df, info = synth_games(n_acc=8000, drift_var=15.0, seed=7)
    G, W, res_naive = _run(df, fixed=False)
    _, _, res_fix = _run(df, fixed=True)
    cn = M.coverage(W["o"], res_naive["pred"]["c"], F.sd_out(res_naive, W, "c", False))
    cf = M.coverage(W["o"], res_fix["pred"]["c"], F.sd_out(res_fix, W, "c", True))
    assert cn["z_sd"] > 1.06
    assert cn["cov80"] < 0.78
    assert abs(cf["cov80"] - 0.8) < 0.015
    assert abs(cf["cov80"] - 0.8) < abs(cn["cov80"] - 0.8)
    for f in (0, 1):
        assert res_fix["omega2"]["c"][f] == pytest.approx(15.0, abs=7.0)


def test_fold_is_account_hash():
    acc = np.arange(1000)
    f = fold_of(acc)
    assert set(np.unique(f)) == {0, 1}
    assert abs(f.mean() - 0.5) < 0.06
    assert np.array_equal(f, fold_of(acc))


def test_params_estimated_without_own_data(synth):
    """折 f 的账号用折 1 − f 估出的参数：把折 0 账号的结果全部改成垃圾，折 0 账号的后验不变。"""
    df, info = synth
    G = Games(df)
    W = G.window(100)
    res0 = F.crossfit(G, W)
    W2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in W.items()}
    f0 = W2["fold"] == 0
    W2["o"][f0] = W2["o"][f0] * 5 + 100
    res1 = F.crossfit(G, W2)
    assert np.allclose(res0["pred"]["c"][f0], res1["pred"]["c"][f0])
    assert not np.allclose(res0["pred"]["c"][~f0], res1["pred"]["c"][~f0])
