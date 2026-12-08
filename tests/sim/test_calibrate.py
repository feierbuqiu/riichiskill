import math

import numpy as np
import pytest

from riichiskill.sim import calibrate as C


def test_rho_beta_roundtrip():
    for r2 in C.REDUCTION_LEVELS:
        rho = C.rho_for_reduction(r2)
        assert C.reduction_for_rho(rho) == pytest.approx(r2)
        assert C.beta_for_rho(rho) == pytest.approx(-(2 / math.sqrt(math.pi)) * rho)
    assert C.rho_for_reduction(0.45) == pytest.approx(0.76750, abs=1e-4)
    with pytest.raises(ValueError):
        C.rho_for_reduction(0.9)


def test_closed_form_vs_monte_carlo():
    for rho in C.RHO_LEVELS:
        r = C.mc_check_reduction(rho, n_tables=1_000_000, seed=7)
        assert r["beta_mc"] == pytest.approx(r["beta_closed"], abs=0.004)
        assert r["reduction_mc"] == pytest.approx(r["reduction_closed"], abs=0.004)
        assert r["var_rank_mc"] == pytest.approx(1.25, abs=0.002)
        assert r["var_d_mc"] == pytest.approx(0.75, abs=0.004)


def test_beta_vector_consistent_with_scalar():
    for rho in C.RHO_LEVELS:
        b = C.beta_vector_for_rho(rho)
        assert b.sum() == pytest.approx(0.0, abs=1e-12)
        assert b @ np.arange(1, 5) == pytest.approx(C.beta_for_rho(rho), abs=1e-10)
        assert b[0] > 0 > b[3]
    # 与模拟的逐名次回归斜率对照
    rho = C.RHO_LEVELS[1]
    rank, d, _ = C.mc_tables(1_500_000, rho, None, seed=11)
    dd = d.ravel()
    for k in range(4):
        ind = (rank.ravel() == k + 1).astype(float)
        slope = np.cov(ind, dd)[0, 1] / dd.var()
        assert slope == pytest.approx(C.beta_vector_for_rho(rho)[k], abs=0.004)


def test_sigma_theta_mapping():
    for sd in C.RANK_SD_LEVELS:
        s = C.sigma_theta_for_rank_sd(sd)
        assert C.rank_sd_of_sigma_theta(s) == pytest.approx(sd, rel=1e-9)
        # 线性近似：SD ≈ 斜率 × σ_θ
        assert sd == pytest.approx(C.local_slope(s) * s, rel=0.01)
    assert C.sigma_theta_for_rank_sd(0.0) == 0.0


def test_rank_sd_levels_and_default():
    # 档位含 0.015 与 0.02，默认档 0.02（文献任务读出凤凰桌长期玩家的账号间标准差约 0.021）
    assert C.RANK_SD_LEVELS == (0.015, 0.02, 0.03, 0.04, 0.06)
    assert C.DEFAULT_RANK_SD == 0.02
    from riichiskill.sim import WorldParams
    assert WorldParams().rank_sd == C.DEFAULT_RANK_SD
    # 0.015 档的 σ_θ 与线性换算（平均顺位的斜率 0.846）
    s = C.sigma_theta_for_rank_sd(0.015)
    assert s == pytest.approx(0.015 / 0.8462, rel=0.01)
    assert C.rank_sd_of_sigma_theta(s) == pytest.approx(0.015, rel=1e-9)


def test_sd_tag_keeps_old_names_and_separates_new_level():
    assert [C.sd_tag(x) for x in (0.02, 0.03, 0.04, 0.06)] == ["sd02", "sd03", "sd04", "sd06"]
    assert C.sd_tag(0.015) == "sd015"
    assert len({C.sd_tag(x) for x in C.RANK_SD_LEVELS}) == len(C.RANK_SD_LEVELS)


def test_mean_rank_and_sd_vs_simulation():
    s = C.sigma_theta_for_rank_sd(0.06)
    out = C.mc_check_rank_sd(s, n_acc=250_000, seed=3)
    assert out["max_abs_bin_gap_in_se"] < 4.5
    # 斜率的抽样标准误约 1.118/(σ_θ·√(4·n_acc)) ≈ 0.016，取 4 倍
    assert out["slope_mc"] == pytest.approx(out["slope_closed_local"], abs=0.065)


def test_expected_rank_table():
    rng = np.random.default_rng(0)
    th = rng.normal(0, 0.3, (1000, 4))
    e = C.expected_rank_table(th)
    assert np.allclose(e.sum(axis=1), 10.0)
    # 水平更高的座位期望名次更小（逐桌顺序一致）
    order_ok = np.all(np.argsort(e, axis=1) == np.argsort(-th, axis=1))
    assert order_ok
    # 与直接模拟对照
    th4 = np.array([0.5, 0.0, -0.2, 0.1])
    z = th4 + np.random.default_rng(1).standard_normal((600_000, 4))
    rk = (np.argsort(np.argsort(-z, axis=1), axis=1) + 1).mean(axis=0)
    assert np.allclose(rk, C.expected_rank_table(th4), atol=0.006)
