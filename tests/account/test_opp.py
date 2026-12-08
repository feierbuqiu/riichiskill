import numpy as np
import pytest

from riichiskill.account import opp


def _make(A=40, n_tab=6000, seed=0, tau=0.2, sigma=1.0):
    rng = np.random.default_rng(seed)
    a_true = rng.normal(0, tau, A)
    acc = np.array([rng.choice(A, 4, replace=False) for _ in range(n_tab)])
    y = np.empty((n_tab, 4))
    for s in range(4):
        others = [k for k in range(4) if k != s]
        y[:, s] = 2.5 + a_true[acc[:, s]] - a_true[acc[:, others]].mean(axis=1) + rng.normal(0, sigma, n_tab)
    return acc, y, a_true


def test_cg_matches_dense_solution_and_diag_approx():
    A = 300
    acc, y, a_true = _make(A, n_tab=40000, tau=0.05)
    sigma2 = np.full(A, 1.0)
    tau2 = 0.05 ** 2
    fit = opp.fit_hier_opponent(acc, y, A, sigma2, tau2, mu0=2.5)
    assert fit.converged
    w_tab = np.ones(acc.shape)
    P = opp.dense_precision(acc.astype(np.int64), w_tab, A, tau2)
    b = np.zeros(A)
    r = y - 2.5
    for s in range(4):
        for k in range(4):
            xk = 1.0 if k == s else -1.0 / 3.0
            np.add.at(b, acc[:, k], xk * r[:, s])
    dense = np.linalg.solve(P, b)
    assert np.allclose(fit.a_hat, dense, atol=1e-5)
    sd_exact = np.sqrt(np.diag(np.linalg.inv(P)))
    # 对角近似忽略了“常数方向只由先验定住”那一项 τ²/A；A=300、τ=0.05 时误差在 2% 以内，A 越大越小
    assert np.allclose(fit.post_sd, sd_exact, rtol=0.02)
    # 恢复真值：后验均值的误差小于先验标准差
    assert np.sqrt(np.mean((fit.a_hat - a_true) ** 2)) < 0.05


def test_matvec_equals_dense_product():
    A = 25
    acc, y, _ = _make(A, n_tab=500, seed=3)
    w = np.random.default_rng(4).uniform(0.5, 2.0, A)
    w_tab = 1.0 / (1.0 / w)[acc]
    P0 = opp.dense_precision(acc.astype(np.int64), w[acc], A, 1e9)   # tau2→∞ 近似去掉先验
    v = np.random.default_rng(5).standard_normal(A)
    out = np.empty(A)
    opp._matvec(v, acc.astype(np.int64), w[acc], out)
    assert np.allclose(out, (P0 - np.eye(A) * 1e-9) @ v, atol=1e-8)


def test_opponent_term_removes_composition_noise():
    """用含对手效应的数据，对手项模型对 a_i 的误差应小于只用样本均值。"""
    A = 60
    acc, y, a_true = _make(A, n_tab=9000, seed=7, tau=0.25, sigma=0.8)
    n = np.bincount(acc.ravel(), minlength=A)
    sums = np.zeros(A)
    for s in range(4):
        np.add.at(sums, acc[:, s], y[:, s])
    naive = sums / n - 2.5
    fit = opp.fit_hier_opponent(acc, y, A, np.full(A, 0.64), 0.25 ** 2, mu0=2.5)
    err_naive = np.sqrt(np.mean((naive - a_true) ** 2))
    err_opp = np.sqrt(np.mean((fit.a_hat - a_true) ** 2))
    assert err_opp < err_naive


def test_opponent_prior_slope_sign():
    A = 60
    acc, y, a_true = _make(A, n_tab=9000, seed=9, tau=0.3, sigma=0.5)
    out = opp.opponent_prior_slope(y, acc, a_true)
    assert out["slope"] == pytest.approx(-1.0, abs=0.15)
