"""IND-1b 结构模型的测试：区间平均的 OU 协方差与逐半庄暴力求和一致；后验与逐半庄的高斯条件分布一致；下限断言；最大似然在模拟数据上找回参数。"""
import numpy as np
import pytest

from riichiskill.ms.ind import struct as S
from riichiskill.ms.ind import struct_fit as SF


def brute_kernel(par, T):
    """逐半庄（1..T）的潜在水平协方差矩阵。"""
    t = np.arange(1, T + 1, dtype=np.float64)
    d = np.abs(t[:, None] - t[None, :])
    K = np.full((T, T), par.tau2)
    K += par.w1 * np.exp(-d / par.l1) + par.w2 * np.exp(-d / par.l2)
    K += par.xi2 * np.exp(-(t[:, None] + t[None, :]) / par.l0)
    return K


def avg_mat(s, n, T):
    A = np.zeros((len(s), T))
    for i, (a, b) in enumerate(zip(s, n)):
        A[i, a:a + b] = 1.0 / b
    return A


@pytest.mark.parametrize("L", [1 / 30.0, 1 / 300.0, 1 / 4000.0])
def test_ou_cross_matches_bruteforce(L):
    s = np.array([0, 25, 50, 100, 240, 330])
    n = np.array([25, 25, 40, 100, 70, 10])
    T = 400
    t = np.arange(1, T + 1, dtype=np.float64)
    Kb = np.exp(-L * np.abs(t[:, None] - t[None, :]))
    A = avg_mat(s, n, T)
    ref = A @ Kb @ A.T
    got = S.ou_cross(L, s[:, None], n[:, None], s[None, :], n[None, :])
    assert np.allclose(got, ref, atol=1e-10, rtol=1e-9)


def test_kernel_c_matches_bruteforce():
    par = S.Par(tau2=13.0, w1=15.0, l1=170.0, w2=4.0, l2=2500.0, xi2=20.0, l0=60.0, f=0.0, mu=np.zeros(1))
    s = np.array([0, 25, 50, 75, 100, 200, 300])
    n = np.array([25, 25, 25, 25, 100, 100, 55])
    T = 360
    A = avg_mat(s, n, T)
    ref = A @ brute_kernel(par, T) @ A.T
    assert np.allclose(S.kernel_c(par, s, n), ref, atol=1e-9, rtol=1e-9)


def test_partition():
    s, n = S.partition(250)
    assert list(s) == [0, 25, 50, 75, 100, 200] and list(n) == [25, 25, 25, 25, 100, 50]
    s, n = S.partition(20)
    assert list(s) == [0] and list(n) == [20]
    s, n = S.partition(60)
    assert list(s) == [0, 25, 50] and list(n) == [25, 25, 10]
    s, n = S.partition(103)
    assert list(s) == [0, 25, 50, 75] and list(n) == [25, 25, 25, 25]
    s, n = S.partition(1000)
    assert s[-1] + n[-1] == 1000 and (n[4:] == 100).all()


def test_posterior_matches_game_level_gp():
    rng = np.random.default_rng(3)
    par = S.Par(tau2=13.0, w1=15.0, l1=170.0, w2=4.0, l2=2500.0, xi2=20.0, l0=60.0, f=0.02, mu=np.array([-2.0, -1.0, 0.5, 0.5]))
    G, Kf = 230, 100
    s, n = S.partition(G)
    cbar = rng.normal(0, 8, len(s))
    s2 = 11000.0
    out = S.posterior_c(par, s, n, cbar, n.astype(float), s2, targets=dict(nxt=(G, Kf), rec=("rec",)))
    # 逐半庄的暴力算法
    T = G + Kf
    Kb = brute_kernel(par, T)
    A = avg_mat(s, n, T)
    Tn = np.zeros(T); Tn[G:G + Kf] = 1.0 / Kf
    Tr = np.zeros(T); Tr[:G] = 1.0 / G
    # 观测只覆盖已分块的半庄；记录平均的权重按块长（与实现一致）
    W = np.zeros(T)
    for a, b in zip(s, n):
        W[a:a + b] = 1.0
    Tr = W / W.sum()
    # 记录平均在实现里 = 各块平均的加权和，块里的潜在平均 = 块平均，等价于对块内半庄等权
    Ao = A
    Sig = Ao @ Kb @ Ao.T + np.diag(s2 * (1 + par.f) / n)
    mu_obs = S.mu_of(par.mu, s, n)
    mu_game = par.mu[np.minimum(np.arange(T) // 100, len(par.mu) - 1)]
    for name, tv in (("nxt", Tn), ("rec", Tr)):
        k = Ao @ Kb @ tv
        v = tv @ Kb @ tv - k @ np.linalg.solve(Sig, k)
        m = float(tv @ mu_game) + k @ np.linalg.solve(Sig, cbar - mu_obs)
        assert abs(out[name]["m"] - m) < 1e-6 * max(1, abs(m))
        assert abs(out[name]["d"] - np.sqrt(v)) < 1e-6


def test_floor_assertion(monkeypatch):
    par = S.Par(tau2=13.0, w1=15.0, l1=170.0, w2=4.0, l2=2500.0, xi2=0.01, l0=60.0, f=0.0, mu=np.zeros(1))
    s, n = S.partition(3000)
    cbar = np.zeros(len(s))
    out = S.posterior_c(par, s, n, cbar, n.astype(float), 12000.0, targets=dict(nxt=(3000, 100), rec=("rec",)))
    assert out["nxt"]["d"] >= out["floor"] and out["rec"]["d"] >= out["floor"]
    assert abs(out["floor"] - np.sqrt(1.0 / (1.0 / 13.0 + out["n_valid"] / 12000.0))) < 1e-12
    monkeypatch.setattr(S, "floor_sd", lambda par, n_valid, s2: 100.0)
    with pytest.raises(AssertionError):
        S.posterior_c(par, s, n, cbar, n.astype(float), 12000.0, targets=dict(rec=("rec",)))


def test_ml_recovers_parameters():
    """模拟 20000 个账号（打满块数随机，MAR 式淘汰）、τ²、ω1²、ℓ1 已知，最大似然估计与真值相差在合理范围。"""
    rng = np.random.default_rng(11)
    par = S.Par(tau2=13.0, w1=16.0, l1=170.0, w2=0.05, l2=3000.0, xi2=0.05, l0=60.0, f=0.0, mu=np.zeros(1))
    J = 8
    starts = np.r_[np.arange(4) * 25, 100 * np.arange(1, J + 1)].astype(np.int64)
    lens = np.r_[np.full(4, 25), np.full(J, 100)].astype(np.int64)
    Kf = S.kernel_c(par, starts, lens)
    s2 = 11000.0
    A = Kf + np.diag(s2 / lens)
    Lc = np.linalg.cholesky(A)
    nacc = 20000
    X = (Lc @ rng.normal(size=(len(starts), nacc))).T
    # 淘汰：每块之后以取决于已观测均值的概率离开
    keep = np.ones((nacc, len(starts)), bool)
    alive = np.ones(nacc, bool)
    for j in range(4, len(starts)):
        stay = 1.0 / (1.0 + np.exp(-(0.08 * X[:, :j].mean(1) + 2.0)))
        alive &= rng.random(nacc) < stay
        keep[:, j] = alive
    X[~keep] = np.nan
    P = dict(X=X, cnt=np.where(keep, lens[None, :], 0.0), ss=np.where(keep, (lens[None, :] - 1) * s2, np.nan), starts=starts, lens=lens, pidx=np.r_[np.zeros(4, np.int64), np.arange(1, J + 1)])
    r = SF.fit_c(P, s2, free=("tau2", "w1", "l1"), fixed=dict(w2=0.05, l2=3000.0, xi2=0.05, l0=60.0, f=0.0))
    p = r["par"]
    assert abs(p.tau2 - 13.0) < 3.0 and abs(p.w1 - 16.0) < 3.0 and 120 < p.l1 < 260
