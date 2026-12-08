import math

import numpy as np
import pytest

from riichiskill.account import basic, cs


def _csr_matrix(x):
    A, N = x.shape
    return np.ascontiguousarray(x).reshape(-1), np.arange(0, A * N + 1, N, dtype=np.int64)


def test_rho_solves_fixed_point_and_minimises_width():
    alpha = 0.05
    for t_star in (50, 200, 500, 5000):
        rp = cs.asymp_rho_std(t_star, alpha)
        s = t_star * rp * rp
        assert s == pytest.approx(-2 * math.log(alpha) + math.log1p(s), abs=1e-10)
        w = lambda r: cs.asymp_halfwidth(t_star, 1.0, r, alpha)
        assert w(rp) <= w(rp * 1.1) and w(rp) <= w(rp / 1.1)
        # 一阶近似式 -2logα + log(-2logα+1) 与精确解接近
        approx = -2 * math.log(alpha) + math.log(-2 * math.log(alpha) + 1)
        assert s == pytest.approx(approx, rel=0.05)


def test_halfwidth_matches_equation_12_and_23_forms():
    t, alpha = 300, 0.05
    sigma = 1.3
    rho_raw = cs.asymp_rho(500, sigma, alpha)
    rp = rho_raw * sigma
    eq12 = sigma * math.sqrt(2 * (t * rp ** 2 + 1) / (t ** 2 * rp ** 2) * math.log(math.sqrt(t * rp ** 2 + 1) / alpha))
    eq23 = math.sqrt(2 * (t * sigma ** 2 * rho_raw ** 2 + 1) / (t ** 2 * rho_raw ** 2)
                     * math.log(math.sqrt(t * sigma ** 2 * rho_raw ** 2 + 1) / alpha))
    assert cs.asymp_halfwidth(t, sigma ** 2, rho_raw, alpha) == pytest.approx(eq23, rel=1e-12)
    assert eq12 == pytest.approx(eq23, rel=1e-12)
    # 比固定样本量的正态区间宽（时间一致的代价），但只宽一个有限倍数
    assert 1.0 < cs.asymp_halfwidth(500, 1.0, cs.asymp_rho(500, 1.0), alpha) / (1.959964 / math.sqrt(500)) < 1.8


def test_asymp_cs_scan_matches_reference_and_covers():
    rng = np.random.default_rng(1)
    A, N = 3000, 800
    x = rng.standard_normal((A, N)) + 2.5
    xf, off = _csr_matrix(x)
    rho = cs.asymp_rho(200, 1.0)
    truth = np.full(xf.shape, 2.5)
    lo, hi, miss = cs.asymp_cs_scan(xf, off, rho, 0.05, 30, truth)
    # 参考实现：逐账号逐时刻直接按公式算
    i = 7
    run = np.cumsum(x[i]); runq = np.cumsum(x[i] ** 2)
    t = np.arange(1, N + 1)
    mu = run / t
    var = runq / t - mu ** 2
    hw = np.sqrt(2 * (t * var * rho ** 2 + 1) / (t ** 2 * rho ** 2) * np.log(np.sqrt(t * var * rho ** 2 + 1) / 0.05))
    assert lo[i] == pytest.approx(mu[-1] - hw[-1]) and hi[i] == pytest.approx(mu[-1] + hw[-1])
    ever = np.any(np.abs(mu[29:] - 2.5) > hw[29:])
    assert bool(miss[i]) == bool(ever)
    # 渐近覆盖：曾经不覆盖的比例接近（不超过明显高于）名义 5%
    assert miss.mean() < 0.08
    assert np.mean((lo <= 2.5) & (2.5 <= hi)) > 0.95
    # 不足 m 局的账号不适用
    short, soff = _csr_matrix(x[:5, :10])
    _, _, m2 = cs.asymp_cs_scan(short, soff, rho, 0.05, 30, np.full(short.shape, 2.5))
    assert np.all(m2 == -1)


def test_eb_cs_matches_reference_formula():
    rng = np.random.default_rng(2)
    n = 200
    x = rng.beta(2, 5, n)
    alpha, c = 0.05, 0.5
    # 参考实现：逐步按论文 Theorem 2 / Eq. (14)(15) 与 σ̂², μ̂ 的定义
    mu_hat = lambda t: (0.5 + x[:t].sum()) / (t + 1)
    sig2 = lambda t: (0.25 + sum((x[i - 1] - mu_hat(i)) ** 2 for i in range(1, t + 1))) / (t + 1)
    lam, v, psi = [], [], []
    run_lo, run_hi = 0.0, 1.0
    for t in range(1, n + 1):
        prev_m = mu_hat(t - 1)
        prev_s = sig2(t - 1)
        l = min(math.sqrt(2 * math.log(2 / alpha) / (prev_s * t * math.log(1 + t))), c)
        lam.append(l)
        v.append(4 * (x[t - 1] - prev_m) ** 2)
        psi.append((-math.log(1 - l) - l) / 4)
        L = np.array(lam)
        centre = (L * x[:t]).sum() / L.sum()
        half = (math.log(2 / alpha) + (np.array(v) * np.array(psi)).sum()) / L.sum()
        run_lo, run_hi = max(run_lo, centre - half), min(run_hi, centre + half)
    xf, off = _csr_matrix(x[None, :])
    lo, hi, wid, miss = cs.eb_cs_scan(xf, off, 0.0, 1.0, alpha, c, 10, np.full(n, 2 / 7))
    assert lo[0] == pytest.approx(run_lo, abs=1e-12) and hi[0] == pytest.approx(run_hi, abs=1e-12)
    assert wid[0] == pytest.approx(run_hi - run_lo)
    # 区间包含真均值 2/7，且线性缩放不变
    assert lo[0] <= 2 / 7 <= hi[0]
    xf2 = 3.0 * xf - 1.0
    lo2, hi2, _, _ = cs.eb_cs_scan(xf2, off, -1.0, 2.0, alpha, c, 10, np.full(n, 3 * 2 / 7 - 1))
    assert lo2[0] == pytest.approx(3 * lo[0] - 1) and hi2[0] == pytest.approx(3 * hi[0] - 1)


def test_eb_cs_coverage_and_shrinkage():
    rng = np.random.default_rng(3)
    A, N = 2000, 400
    x = rng.binomial(1, 0.3, (A, N)).astype(np.float64)
    xf, off = _csr_matrix(x)
    lo, hi, wid, miss = cs.eb_cs_scan(xf, off, 0.0, 1.0, 0.05, 0.5, 1, np.full(xf.shape, 0.3))
    assert miss.mean() <= 0.05
    assert np.mean((lo <= 0.3) & (0.3 <= hi)) >= 0.95
    lo2, hi2, wid2, _ = cs.eb_cs_scan(xf, off, 0.0, 1.0, 0.05, 0.5, 1, np.full(xf.shape, 0.3))
    # 更短的记录区间更宽
    xs, offs = _csr_matrix(x[:, :100])
    _, _, wid_s, _ = cs.eb_cs_scan(xs, offs, 0.0, 1.0, 0.05, 0.5, 1, np.full(xs.shape, 0.3))
    assert wid_s.mean() > wid.mean()


def test_eb_bound_misspecification_widens():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 4, (50, 300))
    xf, off = _csr_matrix(x)
    t = np.full(xf.shape, 2.5)
    _, _, w_tight, _ = cs.eb_cs_scan(xf, off, 1.0, 4.0, 0.05, 0.5, 1, t)
    _, _, w_loose, _ = cs.eb_cs_scan(xf, off, -4.0, 9.0, 0.05, 0.5, 1, t)
    assert w_loose.mean() > w_tight.mean()
