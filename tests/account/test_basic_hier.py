import numpy as np
import pytest
from scipy import optimize, stats

from riichiskill.account import basic, hier


def _csr(seqs):
    off = np.zeros(len(seqs) + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    return np.concatenate(seqs).astype(np.float64), off


def test_segment_moments_and_normal_ci():
    x, off = _csr([np.array([1., 2., 3., 4.]), np.array([2.5]), np.array([]), np.array([4., 4.])])
    n, m, ss = basic.segment_moments(x, off)
    assert list(n) == [4, 1, 0, 2]
    assert m[0] == 2.5 and ss[0] == pytest.approx(5.0) and ss[1] == 0 and np.isnan(m[2]) and ss[3] == 0
    mean, se, lo, hi = basic.sample_mean_ci(n, m, ss)
    assert se[0] == pytest.approx(np.sqrt(5.0 / 3 / 4))
    assert lo[0] == pytest.approx(2.5 - stats.norm.ppf(0.975) * se[0])
    assert np.isnan(se[1]) and np.isnan(lo[1]) and np.isnan(se[2])
    assert basic.pooled_mean(x) == pytest.approx(np.mean([1, 2, 3, 4, 2.5, 4, 4]))


def test_running_and_prior_stats():
    x, off = _csr([np.array([1., 2., 6.]), np.array([5., 5.])])
    rm = basic.running_mean(x, off)
    assert np.allclose(rm, [1, 1.5, 3, 5, 5])
    cnt, pm = basic.prior_stats(x, off)
    assert list(cnt) == [0, 1, 2, 0, 1]
    assert np.isnan(pm[0]) and pm[1] == 1 and pm[2] == 1.5 and np.isnan(pm[3]) and pm[4] == 5


def test_segment_sums():
    x, off = _csr([np.array([1., 2.]), np.array([3.])])
    s1, s2 = basic.segment_sums(x, off)
    assert np.allclose(s1, [3, 3]) and np.allclose(s2, [5, 9])


def test_reml_matches_brute_force_marginal_likelihood():
    rng = np.random.default_rng(5)
    A = 400
    v = rng.uniform(0.002, 0.05, A)
    tau2_true, m_true = 0.003, 2.5
    y = rng.normal(m_true, np.sqrt(tau2_true + v))

    def neg_reml(t2):
        w = 1 / (v + t2)
        mhat = (w * y).sum() / w.sum()
        return 0.5 * (np.log(v + t2).sum() + np.log(w.sum()) + (w * (y - mhat) ** 2).sum())

    ref = optimize.minimize_scalar(neg_reml, bounds=(0, 0.2), method="bounded", options={"xatol": 1e-10}).x
    t2, mhat, sw = hier.reml_tau2(y, v)
    assert t2 == pytest.approx(ref, rel=1e-4)
    # τ²=0 的边界情形：数据比抽样噪声还集中
    t2z, *_ = hier.reml_tau2(np.full(50, 2.5) + rng.normal(0, 0.001, 50), np.full(50, 0.05))
    assert t2z == 0.0


def test_hier_posterior_formulas_and_calibration():
    rng = np.random.default_rng(1)
    A = 3000
    n = rng.integers(20, 600, A)
    mu = rng.normal(2.5, 0.05, A)
    sigma = 1.1
    ybar = rng.normal(mu, sigma / np.sqrt(n))
    ss = sigma ** 2 * rng.chisquare(n - 1) 
    fit = hier.fit_hier_normal(n, ybar, ss)
    assert fit.tau2 == pytest.approx(0.05 ** 2, rel=0.2)
    assert fit.m == pytest.approx(2.5, abs=0.01)
    # 后验均值公式
    assert np.allclose(fit.post_mean, (1 - fit.B) * ybar + fit.B * fit.m)
    lo, hi = fit.interval()
    cover = np.mean((mu >= lo) & (mu <= hi))
    assert 0.93 < cover < 0.97
    # 收缩后的均方误差小于样本均值
    assert np.mean((fit.post_mean - mu) ** 2) < np.mean((ybar - mu) ** 2)
    # 局数少的账号收缩得更多
    assert fit.B[np.argmin(n)] > fit.B[np.argmax(n)]
    # 固定 τ² 的路径
    f2 = hier.fit_hier_normal(n, ybar, ss, tau2=0.05 ** 2)
    assert f2.tau2 == 0.05 ** 2
    assert np.nanmean(np.abs(f2.post_mean - fit.post_mean)) < 0.01


def test_hier_handles_empty_and_single_game_accounts():
    n = np.array([0, 1, 5, 50])
    mean = np.array([np.nan, 3.0, 2.4, 2.6])
    ss = np.array([0.0, 0.0, 4.0, 60.0])
    fit = hier.fit_hier_normal(n, mean, ss)
    assert np.isnan(fit.post_mean[0]) and np.isfinite(fit.post_mean[1:]).all()
    assert fit.sigma2[1] == pytest.approx(fit.sigma2[3], rel=1.0)   # n=1 用合并方差附近的值
