import numpy as np
import pytest

from riichiskill.account import basic, checks


def _stopped_martingale(A=4000, nmax=300, seed=0, lam=0.0, theta=None):
    """每个账号：D_g ~ N(0,1) 的鞅差序列，累计和跌破 -3 即停（看战绩停手），最长 nmax。"""
    rng = np.random.default_rng(seed)
    th = rng.normal(0, 1, A) if theta is None else theta
    seqs = []
    for i in range(A):
        d = rng.standard_normal(nmax)
        c = np.cumsum(d)
        hit = np.where(c < -3.0)[0]
        n = hit[0] + 1 if len(hit) else nmax
        seqs.append(d[:n] + lam * th[i])
    off = np.zeros(A + 1, np.int64)
    off[1:] = np.cumsum([len(s) for s in seqs])
    return np.concatenate(seqs), off, th


def test_identities_hold_under_stopping_but_mean_of_means_fails():
    D, off, _ = _stopped_martingale(seed=1)
    S, Q = checks.identity_statistics(D, off)
    zS = checks.group_z(S, np.ones(len(S), bool))
    zQ = checks.group_z(Q, np.ones(len(Q), bool))
    assert abs(zS["z"]) < 4 and abs(zQ["z"]) < 4
    # 对照：逐账号样本均值（除以 N）在这个停手规则下有明显偏差
    n, m, _ = basic.segment_moments(D, off)
    assert abs(m.mean() / (m.std() / np.sqrt(len(m)))) > 5


def test_planted_leak_is_detected_by_groups_defined_before_the_late_half():
    A, nmax = 6000, 200
    rng = np.random.default_rng(2)
    th = rng.normal(0, 1, A)
    lam = 0.3
    D = rng.standard_normal((A, nmax)) + lam * th[:, None]
    # 前半段成绩（含渗入的水平）分组，检验后半段的 S
    early = D[:, :100].sum(axis=1)
    late = D[:, 100:].sum(axis=1)
    hi = early > np.quantile(early, 0.8)
    lo = early < np.quantile(early, 0.2)
    assert checks.group_z(late, hi)["z"] > 5 and checks.group_z(late, lo)["z"] < -5
    D0 = rng.standard_normal((A, nmax))
    early0, late0 = D0[:, :100].sum(axis=1), D0[:, 100:].sum(axis=1)
    hi0 = early0 > np.quantile(early0, 0.8)
    assert abs(checks.group_z(late0, hi0)["z"]) < 4


def test_predictability_null_and_alternative():
    A, n = 1500, 120
    rng = np.random.default_rng(3)
    lvl = rng.normal(0, 0.15, A)
    y_raw = 2.5 + lvl[:, None] + rng.normal(0, 1.1, (A, n))
    off = np.arange(0, A * n + 1, n, dtype=np.int64)
    # 原假设：修正项与水平、成绩无关
    d_null = rng.normal(0, 0.8, (A, n))
    y_corr = y_raw - d_null
    X, valid = checks.pregame_features(y_raw.ravel(), y_corr.ravel(), None, off, n_min=20)
    out0 = checks.predictability_test(d_null.ravel(), X, valid, off, seed=1)
    assert out0["r2_oos"] < 0.002 and abs(out0["z_improve"]) < 4
    # 备择：修正项里掺进 λ·水平（吃掉一部分实力），赛前均值能预测它
    lam = 2.0
    d_leak = d_null + lam * lvl[:, None]
    y_corr2 = y_raw - d_leak
    X2, valid2 = checks.pregame_features(y_raw.ravel(), y_corr2.ravel(), None, off, n_min=20)
    out1 = checks.predictability_test(d_leak.ravel(), X2, valid2, off, seed=1)
    assert out1["r2_oos"] > 0.01 and out1["z_improve"] > 6
