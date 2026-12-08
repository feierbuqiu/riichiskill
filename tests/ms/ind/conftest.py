"""IND-1 测试的公共设置：合成账号（已知真值的正态模型），不读任何真实数据，不出现任何账号编号。"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest


def synth_games(n_acc: int = 4000, N: int = 100, tau2: float = 15.0, s2: float = 10000.0, luck_var: float = 5000.0, a: float = 0.7, v_u: float = 6.0,
                st2: float = 900.0, rho_noise: float = 0.0, n2_mean: float = 150.0, n2_min: int = 20, drift_var: float = 0.0, seed: int = 0) -> tuple[pl.DataFrame, dict]:
    """合成账号半庄表：每个账号前 N 个半庄加其后 n2 个半庄；修正后成绩 c = μ + θ + 噪声（方差 s2），原始成绩 y = c + 牌运（方差 luck_var），
    技术分 = a θ + u + 与 c 的噪声相关 rho_noise 的账号内噪声（方差 st2），两个打分网络组各加一个整体偏移。drift_var > 0：其后的真实实力加上独立的漂移。"""
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, np.sqrt(tau2), n_acc)
    u = rng.normal(0.0, np.sqrt(v_u), n_acc)
    grp = rng.integers(0, 2, n_acc)
    n2 = n2_min + rng.exponential(n2_mean, n_acc).astype(int)
    Gs = N + n2
    acc = np.repeat(np.arange(n_acc) + 1000, Gs)
    aidx = np.repeat(np.arange(n_acc), Gs)
    start = np.r_[0, np.cumsum(Gs)[:-1]]
    pos = np.arange(len(acc)) - np.repeat(start, Gs)
    th_g = theta[aidx] + (pos >= N) * rng.normal(0.0, np.sqrt(drift_var), n_acc)[aidx] if drift_var > 0 else theta[aidx]
    e = rng.normal(0.0, np.sqrt(s2), len(acc))
    c = 20.0 + th_g + e
    lk = rng.normal(0.0, np.sqrt(luck_var), len(acc))
    y = c + lk
    eps = rng.normal(0.0, 1.0, len(acc))
    tech = a * theta[aidx] + u[aidx] + np.sqrt(st2) * (rho_noise * e / np.sqrt(s2) + np.sqrt(1 - rho_noise ** 2) * eps) + 3.0 * grp[aidx]
    df = pl.DataFrame(dict(acc=acc.astype(np.int32), pos=pos.astype(np.int32), G=np.repeat(Gs, Gs).astype(np.int32), y=y.astype(np.float32), L=(y - c).astype(np.float32),
                           tech=tech.astype(np.float32), grp=grp[aidx].astype(np.int8)))
    return df, dict(theta=theta, n2=n2, grp=grp)


@pytest.fixture(scope="session")
def synth():
    return synth_games()
