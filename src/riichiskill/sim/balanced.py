"""均衡世界：每个账号恰好打 N 个半庄，随机配桌，没有升降段和停手（SIM-1）。

用途：分辨率表、可靠度曲线、赛马功效分析的设计格子，以及“不停手时修正后成绩逐账号无偏”的核对。
这里没有任何看战绩决定去留的规则，所以逐人样本均值本身无偏，便于把“抽样噪声”和“停手造成的偏差”分开。

每一轮：把全部账号随机打乱，每四个一桌（账号数必须是 4 的倍数）；每个账号每轮恰好打一次。
牌运修正项的生成与 world.py 完全相同（同一个 u → 三档 ρ）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from . import calibrate
from .world import AccountRecords


@njit(cache=True)
def _run_balanced(A, N, theta, rhos, clip, seed):
    np.random.seed(seed)
    R = rhos.shape[0]
    y = np.empty((A, N), np.int8)
    e = np.empty((A, N), np.float32)
    d = np.empty((R, A, N), np.float32)
    perm = np.arange(A)
    ids = np.empty(4, np.int64)
    th4 = np.empty(4, np.float64)
    u4 = np.empty(4, np.float64)
    z4 = np.empty(4, np.float64)
    l4 = np.empty(4, np.float64)
    for r in range(N):
        for k in range(A - 1, 0, -1):
            j = np.random.randint(0, k + 1)
            tmp = perm[k]
            perm[k] = perm[j]
            perm[j] = tmp
        for q in range(A // 4):
            for s in range(4):
                i = perm[4 * q + s]
                ids[s] = i
                th4[s] = theta[i]
                u4[s] = np.random.normal(0.0, 1.0)
                z4[s] = th4[s] + u4[s]
            for s in range(4):
                c = 1
                for k in range(4):
                    if z4[k] > z4[s]:
                        c += 1
                a = 0.0
                for k in range(4):
                    if k != s:
                        a += math.erf((th4[k] - th4[s]) * 0.5)
                y[ids[s], r] = c
                e[ids[s], r] = 2.5 + 0.5 * a
            for ri in range(R):
                rho = rhos[ri]
                sr = math.sqrt(1.0 - rho * rho)
                lsum = 0.0
                for s in range(4):
                    l = rho * u4[s] + sr * np.random.normal(0.0, 1.0)
                    if l > clip:
                        l = clip
                    elif l < -clip:
                        l = -clip
                    l4[s] = l
                    lsum += l
                lm = lsum / 4.0
                for s in range(4):
                    d[ri, ids[s], r] = l4[s] - lm
    return y, e, d


@dataclass
class BalancedWorld:
    rank_sd: float
    sigma_theta: float
    theta: np.ndarray        # (A,)
    t_level: np.ndarray      # (A,) m(θ)
    y: np.ndarray            # (A, N) int8
    e: np.ndarray            # (A, N) float32
    d: np.ndarray            # (R, A, N) float32
    rhos: np.ndarray
    betas: np.ndarray

    @property
    def n_accounts(self) -> int:
        return self.y.shape[0]

    @property
    def n_rounds(self) -> int:
        return self.y.shape[1]

    def records(self, n_first: int | None = None) -> AccountRecords:
        """CSR 视图。n_first 给定时只取每个账号的前 n_first 个半庄（复制一份）。"""
        A, N = self.y.shape
        if n_first is None or n_first >= N:
            n = N
            y = self.y.reshape(-1)
            e = self.e.reshape(-1)
            d = self.d.reshape(self.d.shape[0], -1)
        else:
            n = n_first
            y = np.ascontiguousarray(self.y[:, :n]).reshape(-1)
            e = np.ascontiguousarray(self.e[:, :n]).reshape(-1)
            d = np.ascontiguousarray(self.d[:, :, :n]).reshape(self.d.shape[0], -1)
        offsets = np.arange(0, A * n + 1, n, dtype=np.int64)
        return AccountRecords(offsets=offsets, y=y, e=e, d=d, betas=self.betas, rhos=self.rhos)


def generate_balanced(n_accounts: int, n_rounds: int, rank_sd: float, seed: int,
                      reductions=calibrate.REDUCTION_LEVELS, luck_clip: float = 4.0) -> BalancedWorld:
    if n_accounts % 4:
        raise ValueError("账号数必须是 4 的倍数")
    sig = calibrate.sigma_theta_for_rank_sd(rank_sd)
    rng = np.random.default_rng(seed)
    theta = rng.normal(0.0, sig, n_accounts)
    rhos = np.array([calibrate.rho_for_reduction(r) for r in reductions])
    y, e, d = _run_balanced(n_accounts, n_rounds, theta, rhos, float(luck_clip), int(rng.integers(1, 2 ** 31 - 1)))
    return BalancedWorld(
        rank_sd=rank_sd, sigma_theta=sig, theta=theta,
        t_level=calibrate.mean_rank_of_theta(theta, sig),
        y=y, e=e, d=d, rhos=rhos, betas=np.array([calibrate.beta_for_rho(r) for r in rhos]))
