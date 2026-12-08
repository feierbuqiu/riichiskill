"""账号层的基础估计：逐人样本均值加普通正态区间、全体合并的均值、分段统计工具（SIM-1）。

数据布局（CSR）：values 是所有账号的成绩按“账号内按时间先后、账号间依次拼接”排成的一维数组，
offsets 长度为 账号数+1，账号 i 的成绩是 values[offsets[i]:offsets[i+1]]。
成绩 values 可以是原始名次（平均顺位口径）、修正后成绩，或任一固定线性指标。
接口留出四维名次向量：对每个分量分别调用即可（线性指标的均值是各分量均值的线性组合）。
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import stats

Z95 = float(stats.norm.ppf(0.975))


@njit(cache=True)
def segment_moments(x, offsets):
    """每个账号的 (局数 n, 均值, 离差平方和 Σ(x-均值)²)。局数为 0 的账号均值与离差为 nan、0。"""
    A = len(offsets) - 1
    n = np.zeros(A, np.int64)
    mean = np.full(A, np.nan)
    ss = np.zeros(A)
    for i in range(A):
        a = offsets[i]
        b = offsets[i + 1]
        k = b - a
        n[i] = k
        if k == 0:
            continue
        s = 0.0
        for j in range(a, b):
            s += x[j]
        m = s / k
        q = 0.0
        for j in range(a, b):
            dlt = x[j] - m
            q += dlt * dlt
        mean[i] = m
        ss[i] = q
    return n, mean, ss


@njit(cache=True)
def segment_sums(x, offsets):
    """每个账号的 Σx 与 Σx²。"""
    A = len(offsets) - 1
    s1 = np.zeros(A)
    s2 = np.zeros(A)
    for i in range(A):
        a = offsets[i]
        b = offsets[i + 1]
        u = 0.0
        v = 0.0
        for j in range(a, b):
            u += x[j]
            v += x[j] * x[j]
        s1[i] = u
        s2[i] = v
    return s1, s2


@njit(cache=True)
def running_mean(x, offsets):
    """账号内的逐局累计均值：out[j] = 该账号从第 1 局到第 j 局的平均。"""
    out = np.empty_like(x, dtype=np.float64)
    for i in range(len(offsets) - 1):
        s = 0.0
        t = 0
        for j in range(offsets[i], offsets[i + 1]):
            s += x[j]
            t += 1
            out[j] = s / t
    return out


@njit(cache=True)
def prior_stats(x, offsets):
    """每一局赛前的账号内累计量：此前局数、此前均值（此前没有局时为 nan）。"""
    n = len(x)
    cnt = np.zeros(n, np.int64)
    pm = np.full(n, np.nan)
    for i in range(len(offsets) - 1):
        s = 0.0
        t = 0
        for j in range(offsets[i], offsets[i + 1]):
            cnt[j] = t
            if t > 0:
                pm[j] = s / t
            s += x[j]
            t += 1
    return cnt, pm


def sample_mean_ci(n, mean, ss, level: float = 0.95):
    """逐人样本均值加普通正态区间：mean ± z·s/√n，s 为样本标准差（n-1）。n<2 时区间为 nan。

    这里用正态分位数（1.96），不用 t 分位数——这是任务单里“普通正态区间”的口径，作为对照。
    返回 (均值, 标准误, 下界, 上界)。
    """
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    n = np.asarray(n, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(ss / np.maximum(n - 1.0, 1.0) / n)
    se = np.where(n >= 2, se, np.nan)
    return mean, se, mean - z * se, mean + z * se


def pooled_mean(x: np.ndarray) -> float:
    """全体合并的均值（所有账号所有局一起平均，局数多的账号权重大）。"""
    return float(np.mean(x))
