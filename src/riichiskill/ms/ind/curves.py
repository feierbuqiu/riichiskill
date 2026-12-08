"""IND-1 第三步的曲线：R(N)（方法看到的真实差距的比例 = V ÷ τ²）、后验标准差、两人排对的概率、要打多少个半庄。

参考人群：该房间至少 201 个半庄的账号（玉之间 8,925 个、王座之间 3,289 个），τ²_0 取其 N = 200 的值。
R(N) 在 N ≤ 200 用同一批账号上的实测，N > 200 用结构外推（记录：R = τ²N/(τ²N + s²)；技术分：Stt(N) = V∞ + σt²/N、cθt 不随 N 变；两者合用：二维正态）。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from . import model as M


class RefCurves:
    """一个房间的参考人群参数（N = 200 的合并拟合）与结构曲线。"""

    def __init__(self, p200: dict):
        fc, fr, ft, pw = p200["fc"], p200["fr"], p200["ft"], p200["pw"]
        self.tau2 = float(fc["tau2"])
        self.sc2 = float(pw["sc2"])
        self.sr2 = float(pw["sr2"])
        self.st2 = float(pw["st2"])
        self.sig_tc = float(pw["stc"])
        self.c_t = float(ft["c_t"])
        self.S_tt200 = float(ft["S_tt"])
        self.Vinf_t = max(self.S_tt200 - self.st2 / 200.0, 1e-6)
        # 原始记录的实测 V 与结构公式在 N = 200 的比值（原始成绩的牌运噪声不是纯加性的）；N > 200 的外推沿用这个比值
        struct200 = self.tau2 * 200.0 / (self.tau2 * 200.0 + self.sr2)
        self.k_r = float(np.clip((fr["V"] / self.tau2) / struct200, 0.3, 1.5))

    def R(self, method: str, N) -> np.ndarray:
        N = np.asarray(N, dtype=np.float64)
        if method == "c":
            return self.tau2 * N / (self.tau2 * N + self.sc2)
        if method == "r":
            return np.minimum(self.k_r * self.tau2 * N / (self.tau2 * N + self.sr2), 0.999)
        S_tt = self.Vinf_t + self.st2 / N
        if method == "t":
            return np.minimum(self.c_t ** 2 / (S_tt * self.tau2), 0.999)
        if method == "3b":
            par = dict(S_tt=S_tt, c_t=self.c_t, tau2=self.tau2, s2=self.sc2, sig_tc=self.sig_tc)
            _, _, d2 = M.m3_weights(par, N, corr=True)
            return np.clip(1.0 - d2 / self.tau2, 0.0, 0.999)
        raise ValueError(method)

    def d(self, method: str, N) -> np.ndarray:
        return np.sqrt(self.tau2 * (1.0 - self.R(method, N)))


def p_correct(R, gap):
    """真实差距 gap（以 τ 为单位）的两人，方法把他们排对的概率。"""
    R = np.asarray(R, np.float64)
    return norm.cdf(gap * np.sqrt(R / (2.0 * (1.0 - R))))


def p_reported(R, gap):
    """两人的数据取典型值时，方法报出的“后验把握”。"""
    R = np.asarray(R, np.float64)
    return norm.cdf(gap * R / np.sqrt(2.0 * (1.0 - R)))


def R_needed(conf: float, gap: float, kind: str) -> float:
    z = norm.ppf(conf)
    if kind == "correct":
        u = (z / gap) ** 2
        return float(2 * u / (1 + 2 * u))
    w2 = (z / gap) ** 2
    return float(-w2 + np.sqrt(w2 * w2 + 2 * w2))


def games_needed(curves: RefCurves, method: str, R_target: float, lo: float = 1.0, hi: float = 1e6) -> float:
    """最小的 N 使 R(N) ≥ R_target；技术分单独用时可能永远到不了（返回 inf）。"""
    if curves.R(method, hi) < R_target:
        return float("inf")
    a, b = lo, hi
    for _ in range(200):
        mid = np.sqrt(a * b)
        if curves.R(method, mid) >= R_target:
            b = mid
        else:
            a = mid
        if b / a < 1.0005:
            break
    return float(b)


def percentile_width(d_over_tau, level: float = 0.8):
    """后验均值在人群中位的账号：实力的 level 区间在人群百分位上的宽度（0–1）。"""
    z = norm.ppf(0.5 + level / 2.0)
    return 2.0 * norm.cdf(z * np.asarray(d_over_tau)) - 1.0
