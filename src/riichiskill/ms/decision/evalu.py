"""MS-3 第三步：一个“单元 × 目标 × 队列”的评价（点估计与账号重抽样区间）。

输入的 y、noise、vo 都是 (V, n)：V 个视角（交错切分有两个方向，顺序切分只有一个）、n 个测试账号。
  y      结果窗里该目标的平均
  noise  结果窗平均的抽样方差（单局样本方差 ÷ 局数）
  vo     结果窗里的单局样本方差
重抽样下标由 (账号数) 决定，所有要比较的量共用同一份下标，所以差值的区间是配对的。
V = 2 时，r_obs 与 r_true 取两个方向的平均（同一次重抽样内）。
"""
from __future__ import annotations

import numpy as np

from . import metrics as MT


def _corr(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


class Eval:
    """r_true = r_obs ÷ √(结果窗可靠度)；可靠度 = 真实差距方差 ÷ 结果窗平均的账号间方差。真实差距方差有两种估计：
      窗内估计（r_true_win）  结果窗平均的账号间方差 − 噪声的平均（DEC-1 与第七节的做法；结果窗很短时分母误差很大，
                              可靠度 0.1 时相对误差约 40–70%，且 r_true 往大偏）；
      整个记录估计（r_true_long）  ylong = (账号整个记录的平均, 该平均的抽样方差)，各 (n,)：用整个记录的平均在账号间的方差 − 抽样方差的平均
                              （长期真实差距方差；记录长得多，误差小得多；假设“结果窗的真实差距方差 = 整个记录的”）。
    给了 ylong 时，主指标 r_true、可靠度 relp0/relpb、第七节用的 τ² 都取整个记录估计，窗内估计作为 r_true_win 另给；没给就都用窗内估计。"""

    def __init__(self, y, noise, vo, B: int = MT.B_BOOT, seed: int | None = None, ylong=None):
        y, noise, vo = (np.asarray(a, np.float64) for a in (y, noise, vo))
        self.V, self.n = y.shape
        self.y, self.noise, self.vo = y, noise, vo
        self.seed = MT.BOOT_SEED0 + self.n if seed is None else seed
        self.idx = MT.boot_indices(self.n, self.seed, B)
        self.B = B
        self.yb = [y[v][self.idx] for v in range(self.V)]
        self.var0 = np.array([y[v].var(ddof=1) for v in range(self.V)])
        self.varb = [a.var(axis=-1, ddof=1) for a in self.yb]
        self.noise0 = noise.mean(axis=1)
        self.noiseb = [noise[v][self.idx].mean(-1) for v in range(self.V)]
        self.rel0 = 1.0 - self.noise0 / self.var0
        self.relb = [1.0 - self.noiseb[v] / self.varb[v] for v in range(self.V)]
        self.sig0 = vo.mean(axis=1)
        self.sigb = [vo[v][self.idx].mean(-1) for v in range(self.V)]
        self.has_long = ylong is not None
        if self.has_long:
            ml, nl = (np.asarray(a, np.float64) for a in ylong)
            self.tau_long0 = max(float(ml.var(ddof=1) - nl.mean()), 1e-12)
            self.tau_longb = np.maximum(ml[self.idx].var(axis=-1, ddof=1) - nl[self.idx].mean(-1), 1e-12)
            self.rel_alt0 = np.array([min(self.tau_long0 / self.var0[v], 1.0) for v in range(self.V)])
            self.rel_altb = [np.minimum(self.tau_longb / self.varb[v], 1.0) for v in range(self.V)]
        # 主用的结果窗可靠度（点估计 (V,)、重抽样 V 个 (B,)）
        self.relp0 = self.rel_alt0 if self.has_long else self.rel0
        self.relpb = self.rel_altb if self.has_long else self.relb
        # 重抽样里可靠度的 2.5% 分位（各视角取最小）：太接近 0 时，分母 √可靠度 在一部分重抽样里趋于 0，r_true 的区间没有上界，这样的格子不报
        self.relp_lo = float(min(np.nanpercentile(a, 2.5) for a in self.relpb))
        # 窗内估计的可靠度（rel0 / relb）同样的检查：它为负或接近 0 时，窗内估计的 r_true 没有稳定的分母
        self.relwin_lo = float(min(np.nanpercentile(a, 2.5) for a in self.relb))

    # ---- 第七节用的 τ²、σ²（视角平均）
    def tau_sigma(self):
        if self.has_long:
            tau0, taub = self.tau_long0, self.tau_longb
        else:
            tau0 = np.mean([max(self.var0[v] - self.noise0[v], 1e-12) for v in range(self.V)])
            taub = np.mean([np.maximum(self.varb[v] - self.noiseb[v], 1e-12) for v in range(self.V)], axis=0)
        sig0 = float(self.sig0.mean())
        sigb = np.mean(self.sigb, axis=0)
        return (float(tau0), taub), (sig0, sigb)

    def metric(self, pred):
        """pred (V, n)。返回 dict：r_obs、r_true，每个是 (点估计, 重抽样数组)。预测里有缺失时给 NaN。"""
        pred = np.asarray(pred, np.float64)
        if np.isnan(pred).any():
            nanb = np.full(self.B, np.nan)
            out = dict(r_obs=(np.nan, nanb), r_true=(np.nan, nanb), r_true_win=(np.nan, nanb))
            if self.has_long:
                out["r_true_long"] = (np.nan, nanb)
            return out
        r0 = np.array([_corr(pred[v], self.y[v]) for v in range(self.V)])
        rb = [_corr(pred[v][self.idx], self.yb[v]) for v in range(self.V)]
        rt0 = float(np.mean(r0 / np.sqrt(np.where(self.rel0 > 0, self.rel0, np.nan))))
        rtb = np.mean([rb[v] / np.sqrt(np.where(self.relb[v] > 0, self.relb[v], np.nan)) for v in range(self.V)], axis=0)
        out = dict(r_obs=(float(r0.mean()), np.mean(rb, axis=0)), r_true_win=(rt0, rtb))
        if self.has_long:
            ra0 = float(np.mean(r0 / np.sqrt(self.rel_alt0)))
            rab = np.mean([rb[v] / np.sqrt(self.rel_altb[v]) for v in range(self.V)], axis=0)
            out["r_true_long"] = (ra0, rab)
        out["r_true"] = out["r_true_long"] if self.has_long else out["r_true_win"]
        return out

    def rel_combined(self, rho2, N, luck):
        """第七节合并可靠度：rho2 = (点估计, 重抽样数组)；返回 (点估计, 数组)。"""
        (tau0, taub), (sig0, sigb) = self.tau_sigma()
        p = float(MT.rel_formula(tau0, sig0, N, rho2[0], luck))
        b = MT.rel_formula(taub, sigb, N, rho2[1], luck)
        return p, b

    def calib(self, pred):
        """结果对预测的回归斜率（视角平均）。"""
        pred = np.asarray(pred, np.float64)
        return float(np.mean([MT.calib_slope(self.y[v], pred[v]) for v in range(self.V)]))


def summ(pb):
    """(点估计, 重抽样数组) → (点估计, 下限, 上限)。"""
    lo, hi = MT.ci(pb[1])
    return float(pb[0]), lo, hi


def diff(a, b):
    """两个 (点估计, 重抽样数组) 之差（配对）。"""
    return a[0] - b[0], a[1] - b[1]


def square(a):
    return a[0] ** 2, a[1] ** 2
