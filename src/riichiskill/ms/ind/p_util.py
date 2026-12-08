"""IND-4 的小工具：账号泊松重抽样权重、加权统计量的批量版、区间。全部 numpy。"""
from __future__ import annotations

import numpy as np


def poisson_weights(n: int, B: int, seed: int) -> np.ndarray:
    """(n, B+1) 权重矩阵：第 0 列全 1（点估计），其后 B 列是账号泊松(1) 重抽样权重（float32）。"""
    rng = np.random.default_rng(seed)
    W = np.empty((n, B + 1), np.float32)
    W[:, 0] = 1.0
    W[:, 1:] = rng.poisson(1.0, size=(n, B))
    return W


def wstats(a: np.ndarray, b: np.ndarray, w: np.ndarray, W: np.ndarray):
    """每列权重（W × w）下的：权重和、a 的加权均值、b 的加权均值、a 与 b 的加权协方差（除以权重和）、a 的加权方差。"""
    ww = W.astype(np.float64) * np.asarray(w, np.float64)[:, None]
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    sw = ww.sum(0)
    sa, sb, sab, saa = a @ ww, b @ ww, (a * b) @ ww, (a * a) @ ww
    ma, mb = sa / sw, sb / sw
    return sw, ma, mb, sab / sw - ma * mb, saa / sw - ma * ma


def v_cols(p: np.ndarray, y: np.ndarray, w: np.ndarray, W: np.ndarray) -> np.ndarray:
    """可预测部分的方差 V = wcov(p, y)² ÷ wcov(p, p)，每列权重一个值（第 0 列 = 点估计）。"""
    sw, mp, my, cpy, vpp = wstats(p, y, w, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(vpp > 0, cpy * cpy / vpp, 0.0)


def slope_cols(p: np.ndarray, y: np.ndarray, w: np.ndarray, W: np.ndarray) -> np.ndarray:
    sw, mp, my, cpy, vpp = wstats(p, y, w, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        return cpy / vpp


def ci(a: np.ndarray, q=(2.5, 97.5)) -> tuple[float, float, float]:
    """(点估计 = 第 0 列, 下限, 上限)；区间取其后各列的分位数。"""
    lo, hi = np.nanpercentile(a[1:], q)
    return float(a[0]), float(lo), float(hi)
