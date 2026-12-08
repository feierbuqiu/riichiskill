"""IND-1：玉之间截断成绩 → 真实终局成绩 的换算（账号层面的工具变量斜率）。

模型：一个账号的“期望终局成绩”F = α + β × “期望截断成绩”T。工具 z = 同一个账号的另一批半庄里的修正后平均（与被测半庄无共同牌运）。
β = Cov(z, F̄) ÷ Cov(z, T̄)，F̄、T̄ = 被测半庄上的终局成绩平均与截断成绩平均；α = F̄ 的平均 − β × T̄ 的平均（原始成绩的平均，不是修正后的）。
账号权重 w = 1 ÷ (c0 + s²/n)，n = 被测半庄数；区间用账号的泊松重抽样。
"""
from __future__ import annotations

import numpy as np


def iv_fit(z: np.ndarray, F: np.ndarray, T: np.ndarray, Fraw: np.ndarray, Traw: np.ndarray, w: np.ndarray, mult: np.ndarray | None = None) -> dict:
    m = np.ones_like(z) if mult is None else mult
    ww = w * m
    ww = ww / ww.sum()
    zc = z - (ww * z).sum()
    cF = float((ww * zc * (F - (ww * F).sum())).sum())
    cT = float((ww * zc * (T - (ww * T).sum())).sum())
    beta = cF / cT
    mm = m / m.sum()
    alpha = float((mm * Fraw).sum() - beta * (mm * Traw).sum())
    return dict(beta=beta, alpha=alpha, cF=cF, cT=cT)


def iv_boot(z, F, T, Fraw, Traw, w, boot: int = 300, seed: int = 20261205) -> dict:
    rng = np.random.default_rng(seed)
    n = len(z)
    B = np.empty((boot, 2))
    for k in range(boot):
        r = iv_fit(z, F, T, Fraw, Traw, w, rng.poisson(1.0, n).astype(np.float64))
        B[k] = (r["beta"], r["alpha"])
    pt = iv_fit(z, F, T, Fraw, Traw, w)
    return dict(pt, beta_lo=float(np.percentile(B[:, 0], 2.5)), beta_hi=float(np.percentile(B[:, 0], 97.5)), beta_se=float(B[:, 0].std(ddof=1)),
                alpha_lo=float(np.percentile(B[:, 1], 2.5)), alpha_hi=float(np.percentile(B[:, 1], 97.5)), alpha_se=float(B[:, 1].std(ddof=1)), n=int(n))


def first_stage(z, T, w) -> float:
    """工具与被测半庄截断成绩平均的相关（加权），看工具强不强。"""
    ww = w / w.sum()
    zc = z - (ww * z).sum()
    tc = T - (ww * T).sum()
    return float((ww * zc * tc).sum() / np.sqrt((ww * zc ** 2).sum() * (ww * tc ** 2).sum()))
