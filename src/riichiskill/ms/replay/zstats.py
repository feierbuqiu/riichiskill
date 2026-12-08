"""校准统计量的公共函数（与 CORE-1、scripts/ms/replay/21_report_checks.py 的定义一致）。

z = (O − E) / sqrt(V)，E = Σp，V = Σp(1−p)；汇总只用 V ≥ VMIN 的单元。
多重比较：Bonferroni（0.05、0.01）与 Benjamini–Hochberg（FDR 0.05、0.01）；Σz² 用 Fisher 近似 sqrt(2Σz²) − sqrt(2n−1) ~ N(0,1)。
"""
from __future__ import annotations

import math

import numpy as np

VMIN = 5.0


def tail2(z: float) -> float:
    """标准正态 P(|Z| > z)。"""
    return math.erfc(abs(z) / math.sqrt(2.0))


def zscore(O, E, V):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(V > 0, (O - E) / np.sqrt(np.where(V > 0, V, 1.0)), np.nan)


def pvalues(z: np.ndarray) -> np.ndarray:
    return np.array([tail2(x) for x in z]) if z.size else np.zeros(0)


def zstats(O, E, V, vmin: float = VMIN) -> dict:
    Z = zscore(O, E, V)
    ok = (V >= vmin) & np.isfinite(Z)
    z = Z[ok]
    n = int(z.size)
    out = dict(n=n)
    if n == 0:
        return out
    p = pvalues(z)
    ps = np.sort(p)
    k = np.arange(1, n + 1)
    bh05 = int(np.max(np.nonzero(ps <= 0.05 * k / n)[0]) + 1) if np.any(ps <= 0.05 * k / n) else 0
    bh01 = int(np.max(np.nonzero(ps <= 0.01 * k / n)[0]) + 1) if np.any(ps <= 0.01 * k / n) else 0
    out.update(mean=float(z.mean()), sd=float(z.std(ddof=1)) if n > 1 else float("nan"),
               n2=int((np.abs(z) > 2).sum()), n3=int((np.abs(z) > 3).sum()), n4=int((np.abs(z) > 4).sum()),
               n5=int((np.abs(z) > 5).sum()), e2=n * tail2(2), e3=n * tail2(3), e4=n * tail2(4), e5=n * tail2(5),
               maxabs=float(np.abs(z).max()), bonf05=int((p < 0.05 / n).sum()), bonf01=int((p < 0.01 / n).sum()),
               bh05=bh05, bh01=bh01, sumz2=float((z ** 2).sum()), meanz2=float((z ** 2).mean()))
    out["chi2_stat_z"] = math.sqrt(2 * out["sumz2"]) - math.sqrt(2 * n - 1)
    out["chi2_p"] = 0.5 * math.erfc(out["chi2_stat_z"] / math.sqrt(2.0))
    return out


ZHDR = ["n_cell_tile_V_ge_5", "mean_z", "sd_z", "n_abs_z_gt_2", "expected_gt_2", "n_abs_z_gt_3", "expected_gt_3",
        "n_abs_z_gt_4", "expected_gt_4", "n_abs_z_gt_5", "expected_gt_5", "max_abs_z", "bonferroni_0.05",
        "bonferroni_0.01", "BH_FDR_0.05", "BH_FDR_0.01", "mean_z_squared", "sum_z2_fisher_z", "sum_z2_one_sided_p"]


def zrow(s: dict) -> list:
    if s["n"] == 0:
        return [0] + [""] * (len(ZHDR) - 1)
    return [s["n"], f"{s['mean']:.4f}", f"{s['sd']:.4f}", s["n2"], f"{s['e2']:.1f}", s["n3"], f"{s['e3']:.1f}", s["n4"],
            f"{s['e4']:.2f}", s["n5"], f"{s['e5']:.3f}", f"{s['maxabs']:.3f}", s["bonf05"], s["bonf01"], s["bh05"],
            s["bh01"], f"{s['meanz2']:.4f}", f"{s['chi2_stat_z']:.2f}", f"{s['chi2_p']:.3g}"]


def hyper_var(n_copies: float, hand: int = 13, pop: int = 136) -> float:
    """从 pop 枚牌里随机取 hand 枚，某一类（n_copies 枚）出现枚数的方差（超几何）。"""
    q = n_copies / pop
    return hand * q * (1 - q) * (pop - hand) / (pop - 1)
