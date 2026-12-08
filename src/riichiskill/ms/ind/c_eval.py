"""IND-2：向前看检验的汇总（斜率、区间覆盖、两人比较的把握校准、对基准的配对差）。读 c_post.collect 或 slope.collect 的结果（同一种数组字典）。

通过标准（任务单第二步（3），事先写定）：
  名义 80% / 95% 区间的实际覆盖与名义值相差不超过 2 个百分点；
  校准斜率的 95% 区间含 1；
  两人比较里预测把握 ≥ 0.7 的一档，（实际 − 预测）落在 2 个标准误之内；
  后验标准差与直接拟合的相差不超过 10%。
"""
from __future__ import annotations

import importlib
import sys

import numpy as np

from . import c_paths as CP
from . import slope as SL

PASS_COV = 0.02
PASS_SD = 0.10

_PC = None


def pc_module():
    """IND-1 的两人比较校准脚本（只读它的函数 sample_pairs、by_bin、high_gap）。"""
    global _PC
    if _PC is None:
        d = str(CP.PROJECT / "scripts" / "ms" / "ind")
        if d not in sys.path:
            sys.path.insert(0, d)
        _PC = importlib.import_module("v3_12_pair_calibration")
    return _PC


def pair_gap(acc, N, m, sd, o, seed: int = 20261205, NP: int = 400000, NB: int = 40000, BOOT: int = 40) -> dict:
    """每个截断点 N 内随机配对（只取 m_A > m_B 的方向）：预测把握 ≥ 0.7 的配对合并，平均预测、平均实际、差与标准误（按账号泊松重抽样），以及各预测档。"""
    PC = pc_module()
    ua, ai = np.unique(acc, return_inverse=True)
    rng = np.random.default_rng(seed)
    p, h = PC.sample_pairs(acc, N, m, sd, o, np.ones(len(acc)), NP, rng)
    tab = PC.by_bin(p, h)
    hp, hh, hn = PC.high_gap(p, h)
    gaps = []
    for _ in range(BOOT):
        W = rng.poisson(1.0, len(ua))[ai]
        pb, hb = PC.sample_pairs(acc, N, m, sd, o, W, NB, rng)
        g = PC.high_gap(pb, hb)
        gaps.append(g[1] - g[0])
    se = float(np.nanstd(gaps)) if np.isfinite(gaps).sum() > 2 else float("nan")
    return dict(pred=hp, actual=hh, gap=hh - hp, se=se, n_pairs=hn, bins=tab, n_pairs_all=len(p))


def forward_rows(co: dict, grids: list, Ks=(25, 100), co_base: dict | None = None, nboot: int = 600, pairs: bool = True, label: str = "", method: str = "2") -> list[dict]:
    """每个（档，K）一行：斜率及区间、80/95 覆盖、预测均方误差、对数得分、后验 sd 平均、两人比较的把握校准（预测 ≥ 0.7）、与基准的配对差。"""
    rows = []
    for bi, (lo, hi, st) in enumerate(grids):
        for K in Ks:
            ok, m, d, sd, o = SL.method_arrays(co, method, K)
            k = ok & (co["bin"] == bi)
            if k.sum() < 40:
                continue
            r = dict(label=label, bin=f"{lo}-{hi}", K=K)
            r.update(SL.slope_stats(co["a"][k], co["N"][k], m[k], o[k], nboot))
            r.update(SL.cover_stats(o[k], m[k], sd[k]))
            r["d_mean"] = float(d[k].mean())
            r["sd_pred_mean"] = float(sd[k].mean())
            if pairs and k.sum() >= 120:
                pg = pair_gap(co["a"][k], co["N"][k], m[k], sd[k], o[k], seed=20261205 + bi)
                r.update(pair_pred=pg["pred"], pair_actual=pg["actual"], pair_gap=pg["gap"], pair_se=pg["se"], pair_n=pg["n_pairs"])
            if co_base is not None:
                pdf = SL.paired_diff(co, co_base, method, K, binmask_fn=lambda c, bi=bi: c["bin"] == bi, nboot=nboot)
                r.update(mse_diff=pdf["mse_diff"], mse_lo=pdf["mse_lo"], mse_hi=pdf["mse_hi"], ls_diff=pdf["ls_diff"], ls_lo=pdf["ls_lo"], ls_hi=pdf["ls_hi"])
            rows.append(r)
    return rows


def pass_flags(r: dict) -> dict:
    """事先写定的通过标准对一行结果的判定（后验标准差一条需要另一个模型的 d，不在这里判）。"""
    cov80 = abs(r["cov80"] - 0.80) <= PASS_COV
    cov95 = abs(r["cov95"] - 0.95) <= PASS_COV
    slope = r["lo"] <= 1.0 <= r["hi"]
    pair = (abs(r["pair_gap"]) <= 2 * r["pair_se"]) if "pair_gap" in r and np.isfinite(r.get("pair_se", np.nan)) else None
    return dict(cov80=cov80, cov95=cov95, slope=slope, pair=pair)
