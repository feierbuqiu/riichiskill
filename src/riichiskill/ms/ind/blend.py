"""IND-1d：玉之间按窗口取参数（过渡做法）。

总控的规定：N ≤ 200 个半庄用第二版（params_v2.json：F1 + T2）；N ≥ 300 用第三版（params_v3.json：Z1w12l40 + Tzw0）；200 到 300 之间按 N 线性过渡：
  w = (N − 200) ÷ 100（夹在 0 与 1 之间）
  后验均值 = w × m3 + (1 − w) × m2
  后验方差 = w × d3² + (1 − w) × d2² + w (1 − w) (m3 − m2)²      （两个正态按权重 w 混合后的方差）
“现在的水平”“整段记录期间的平均水平”两个对象都这样做；人群的均值与标准差（算百分位用）用同一组公式过渡。
预测方差 = 过渡后的后验方差 + 两版各自的噪声项按 w 加权（= 两个预测分布的混合的方差）。
这个模块只放公式与批量数组上的过渡；单个账号的评价在 evaluate2.py，参数文件在 scripts/ms/ind/v4_50_build_params.py。
"""
from __future__ import annotations

import numpy as np

LO = 200
HI = 300


def weight(N, lo: int = LO, hi: int = HI):
    """第三版的权重 w：N ≤ lo 为 0，N ≥ hi 为 1，其间线性。"""
    return np.clip((np.asarray(N, np.float64) - lo) / float(hi - lo), 0.0, 1.0)


def mix(w, m_early, v_early, m_late, v_late):
    """混合的均值与方差。early = 第二版，late = 第三版；w = 第三版的权重。输入可以是数或数组。"""
    m = w * m_late + (1.0 - w) * m_early
    v = w * v_late + (1.0 - w) * v_early + w * (1.0 - w) * (m_late - m_early) ** 2
    return m, v


def mix_target(w: float, r_early: dict, r_late: dict) -> dict:
    """两个对象结果 dict（m、d、prior_m、prior_sd、floor、n_valid；evaluate2._target_result 的形状）按 w 过渡。
    结构下限也按方差加权：√(w f3² + (1 − w) f2²)，过渡后的后验标准差一定不小于它。"""
    m, v = mix(w, r_early["m"], r_early["d"] ** 2, r_late["m"], r_late["d"] ** 2)
    pm, pv = mix(w, r_early["prior_m"], r_early["prior_sd"] ** 2, r_late["prior_m"], r_late["prior_sd"] ** 2)
    fl = float(np.sqrt(w * r_late["floor"] ** 2 + (1.0 - w) * r_early["floor"] ** 2))
    return dict(m=float(m), d=float(np.sqrt(v)), prior_m=float(pm), prior_sd=float(np.sqrt(pv)), floor=fl, n_valid=r_late["n_valid"])


_SAME = ("a", "N", "bin", "fold", "has3", "rem")


def blend_co(co_early: dict, co_late: dict) -> dict:
    """slope.collect 的数组（每个（账号，截断点）一行）上的过渡：两个数组的行必须完全对应（行只取决于数据，与参数无关）。
    返回的数组可直接进 slope.summarize / pair 校准：f 置 0，噪声项（1+f)·s²(水平) 已按 w 加权放进 s2T2、s2T3。"""
    for k in _SAME:
        if not np.array_equal(co_early[k], co_late[k]):
            raise ValueError(f"两个数组的 {k} 不对应")
    for k in (c for c in co_late if c.startswith("o")):
        if not np.array_equal(co_early[k], co_late[k], equal_nan=True):
            raise ValueError(f"两个数组的 {k} 不对应")
    w = weight(co_late["N"])
    out = {k: v.copy() for k, v in co_late.items()}
    for tag in ("2", "3"):
        m, v = mix(w, co_early[f"m{tag}"], co_early[f"d{tag}"] ** 2, co_late[f"m{tag}"], co_late[f"d{tag}"] ** 2)
        out[f"m{tag}"], out[f"d{tag}"] = m, np.sqrt(v)
        out[f"s2T{tag}"] = w * (1.0 + co_late["f"]) * co_late[f"s2T{tag}"] + (1.0 - w) * (1.0 + co_early["f"]) * co_early[f"s2T{tag}"]
    out["f"] = np.zeros_like(co_late["f"])
    return out


def blend_holdout(h_early: dict, h_late: dict, N: int) -> dict:
    """holdout.run 的结果（每个账号一行）上的过渡（同一个 N；两个结果的行对应）。返回 m2、d2、sd2、m3、d3、sd3、o、has3、a、nH 同样形状的 dict。"""
    if not np.array_equal(h_early["a"], h_late["a"]):
        raise ValueError("两个留出结果的行不对应")
    w = float(weight(N))
    out = {k: h_late[k].copy() for k in h_late}
    for tag in ("2", "3"):
        m, v = mix(w, h_early[f"m{tag}"], h_early[f"d{tag}"] ** 2, h_late[f"m{tag}"], h_late[f"d{tag}"] ** 2)
        noise = w * (h_late[f"sd{tag}"] ** 2 - h_late[f"d{tag}"] ** 2) + (1.0 - w) * (h_early[f"sd{tag}"] ** 2 - h_early[f"d{tag}"] ** 2)
        out[f"m{tag}"], out[f"d{tag}"], out[f"sd{tag}"] = m, np.sqrt(v), np.sqrt(v + noise)
    return out
