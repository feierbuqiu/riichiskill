"""IND-1c：跨房间关系（玉之间结构模型的后验均值 → 王座之间前 100 个半庄的修正后平均）的拟合。
账号对由 scripts/ms/ind/v3_60_cross_room.py 生成（个别账号的数只存在 WSL 运行目录里）；指定账号的报告用不含它们的账号对重拟（账号自己的数据不进它用的关系）。"""
from __future__ import annotations

import numpy as np

MIN_UNEXPLAINED = 0.1


def fit(m: np.ndarray, o: np.ndarray, noise: float) -> dict:
    """o = α + β m：最小二乘；残差方差；没解释的真实水平方差 = 残差方差 − 王座之间前 100 个半庄的噪声方差（不低于 0.1）。"""
    n = len(o)
    X = np.c_[np.ones(n), m]
    b = np.linalg.lstsq(X, o, rcond=None)[0]
    resv = float((o - X @ b).var(ddof=2))
    return dict(alpha=float(b[0]), beta=float(b[1]), resid_var=resv, noise_var=float(noise), unexplained_level_var=float(max(resv - noise, MIN_UNEXPLAINED)), n_pairs=int(n))


def map_jade_to_throne(m_j: float, d_j: float, rel: dict) -> tuple[float, float]:
    """玉之间账号的“现在的水平”后验 (m_j, d_j) → 它在王座之间前 100 个半庄的预期修正后平均与后验标准差（不含那 100 个半庄自己的噪声）。"""
    return rel["alpha"] + rel["beta"] * m_j, float(np.sqrt(rel["beta"] ** 2 * d_j ** 2 + rel["unexplained_level_var"]))
