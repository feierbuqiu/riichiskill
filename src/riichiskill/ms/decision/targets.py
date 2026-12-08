"""MS-3 的目标量（每个半庄一个数）。规则出处：docs/定义与被估量规格_v1.md 第四节“雀魂的升降规则”。

四个目标，主表以目标 1 为准：
  T1  王座之间规则、雀圣二：向上取整((终局点数 − 25000) ÷ 1000 + 马点) + 段位分；马点 +15、+5、−5、−15；段位分 +120、+60、0、−225。
  T2  魂天规则：魂珠 +0.5、+0.2、−0.2、−0.5（与素点无关）。
  T3  平均顺位（取名次 1–4，越小越强；表中相关与解释比例按“取负”后的方向，不影响平方）。
  T4  素点加顺位马（不取整、不含段位分）：(终局点数 − 25000) ÷ 1000 + 马点。
只含名次的版本（没有素点部分）：
  T1r 只含段位分的雀圣二：+120、+60、0、−225；T4r 只含马点：+15、+5、−5、−15（用终局名次）；
  T1p、T2p、T3p、T4p：用 pre_rank（最后一个小局开局时的名次）代替终局名次的同样四个量（王座之间的对照；T1p、T4p 同样没有素点部分）；
  玉之间（旧格式没有终局点数与终局名次）：T1J 玉之间规则、雀豪二，只含段位分 +110、+55、0、−180；T2J、T3J、T4J 用 pre_rank 的魂天规则、名次、马点。
向上取整与总控的 scripts/checks/ms_rule_score.py 同式：np.ceil(x − 1e-9)（终局点数是 100 的整数倍，只是去掉浮点噪声）。
"""
from __future__ import annotations

import numpy as np

UMA = np.array([15.0, 5.0, -5.0, -15.0])
THRONE_RANK_PTS = np.array([120.0, 60.0, 0.0, -225.0])    # 雀圣二
JADE_RANK_PTS = np.array([110.0, 55.0, 0.0, -180.0])      # 雀豪二
KONTEN = np.array([0.5, 0.2, -0.2, -0.5])

# 通道（每个半庄的目标矩阵的列）
FULL_CH = ["T1", "T2", "T3", "T4"]
THRONE_CH = FULL_CH + ["T1r", "T4r", "T1p", "T2p", "T3p", "T4p"]
JADE_CH = ["T1J", "T2J", "T3J", "T4J"]
TARGET_LABEL = {
    "T1": "目标1 王座之间规则（雀圣二）", "T2": "目标2 魂天规则", "T3": "目标3 平均顺位", "T4": "目标4 素点加顺位马",
    "T1r": "目标1 只含段位分（终局名次）", "T4r": "目标4 只含马点（终局名次）",
    "T1p": "目标1 只含段位分（pre_rank）", "T2p": "目标2 魂天规则（pre_rank）", "T3p": "目标3 平均顺位（pre_rank）",
    "T4p": "目标4 只含马点（pre_rank）",
    "T1J": "目标1 玉之间规则雀豪二，只含段位分（pre_rank）", "T2J": "目标2 魂天规则（pre_rank）",
    "T3J": "目标3 平均顺位（pre_rank）", "T4J": "目标4 只含马点（pre_rank）",
}


def seisan(pts, rank):
    """向上取整((终局点数 − 25000) ÷ 1000 + 马点)。rank 为 1–4。"""
    return np.ceil((np.asarray(pts, np.float64) - 25000.0) / 1000.0 + UMA[np.asarray(rank, np.int64) - 1] - 1e-9)


def full_targets(rank, pts) -> np.ndarray:
    """(n, 4)：T1、T2、T3、T4。rank、pts 都必须有值。"""
    r = np.asarray(rank, np.int64)
    p = np.asarray(pts, np.float64)
    t1 = seisan(p, r) + THRONE_RANK_PTS[r - 1]
    t2 = KONTEN[r - 1]
    t3 = r.astype(np.float64)
    t4 = (p - 25000.0) / 1000.0 + UMA[r - 1]
    return np.column_stack([t1, t2, t3, t4])


def rank_only_targets(rank, jade: bool = False) -> np.ndarray:
    """(n, 4)：只含名次的版本。王座之间 / 天凤：T1r（或 T1p）= 段位分，T2 = 魂天，T3 = 名次，T4r（或 T4p）= 马点；
    jade=True：第一列用玉之间的段位分 +110、+55、0、−180。"""
    r = np.asarray(rank, np.int64)
    rp = JADE_RANK_PTS if jade else THRONE_RANK_PTS
    return np.column_stack([rp[r - 1], KONTEN[r - 1], r.astype(np.float64), UMA[r - 1]])


def throne_matrix(rank, pts, pre_rank) -> np.ndarray:
    """(n, 10)：THRONE_CH 各通道。"""
    f = full_targets(rank, pts)
    ro = rank_only_targets(rank)
    pr = rank_only_targets(pre_rank)
    return np.column_stack([f, ro[:, 0], ro[:, 3], pr[:, 0], pr[:, 1], pr[:, 2], pr[:, 3]])


def jade_matrix(pre_rank) -> np.ndarray:
    """(n, 4)：JADE_CH 各通道，全部用 pre_rank。"""
    return rank_only_targets(pre_rank, jade=True)
