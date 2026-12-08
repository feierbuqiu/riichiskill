"""凤凰桌升降段规则配置表（SIM-1）。

【数值待文献任务核对】下面所有点数、起始点数、升段点数、四位罚分，都是任务单给定的数值，
还没有与天凤官方手册逐项核对。想换数值只改这一张表，模拟器其他地方不写死任何点数。

规则（东南战，凤凰桌）：
- 配分：一位 +90、二位 +45、三位 0；四位按本人当时的段位扣：七段 -135、八段 -150、九段 -165、十段 -180。
- 每个段位有“起始点数”和“升段点数”：点数达到升段点数升一段，升段后从新段的起始点数开始；
  点数跌破 0 降一段，降段后从该段的起始点数开始。
- 从七段降到六段即离开凤凰桌（出局）。
- 十段点数达到 4000 升为天凤位；天凤位在本模拟里是吸收态：不再有段位点数、不会因点数出局，
  按本人段位结算净 PT 时取十段的配分（见 docs/定义与被估量规格_v1.md 第一节）。
"""
from __future__ import annotations

import numpy as np

# 每行：(段位, 起始点数, 升段点数, 四位罚分)  —— 数值待文献任务核对
DAN_ROWS: list[tuple[int, int, int, int]] = [
    (7, 1400, 2800, -135),
    (8, 1600, 3200, -150),
    (9, 1800, 3600, -165),
    (10, 2000, 4000, -180),
]

# 一、二、三位配分（与段位无关） —— 数值待文献任务核对
PT_FIRST = 90
PT_SECOND = 45
PT_THIRD = 0

LOWEST_DAN = 7          # 低于它即离开凤凰桌（六段不在桌上）
TENHOU_DAN = 11         # 天凤位：吸收态，配分取十段
N_DAN_SLOTS = 12        # 数组下标 0..11，下标即段位号（0..6 不用）


def dan_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (start, promote, pt4)，长度 N_DAN_SLOTS，下标即段位号。

    天凤位（11）：start 为 0、promote 为 +inf（不会再升）、pt4 取十段的罚分。
    """
    start = np.zeros(N_DAN_SLOTS, dtype=np.float64)
    promote = np.full(N_DAN_SLOTS, np.inf, dtype=np.float64)
    pt4 = np.zeros(N_DAN_SLOTS, dtype=np.float64)
    for dan, s, p, f in DAN_ROWS:
        start[dan] = s
        promote[dan] = p
        pt4[dan] = f
    pt4[TENHOU_DAN] = pt4[10]
    return start, promote, pt4


def pt_vector(dan: int) -> np.ndarray:
    """某段位的四个名次配分 (一位, 二位, 三位, 四位)。"""
    _, _, pt4 = dan_arrays()
    return np.array([PT_FIRST, PT_SECOND, PT_THIRD, pt4[dan]], dtype=np.float64)
