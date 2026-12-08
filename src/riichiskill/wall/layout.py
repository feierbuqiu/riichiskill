"""牌山数组里各用途的位置（都是下标，w[下标] 是实物编号 0–135）。

数据自证的结果（2009–2024 年全部带种子的牌谱，见报告）：
- 配牌：从最高下标往下发。块 b = (座位 − 亲家座位) mod 4；块 b 的第 i 枚（i 按牌谱里 hai0…hai3 列出的顺序，0 起）在
  w[135 − 16·r − 4·b − t]（i = 4r + t，r = 0,1,2；t = 0..3），最后一枚（i = 12）在 w[135 − 48 − b]。
- 摸牌：第 j 次普通摸牌（0 起，不含岭上牌）是 w[83 − j]。
- 王牌 w[0..13]。两种版本：
    base64 种子格式（2010 年起）：岭上牌 w[1], w[0], w[3], w[2]；宝牌指示牌 w[5], w[7], w[9], w[11], w[13]；
                                里宝指示牌 w[4], w[6], w[8], w[10], w[12]。
    十六进制种子格式（2009 年 7 月至 2010 年初）：岭上牌 w[0], w[1], w[2], w[3]；宝牌指示牌 w[4], w[6], w[8], w[10], w[12]；
                                里宝指示牌 w[5], w[7], w[9], w[11], w[13]。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FMT_B64 = 0        # 种子标签 "mt19937ar-sha512-n288-base64,<2496 字节的 base64>"
FMT_HEX32 = 1      # 种子标签 "mt19937ar-sha512-n288,<32 个 8 位十六进制数，逗号分隔>"

LIVE_FIRST = 83    # 第一次普通摸牌的位置
N_TILES = 136


@dataclass(frozen=True)
class Layout:
    name: str
    rinshan: tuple[int, ...]
    dora: tuple[int, ...]
    ura: tuple[int, ...]


LAYOUTS = (
    Layout("base64", rinshan=(1, 0, 3, 2), dora=(5, 7, 9, 11, 13), ura=(4, 6, 8, 10, 12)),
    Layout("hex32", rinshan=(0, 1, 2, 3), dora=(4, 6, 8, 10, 12), ura=(5, 7, 9, 11, 13)),
)

# 供 Numba 内核用的数组形式，第一维是种子格式
LAY_RIN = np.array([l.rinshan for l in LAYOUTS], np.int16)
LAY_DORA = np.array([l.dora for l in LAYOUTS], np.int16)
LAY_URA = np.array([l.ura for l in LAYOUTS], np.int16)


def _deal_pos() -> np.ndarray:
    d = np.zeros((4, 13), np.int16)
    for b in range(4):
        for i in range(12):
            r, t = divmod(i, 4)
            d[b, i] = 135 - 16 * r - 4 * b - t
        d[b, 12] = 135 - 48 - b
    return d


DEAL_POS = _deal_pos()        # DEAL_POS[b, i]


def hand_positions(oya: int, seat: int) -> np.ndarray:
    """座位 seat 的 13 枚配牌在牌山里的位置，顺序与牌谱 INIT 里 hai<seat> 的顺序一致。"""
    return DEAL_POS[(seat - oya) % 4]


def live_position(j: int) -> int:
    """第 j 次普通摸牌（0 起）的位置。"""
    return LIVE_FIRST - j
