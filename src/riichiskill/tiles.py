"""牌的编码，全项目共用。任何模块都从这里取，不要各写一套。

type37（37 种）：
    0-8   一万到九万（其中 4 只代表非赤的五万）
    9-17  一筒到九筒（其中 13 只代表非赤的五筒）
    18-26 一索到九索（其中 22 只代表非赤的五索）
    27-33 东 南 西 北 白 发 中
    34 35 36  赤五万 赤五筒 赤五索
type34（34 种）：赤五并入 4 / 13 / 22。
天凤 XML 的实物编号 0-135：除以 4 取整是 type34；有赤牌的规则下 16、52、88 是三枚赤五。
"""
from __future__ import annotations

N34 = 34
N37 = 37

MJAI_NAMES: tuple[str, ...] = tuple(
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + ["E", "S", "W", "N", "P", "F", "C"]
    + ["5mr", "5pr", "5sr"]
)
MJAI_TO_37: dict[str, int] = {s: i for i, s in enumerate(MJAI_NAMES)}

FIVE_34 = (4, 13, 22)          # 五万、五筒、五索的 type34
RED_37 = (34, 35, 36)          # 对应的赤五 type37
RED_ID136 = (16, 52, 88)       # 天凤实物编号里的赤五


def total_counts37(aka: bool = True) -> list[int]:
    """每种牌的总枚数。有赤牌时三种五各 3 枚非赤加 1 枚赤。"""
    c = [4] * N34 + [0, 0, 0]
    if aka:
        for f, r in zip(FIVE_34, RED_37):
            c[f] = 3
            c[r] = 1
    return c


def to34(t37: int) -> int:
    """type37 转 type34。"""
    return FIVE_34[t37 - 34] if t37 >= 34 else t37


def is_red(t37: int) -> bool:
    return t37 >= 34


def id136_to_37(tile_id: int, aka: bool = True) -> int:
    """天凤实物编号转 type37。"""
    if aka and tile_id in RED_ID136:
        return RED_37[RED_ID136.index(tile_id)]
    return tile_id // 4


def dora_of_indicator(indicator34: int) -> int:
    """宝牌指示牌（type34）所指的宝牌（type34）。数牌在门内循环，风牌东南西北循环，三元牌白发中循环。"""
    if indicator34 < 27:
        base = indicator34 // 9 * 9
        return base + (indicator34 - base + 1) % 9
    if indicator34 < 31:
        return 27 + (indicator34 - 27 + 1) % 4
    return 31 + (indicator34 - 31 + 1) % 3
