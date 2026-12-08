"""手牌分析：向听数、有效进张、听牌面、各打法的向听数（任务 CORE-3）。

用法示例::

    from riichiskill.hand import counts_from_string, shanten, effective_tiles, winning_tiles, discard_shanten
    c = counts_from_string("123m456p789s1122z")        # 13 枚
    shanten(c)                                          # 向听数
    flags, s, n = effective_tiles(c, unseen=...)        # 有效进张的牌种标记、向听数、枚数
    flags, s, n = winning_tiles(c)                      # 听牌面

详见 `core.py` 开头的约定。
"""
from ._tables import get_tables
from .convert import (
    counts_from_mjai,
    counts_from_string,
    counts_to_string,
    tile_name34,
)
from .core import (
    NA,
    NOT_IN_HAND,
    check_hand,
    discard_shanten,
    discard_shanten_many,
    effective_tiles,
    effective_tiles_many,
    shanten,
    shanten_forms,
    shanten_forms_many,
    shanten_many,
    winning_tiles,
    winning_tiles_many,
)

__all__ = [
    "NA", "NOT_IN_HAND", "check_hand", "counts_from_mjai", "counts_from_string", "counts_to_string",
    "discard_shanten", "discard_shanten_many", "effective_tiles", "effective_tiles_many", "get_tables",
    "shanten", "shanten_forms", "shanten_forms_many", "shanten_many", "tile_name34",
    "winning_tiles", "winning_tiles_many",
]
