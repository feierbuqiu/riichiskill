"""MS-3 座位级打法计数表的列定义：天凤 DEC-1 的列（riichiskill.decision.schema，同一份定义，列号不变）加在末尾追加的几列。

追加的列只有两类用途：
  * 点数类列的“有效次数”（agari_val_n 等）：天凤和雀魂 A 通道每次和了都有点数变动，有效次数等于对应的次数列；
    雀魂 B 通道（旧格式）每个对局最后一个小局的点数变动记为 0，推不出和了点数，这样的和了不计入点数合计，也不计入有效次数。
    平均点数一律用“点数合计 ÷ 有效次数”。
  * 诊断：n_oya_desig = 本家是亲家且亲家第一摸是转换工具指定的牌的小局数（这些小局里亲家的开局状态没有“摸牌之前的 13 枚”）。
前面 DEC-1 的列一列不改、一列不删，所以 DEC-1 的内核与本内核在两边定义相同的列上输出必须逐列相同（tests/ms/decision 里核对）。
"""
from __future__ import annotations

import numpy as np

from riichiskill.decision import schema as T

_NEW = [
    ("agari_val_n", 1, "i2", "和了点数的有效次数：agari_val_sum 实际累计的和了次数（天凤、雀魂 A 通道等于 agari；"
                              "雀魂 B 通道去掉点数变动推不出来的和了：每个对局最后一个小局的和了）"),
    ("houju_val_n", 1, "i2", "放铳点数的有效次数：houju_val_sum 实际累计的被荣和次数（口径同 agari_val_n；天凤与 A 通道等于 houju_hora）"),
    ("agari_riichi_val_n", 1, "i2", "立直和了点数的有效次数：agari_riichi_val_sum 实际累计的次数（天凤与 A 通道等于 agari_riichi）"),
    ("agari_open_val_n", 1, "i2", "副露和了点数的有效次数：agari_open_val_sum 实际累计的次数（天凤与 A 通道等于 agari_open）"),
    ("n_oya_desig", 6, "i2", "诊断：本家是亲家、且亲家第一个 tsumo 是转换工具指定的牌（不是真实摸牌）的小局数；这些小局里亲家没有“摸牌之前的 13 枚状态”，"
                             "首达时刻（t3…t0 各列）里亲家的第 0 巡观测记为缺失"),
]

NCOL_T = T.NCOL
NAMES: list[str] = list(T.NAMES) + [c[0] for c in _NEW]
GROUP: np.ndarray = np.concatenate([T.GROUP, np.array([c[1] for c in _NEW], np.int8)])
DTYPE: list[str] = list(T.DTYPE) + [c[2] for c in _NEW]
DESC: list[str] = list(T.DESC) + [c[3] for c in _NEW]
NCOL = len(NAMES)
INDEX = {n: i for i, n in enumerate(NAMES)}
assert len(INDEX) == NCOL
assert all(NAMES[i] == T.NAMES[i] for i in range(NCOL_T))

COL_DTYPE_NP = dict(T.COL_DTYPE_NP)

# 给 Numba 用的整数常量 X_<大写列名>（前 NCOL_T 个与天凤的相同）
for _i, _n in enumerate(NAMES):
    globals()["X_" + _n.upper()] = _i
X_DG0 = T.X_DG0
X_SH6_N = T.X_SH6_N
X_T3_N = T.X_T3_N
X_T_BLOCK = T.X_T_BLOCK
ITEMS = T.ITEMS
ITEM_TOTAL = T.ITEM_TOTAL
ITEM_OYA = T.ITEM_OYA
ITEM_S = T.ITEM_S
ITEM_R1 = T.ITEM_R1
SH_TURNS = T.SH_TURNS
DG_FIELDS = T.DG_FIELDS

# 点数类的四对（点数合计列，有效次数列，天凤口径的次数列）
VAL_PAIRS = [("agari_val_sum", "agari_val_n", "agari"), ("houju_val_sum", "houju_val_n", "houju_hora"),
             ("agari_riichi_val_sum", "agari_riichi_val_n", "agari_riichi"),
             ("agari_open_val_sum", "agari_open_val_n", "agari_open")]


def col(name: str) -> int:
    return INDEX[name]


def describe_rows() -> list[dict]:
    return [dict(col=i, name=NAMES[i], group=int(GROUP[i]), dtype=DTYPE[i], definition=DESC[i],
                 source="天凤 DEC-1 同一列" if i < NCOL_T else "MS-3 追加") for i in range(NCOL)]


def extend_tenhou_sums(sums: np.ndarray) -> np.ndarray:
    """把天凤口径的列合计（最后一维长 NCOL_T）补成本表的列：有效次数 = 对应次数列，n_oya_desig = 0。"""
    s = np.asarray(sums)
    if s.shape[-1] == NCOL:
        return s
    assert s.shape[-1] == NCOL_T
    out = np.zeros(s.shape[:-1] + (NCOL,), np.float64)
    out[..., :NCOL_T] = s
    for _, nn, cnt in VAL_PAIRS:
        out[..., INDEX[nn]] = s[..., T.INDEX[cnt]]
    return out
