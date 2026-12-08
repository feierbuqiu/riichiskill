"""向听数用的查表：花色表与字牌表（精确定义，含每种牌至多 4 枚的上限）。

精确定义
--------
设手牌里未副露的部分有 3k+1 或 3k+2 枚（k = 4 − 副露组数）。「完整手牌」H 是 k 组面子（顺子或刻子）
加 1 对雀头，共 3k+2 枚，每种牌至多 4 枚。手牌与 H 的重合枚数 = Σ_t min(H_t, c_t)。

    一般形向听数 = 3k + 1 − max_H 重合枚数        （−1 表示已和了，0 表示听牌）

这个定义里每种牌 4 枚的上限是硬约束：需要第 5 枚才能凑成的形不算数。

表的内容
--------
SUIT[code, a*2+b]：一门花色里，手牌枚数为 c_0..c_8（code = Σ c_i·5^i），
取 a 个面子（0..4）和 b 个雀头（0..1）时的最大重合枚数。
HONOR[code, a*2+b]：字牌 7 种（只有刻子和雀头），同样含义。

花色表用逐个牌位的动态规划建成：状态是「前两个牌位起头的顺子数 (u, v)、已取面子数 a、已取雀头数 b」，
约束是每个牌位被覆盖的总枚数 ≤ 4。花色表只填「枚数合计 ≤ 14」的格子（一手牌最多 14 枚）。
"""
from __future__ import annotations

import numpy as np
from numba import njit

SUIT_SIZE = 5 ** 9      # 1,953,125
HONOR_SIZE = 5 ** 7     # 78,125
MAX_TILES = 14

POW5 = np.array([5 ** i for i in range(9)], dtype=np.int64)


@njit(cache=True)
def _suit_layer(src, dst, c, pos):
    """DP 的一层：在牌位 pos（0..8）上，手牌有 c 枚，从 src 状态转移到 dst 状态。
    状态下标 = ((u*5 + v)*5 + a)*2 + b；u、v 分别是 pos−1、pos−2 起头的顺子数。取值 −1 表示不可达。
    """
    for i in range(250):
        dst[i] = -1
    smax_all = 4 if pos <= 6 else 0      # 牌位 7、8 不能起头顺子
    for u in range(5):
        for v in range(5 - u):
            for a in range(5):
                for b in range(2):
                    cur = src[((u * 5 + v) * 5 + a) * 2 + b]
                    if cur < 0:
                        continue
                    smax = smax_all
                    if smax > 4 - u - v:
                        smax = 4 - u - v
                    for s in range(smax + 1):
                        base = s + u + v
                        for t in range(2):
                            h3 = base + 3 * t
                            if h3 > 4:
                                continue
                            for p in range(2):
                                h = h3 + 2 * p
                                if h > 4:
                                    continue
                                nb = b + p
                                if nb > 1:
                                    continue
                                na = a + s + t
                                if na > 4:
                                    continue
                                gain = h if h < c else c
                                val = cur + gain
                                nidx = ((s * 5 + u) * 5 + na) * 2 + nb
                                if val > dst[nidx]:
                                    dst[nidx] = val


@njit(cache=True)
def build_suit_table():
    """建花色表，形状 (5**9, 10)，int8。只填合计 ≤ 14 枚的格子，其余为 0。"""
    tab = np.zeros((SUIT_SIZE, 10), np.int8)
    D = np.full((10, 250), -1, np.int8)
    D[0, 0] = 0
    digits = np.zeros(9, np.int64)
    tot = np.zeros(10, np.int64)
    code_prefix = np.zeros(10, np.int64)
    pw = np.empty(9, np.int64)
    for i in range(9):
        pw[i] = 5 ** i
    d = 0
    digits[0] = -1
    while d >= 0:
        digits[d] += 1
        c = digits[d]
        if c > 4 or tot[d] + c > MAX_TILES:
            d -= 1
            continue
        _suit_layer(D[d], D[d + 1], c, d)
        if d == 8:
            code = code_prefix[8] + c * pw[8]
            for j in range(10):
                tab[code, j] = D[9, j]       # 终态 u=v=0，下标 = a*2+b
        else:
            tot[d + 1] = tot[d] + c
            code_prefix[d + 1] = code_prefix[d] + c * pw[d]
            d += 1
            digits[d] = -1
    return tab


@njit(cache=True)
def build_honor_table():
    """建字牌表，形状 (5**7, 10)，int8。"""
    tab = np.zeros((HONOR_SIZE, 10), np.int8)
    cur = np.empty(10, np.int16)
    nxt = np.empty(10, np.int16)
    for code in range(HONOR_SIZE):
        x = code
        for j in range(10):
            cur[j] = -1
        cur[0] = 0
        for _ in range(7):
            c = x % 5
            x //= 5
            for j in range(10):
                nxt[j] = cur[j]
            for a in range(5):
                for b in range(2):
                    v = cur[a * 2 + b]
                    if v < 0:
                        continue
                    if a + 1 <= 4:
                        val = v + (3 if c > 3 else c)
                        if val > nxt[(a + 1) * 2 + b]:
                            nxt[(a + 1) * 2 + b] = val
                    if b == 0:
                        val = v + (2 if c > 2 else c)
                        if val > nxt[a * 2 + 1]:
                            nxt[a * 2 + 1] = val
            for j in range(10):
                cur[j] = nxt[j]
        for j in range(10):
            tab[code, j] = cur[j] if cur[j] > 0 else 0
    return tab


_TABLES: tuple[np.ndarray, np.ndarray] | None = None


def get_tables() -> tuple[np.ndarray, np.ndarray]:
    """返回 (花色表, 字牌表)。第一次调用时建表（约几秒），之后复用。"""
    global _TABLES
    if _TABLES is None:
        _TABLES = (build_suit_table(), build_honor_table())
    return _TABLES
