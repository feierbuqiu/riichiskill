"""向听数的暴力核对器：直接按定义穷举，不用查表，不依赖 `mahjong` 库。只用于测试和核对，很慢。

一般形：枚举所有「k 组面子（顺子或刻子，可重复）+ 1 对雀头」的完整手牌 H（每种牌至多 4 枚），
取手牌与 H 的最大重合枚数 Σ_t min(H_t, c_t)；向听数 = 3k + 1 − 最大重合。
七对子：取 7 个不同的牌种做对子，重合 = 这 7 种各 min(2, c_t) 之和的最大值；向听数 = 13 − 重合。
国士：13 种幺九牌各一枚加其中一种再一枚；重合 = Σ min(1, c_t) + [有某种幺九牌 ≥ 2 枚]；向听数 = 13 − 重合。
"""
from __future__ import annotations

import numpy as np
from numba import njit


def _build_sets():
    set_t = -np.ones((55, 3), np.int64)
    set_m = np.zeros((55, 3), np.int64)
    n = 0
    for suit in range(3):                       # 顺子
        for r in range(7):
            base = suit * 9 + r
            for j in range(3):
                set_t[n, j] = base + j
                set_m[n, j] = 1
            n += 1
    for t in range(34):                         # 刻子
        set_t[n, 0] = t
        set_m[n, 0] = 3
        n += 1
    assert n == 55
    return set_t, set_m


SET_T, SET_M = _build_sets()


@njit(cache=True)
def _best_pair_gain(counts, H):
    best = -1
    for t in range(34):
        if H[t] + 2 <= 4:
            c = counts[t]
            a = H[t] + 2
            b = H[t]
            g = (a if a < c else c) - (b if b < c else c)
            if g > best:
                best = g
    return best


@njit(cache=True)
def _oracle_max_overlap(counts, k, set_t, set_m):
    """k 组面子 + 1 对雀头的完整手牌与手牌的最大重合枚数（每种牌 ≤ 4 枚）。"""
    H = np.zeros(34, np.int64)
    cur = np.zeros(k + 1, np.int64)
    gain_at = np.zeros(k + 1, np.int64)
    if k == 0:
        return _best_pair_gain(counts, H)
    best = -1
    ov = 0
    d = 0
    cur[0] = -1
    while d >= 0:
        if d == k:
            g = _best_pair_gain(counts, H)
            if g >= 0 and ov + g > best:
                best = ov + g
            d -= 1
            # 撤销深度 d 上的面子
            s = cur[d]
            for j in range(3):
                t = set_t[s, j]
                if t >= 0:
                    H[t] -= set_m[s, j]
            ov -= gain_at[d]
            continue
        s = cur[d] + 1
        found = False
        while s < 55:
            ok = True
            for j in range(3):
                t = set_t[s, j]
                if t >= 0 and H[t] + set_m[s, j] > 4:
                    ok = False
                    break
            if ok:
                found = True
                break
            s += 1
        if not found:
            d -= 1
            if d >= 0:
                s = cur[d]
                for j in range(3):
                    t = set_t[s, j]
                    if t >= 0:
                        H[t] -= set_m[s, j]
                ov -= gain_at[d]
            continue
        cur[d] = s
        g = 0
        for j in range(3):
            t = set_t[s, j]
            if t >= 0:
                m = set_m[s, j]
                c = counts[t]
                a = H[t] + m
                b = H[t]
                g += (a if a < c else c) - (b if b < c else c)
                H[t] += m
        gain_at[d] = g
        ov += g
        d += 1
        if d < k:
            cur[d] = s - 1       # 面子按下标不降地取：下一层从 s 开始
    return best


def oracle_regular(counts, n_meld: int = 0) -> int:
    c = np.ascontiguousarray(counts, dtype=np.int64)
    k = 4 - n_meld
    return 3 * k + 1 - int(_oracle_max_overlap(c, k, SET_T, SET_M))


def oracle_chiitoitsu(counts) -> int:
    v = sorted((min(2, int(x)) for x in counts), reverse=True)
    return 13 - sum(v[:7])


def oracle_kokushi(counts) -> int:
    orphans = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33]
    ov = sum(min(1, int(counts[t])) for t in orphans)
    ov += 1 if any(int(counts[t]) >= 2 for t in orphans) else 0
    return 13 - ov


def oracle_shanten(counts, n_meld: int = 0) -> int:
    s = oracle_regular(counts, n_meld)
    if n_meld == 0:
        s = min(s, oracle_chiitoitsu(counts), oracle_kokushi(counts))
    return s
