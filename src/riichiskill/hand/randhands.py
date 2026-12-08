"""随机手牌生成器（测试与核对用）：覆盖 13 枚和 14 枚（副露后相应枚数）、0 到 4 组副露、各种向听数。

六种生成方式等概率混合：
  0 整副牌随机抽（大多是 3–6 向听）
  1 近和了：先随机凑一副「k 组面子 + 雀头」的完整手牌，再随机换掉 0–4 枚
  2 集中花色：只从一门花色或两门花色（可能带字牌）里抽，容易出现复杂拆法
  3 多枚同种：先放若干个 3 枚或 4 枚的牌种，再随机补
  4 七对子型：4–7 对不同的对子，再随机补
  5 国士型：9–13 种幺九牌各一枚（可能带一对），再随机补
每手牌都满足：每种 0..4 枚；未副露枚数 = 13−3m 或 14−3m。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .oracle import SET_M, SET_T

N_MODES = 6


@njit(cache=True)
def _fill_random(cnt, need, lo, hi):
    """在类型 [lo, hi) 里随机补 need 枚（每种 ≤ 4）。池子不够时返回实际没补上的枚数。"""
    free = 0
    for t in range(lo, hi):
        free += 4 - cnt[t]
    if free < need:
        return need - free
    while need > 0:
        t = np.random.randint(lo, hi)
        if cnt[t] < 4:
            cnt[t] += 1
            need -= 1
    return 0


@njit(cache=True)
def _total(cnt):
    s = 0
    for t in range(34):
        s += cnt[t]
    return s


@njit(cache=True)
def _remove_random(cnt, k):
    """随机拿掉 k 枚（按枚数加权）。"""
    for _ in range(k):
        tot = _total(cnt)
        if tot == 0:
            return
        r = np.random.randint(0, tot)
        acc = 0
        for t in range(34):
            acc += cnt[t]
            if r < acc:
                cnt[t] -= 1
                break


@njit(cache=True)
def _gen_one(cnt, ntile, mode, k, set_t, set_m):
    for t in range(34):
        cnt[t] = 0
    if mode == 0:
        _fill_random(cnt, ntile, 0, 34)
    elif mode == 1:
        # 随机完整手牌：k 组面子 + 雀头
        placed = 0
        tries = 0
        while placed < k and tries < 200:
            tries += 1
            if np.random.random() < 0.65:
                s = np.random.randint(0, 21)
            else:
                s = np.random.randint(21, 55)
            ok = True
            for j in range(3):
                t = set_t[s, j]
                if t >= 0 and cnt[t] + set_m[s, j] > 4:
                    ok = False
            if ok:
                for j in range(3):
                    t = set_t[s, j]
                    if t >= 0:
                        cnt[t] += set_m[s, j]
                placed += 1
        tries = 0
        while tries < 100:
            tries += 1
            t = np.random.randint(0, 34)
            if cnt[t] + 2 <= 4:
                cnt[t] += 2
                break
        # 把枚数调到 ntile（完整手牌是 3k+2 枚）
        extra = _total(cnt) - ntile
        if extra > 0:
            _remove_random(cnt, extra)
        elif extra < 0:
            _fill_random(cnt, -extra, 0, 34)
        # 随机换掉 r 枚
        r = np.random.randint(0, 5)
        for _ in range(r):
            _remove_random(cnt, 1)
            _fill_random(cnt, 1, 0, 34)
    elif mode == 2:
        u = np.random.random()
        if u < 0.5:
            lo = 9 * np.random.randint(0, 3)
            _fill_random(cnt, ntile, lo, lo + 9)
        elif u < 0.8:
            a = np.random.randint(0, 3)
            b = (a + 1 + np.random.randint(0, 2)) % 3
            # 两门花色：先在 a 门里放一半，再在 b 门里放另一半
            n1 = np.random.randint(ntile // 2, ntile + 1)
            rest = _fill_random(cnt, n1, 9 * a, 9 * a + 9)
            rest += _fill_random(cnt, ntile - n1, 9 * b, 9 * b + 9)
            if rest > 0:
                _fill_random(cnt, rest, 0, 34)
        else:
            lo = 9 * np.random.randint(0, 3)
            n1 = np.random.randint(ntile // 2, ntile + 1)
            rest = _fill_random(cnt, n1, lo, lo + 9)
            rest += _fill_random(cnt, ntile - n1, 27, 34)
            if rest > 0:
                _fill_random(cnt, rest, 0, 34)
    elif mode == 3:
        j = np.random.randint(1, 5)
        left = ntile
        for _ in range(j):
            t = np.random.randint(0, 34)
            c = 3 + np.random.randint(0, 2)
            put = c - cnt[t]
            if put > left:
                put = left
            if put > 0:
                cnt[t] += put
                left -= put
        _fill_random(cnt, left, 0, 34)
    elif mode == 4:
        p = np.random.randint(4, 8)
        left = ntile
        for _ in range(p):
            for _try in range(20):
                t = np.random.randint(0, 34)
                if cnt[t] == 0:
                    put = 2 if left >= 2 else left
                    cnt[t] += put
                    left -= put
                    break
        _fill_random(cnt, left, 0, 34)
    else:
        q = np.random.randint(9, 14)
        left = ntile
        orphans = np.array([0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33])
        for i in range(13):                    # 打乱幺九牌的顺序
            j2 = np.random.randint(i, 13)
            tmp = orphans[i]
            orphans[i] = orphans[j2]
            orphans[j2] = tmp
        for i in range(q):
            if left > 0:
                cnt[orphans[i]] += 1
                left -= 1
        if np.random.random() < 0.5 and left > 0:
            cnt[orphans[np.random.randint(0, q)]] += 1
            left -= 1
        _fill_random(cnt, left, 0, 34)


@njit(cache=True)
def _gen_batch(n, seed, set_t, set_m, out_counts, out_meld, out_mode):
    np.random.seed(seed)
    for i in range(n):
        mode = np.random.randint(0, 6)
        m = np.random.randint(0, 5)
        ntile = 13 - 3 * m + np.random.randint(0, 2)
        _gen_one(out_counts[i], ntile, mode, 4 - m, set_t, set_m)
        out_meld[i] = m
        out_mode[i] = mode


def random_hands(n: int, seed: int):
    """返回 (counts uint8[n,34], n_meld int8[n], mode int8[n])。同一 seed 得到同一批手牌。"""
    counts = np.zeros((n, 34), np.uint8)
    meld = np.zeros(n, np.int8)
    mode = np.zeros(n, np.int8)
    _gen_batch(n, seed, SET_T, SET_M, counts, meld, mode)
    return counts, meld, mode
