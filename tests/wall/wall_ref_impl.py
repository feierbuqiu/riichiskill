"""牌山重建的纯 Python 参考实现（标准库 hashlib + 自己写的 MT19937），与 Numba 内核逐位对照用。
写法刻意不同于内核：用 Python 大整数、hashlib、struct，不共用任何代码。"""
from __future__ import annotations

import hashlib
import struct


class MT19937:
    def __init__(self):
        self.mt = [0] * 624
        self.i = 625

    def init_genrand(self, s: int):
        mt = self.mt
        mt[0] = s & 0xFFFFFFFF
        for j in range(1, 624):
            mt[j] = (1812433253 * (mt[j - 1] ^ (mt[j - 1] >> 30)) + j) & 0xFFFFFFFF
        self.i = 624

    def init_by_array(self, key):
        self.init_genrand(19650218)
        mt = self.mt
        i, j, n = 1, 0, len(key)
        for _ in range(max(624, n)):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525)) + key[j] + j) & 0xFFFFFFFF
            i += 1
            j += 1
            if i >= 624:
                mt[0] = mt[623]
                i = 1
            if j >= n:
                j = 0
        for _ in range(623):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941)) - i) & 0xFFFFFFFF
            i += 1
            if i >= 624:
                mt[0] = mt[623]
                i = 1
        mt[0] = 0x80000000
        self.i = 624

    def gen(self) -> int:
        mt = self.mt
        if self.i >= 624:
            for k in range(624):
                y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7FFFFFFF)
                mt[k] = mt[(k + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.i = 0
        y = mt[self.i]
        self.i += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF


def rnd_from_mt(mt: MT19937) -> list[int]:
    src = [mt.gen() for _ in range(288)]
    rnd: list[int] = []
    for b in range(9):
        chunk = struct.pack("<32I", *src[b * 32:(b + 1) * 32])
        rnd += struct.unpack("<16I", hashlib.sha512(chunk).digest())
    return rnd


def shuffle(rnd: list[int]) -> list[int]:
    w = list(range(136))
    for i in range(135):
        j = i + rnd[i] % (136 - i)
        w[i], w[j] = w[j], w[i]
    return w


def walls_ref(key, n_kyoku: int):
    """返回 (walls 列表, dice 列表)。"""
    mt = MT19937()
    mt.init_by_array([int(x) for x in key])
    walls, dice = [], []
    for _ in range(n_kyoku):
        rnd = rnd_from_mt(mt)
        walls.append(shuffle(rnd))
        dice.append((rnd[135] % 6, rnd[136] % 6))
    return walls, dice
