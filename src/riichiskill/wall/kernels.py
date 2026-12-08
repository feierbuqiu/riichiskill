"""牌山重建的数值内核（Numba）：MT19937（init_by_array）、SHA-512（固定 128 字节输入）、洗牌。

全部用 uint64 做 32 位或 64 位的回绕运算；Numba 里 uint64 与 int64 混合会变成 float64，所以所有常数和循环变量
参与运算前都显式转成 np.uint64。SHA-512 的常数不手抄，由素数的平方根、立方根小数部分用整数算法现算，
并由测试与 hashlib 对照。
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

U64 = np.uint64
M32 = U64(0xFFFFFFFF)
MASK64_PY = (1 << 64) - 1

# ---------------------------------------------------------------- SHA-512 常数（现算）


def _first_primes(n: int) -> list[int]:
    out: list[int] = []
    c = 2
    while len(out) < n:
        if all(c % p for p in out if p * p <= c):
            out.append(c)
        c += 1
    return out


def _icbrt(n: int) -> int:
    lo, hi = 0, 1 << ((n.bit_length() + 2) // 3 + 1)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** 3 <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


_PR = _first_primes(80)
SHA_K = np.array([_icbrt(p << 192) & MASK64_PY for p in _PR], dtype=np.uint64)       # 立方根小数部分的前 64 位
SHA_H0 = np.array([math.isqrt(p << 128) & MASK64_PY for p in _PR[:8]], dtype=np.uint64)  # 平方根小数部分的前 64 位

_ALL1 = U64(0xFFFFFFFFFFFFFFFF)
_S1, _S6, _S7, _S8, _S19 = U64(1), U64(6), U64(7), U64(8), U64(19)
_S3, _S14, _S18, _S28, _S34, _S39, _S41 = U64(3), U64(14), U64(18), U64(28), U64(34), U64(39), U64(41)
_S45, _S56, _S61, _S63, _S64 = U64(45), U64(56), U64(61), U64(63), U64(64)
_S32 = U64(32)


@njit(cache=True, inline="always")
def _rotr(x, n):
    return (x >> n) | (x << (_S64 - n))


@njit(cache=True)
def sha512_compress(h, w):
    """一次 SHA-512 压缩函数。h 是 8 个 uint64 的链值（原地更新），w 是 80 个 uint64 的消息调度数组（前 16 个已填）。"""
    for t in range(16, 80):
        x = w[t - 15]
        s0 = _rotr(x, _S1) ^ _rotr(x, _S8) ^ (x >> _S7)
        y = w[t - 2]
        s1 = _rotr(y, _S19) ^ _rotr(y, _S61) ^ (y >> _S6)
        w[t] = w[t - 16] + s0 + w[t - 7] + s1
    a = h[0]
    b = h[1]
    c = h[2]
    d = h[3]
    e = h[4]
    f = h[5]
    g = h[6]
    hh = h[7]
    for t in range(80):
        big1 = _rotr(e, _S14) ^ _rotr(e, _S18) ^ _rotr(e, _S41)
        ch = (e & f) ^ ((e ^ _ALL1) & g)
        t1 = hh + big1 + ch + SHA_K[t] + w[t]
        big0 = _rotr(a, _S28) ^ _rotr(a, _S34) ^ _rotr(a, _S39)
        maj = (a & b) ^ (a & c) ^ (b & c)
        t2 = big0 + maj
        hh = g
        g = f
        f = e
        e = d + t1
        d = c
        c = b
        b = a
        a = t1 + t2
    h[0] += a
    h[1] += b
    h[2] += c
    h[3] += d
    h[4] += e
    h[5] += f
    h[6] += g
    h[7] += hh


@njit(cache=True, inline="always")
def _bswap32(x):
    """x < 2^32 的字节序颠倒。"""
    return (((x & U64(0xFF)) << U64(24)) | ((x & U64(0xFF00)) << U64(8)) | ((x >> U64(8)) & U64(0xFF00))
            | (x >> U64(24)))


@njit(cache=True)
def rnd_from_src(src, rnd, w, h):
    """src：288 个 32 位数（存在 uint64 里）；rnd：输出 144 个 32 位数。
    每 32 个数按小端字节拼成 128 字节，做 SHA-512，64 字节摘要按小端读成 16 个 32 位数。"""
    for blk in range(9):
        base = blk * 32
        for i in range(16):
            w[i] = (_bswap32(src[base + 2 * i]) << _S32) | _bswap32(src[base + 2 * i + 1])
        for i in range(8):
            h[i] = SHA_H0[i]
        sha512_compress(h, w)
        # 第二个分组：填充 0x80、零、128 位长度（1024 比特）
        w[0] = U64(0x8000000000000000)
        for i in range(1, 15):
            w[i] = U64(0)
        w[15] = U64(1024)
        sha512_compress(h, w)
        for i in range(8):
            rnd[blk * 16 + 2 * i] = _bswap32(h[i] >> _S32)
            rnd[blk * 16 + 2 * i + 1] = _bswap32(h[i] & M32)


# ---------------------------------------------------------------- MT19937

_MAG = U64(0x9908B0DF)
_UPPER = U64(0x80000000)
_LOWER = U64(0x7FFFFFFF)
_S11, _S15, _S30 = U64(11), U64(15), U64(30)
_C1812433253 = U64(1812433253)
_C1664525 = U64(1664525)
_C1566083941 = U64(1566083941)


@njit(cache=True)
def mt_init_by_array(mt, key, nkey):
    """标准 mt19937ar.c 的 init_by_array；mt 是 624 个 uint64（值 < 2^32），key 是 nkey 个 32 位数。"""
    mt[0] = U64(19650218)
    for j in range(1, 624):
        prev = mt[j - 1]
        mt[j] = (_C1812433253 * (prev ^ (prev >> _S30)) + U64(j)) & M32
    i = 1
    j = 0
    k = 624 if 624 > nkey else nkey
    for _ in range(k):
        prev = mt[i - 1]
        mt[i] = ((mt[i] ^ ((prev ^ (prev >> _S30)) * _C1664525)) + U64(key[j]) + U64(j)) & M32
        i += 1
        j += 1
        if i >= 624:
            mt[0] = mt[623]
            i = 1
        if j >= nkey:
            j = 0
    for _ in range(623):
        prev = mt[i - 1]
        mt[i] = ((mt[i] ^ ((prev ^ (prev >> _S30)) * _C1566083941)) - U64(i)) & M32
        i += 1
        if i >= 624:
            mt[0] = mt[623]
            i = 1
    mt[0] = _UPPER


@njit(cache=True)
def _mt_regen(mt):
    for kk in range(227):
        y = (mt[kk] & _UPPER) | (mt[kk + 1] & _LOWER)
        mt[kk] = mt[kk + 397] ^ (y >> _S1) ^ ((y & _S1) * _MAG)
    for kk in range(227, 623):
        y = (mt[kk] & _UPPER) | (mt[kk + 1] & _LOWER)
        mt[kk] = mt[kk - 227] ^ (y >> _S1) ^ ((y & _S1) * _MAG)
    y = (mt[623] & _UPPER) | (mt[0] & _LOWER)
    mt[623] = mt[396] ^ (y >> _S1) ^ ((y & _S1) * _MAG)


@njit(cache=True)
def mt_fill(mt, pos, out, n):
    """从 MT 流里顺次取 n 个 32 位输出写进 out[0:n]。pos 是长度 1 的 int64 数组，记录下一个输出在 mt 里的下标
    （初始化之后应为 624，表示要先整块重生）。"""
    p = pos[0]
    for i in range(n):
        if p >= 624:
            _mt_regen(mt)
            p = 0
        y = mt[p]
        p += 1
        y ^= y >> _S11
        y ^= (y << U64(7)) & U64(0x9D2C5680)
        y ^= (y << _S15) & U64(0xEFC60000)
        y ^= y >> _S18
        out[i] = y & M32
    pos[0] = p


# ---------------------------------------------------------------- 洗牌

@njit(cache=True)
def shuffle_wall(rnd, wall):
    """低位到高位的 Fisher–Yates：wall 先是 0..135，i = 0..134 时与 i + rnd[i] % (136 − i) 交换。"""
    for i in range(136):
        wall[i] = i
    for i in range(135):
        j = i + np.int64(rnd[i] % U64(136 - i))
        tmp = wall[i]
        wall[i] = wall[j]
        wall[j] = tmp


@njit(cache=True)
def rebuild_walls_kernel(key, nkey, n_kyoku, walls, dice, mt, pos, src, rnd, w80, h8):
    """用一个对局的种子重建前 n_kyoku 局的牌山（每局顺次消耗 MT 流里的 288 个数）。
    walls：(n_kyoku, 136) uint8 输出；dice：(n_kyoku, 2) uint8 输出。其余参数是草稿数组，由调用者提供以便复用。"""
    mt_init_by_array(mt, key, nkey)
    pos[0] = 624
    for k in range(n_kyoku):
        mt_fill(mt, pos, src, 288)
        rnd_from_src(src, rnd, w80, h8)
        shuffle_wall(rnd, walls[k])
        dice[k, 0] = np.uint8(rnd[135] % U64(6))
        dice[k, 1] = np.uint8(rnd[136] % U64(6))


class Scratch:
    """内核的草稿数组。一个进程建一份，反复使用。"""

    def __init__(self):
        self.mt = np.zeros(624, np.uint64)
        self.pos = np.zeros(1, np.int64)
        self.src = np.zeros(288, np.uint64)
        self.rnd = np.zeros(144, np.uint64)
        self.w80 = np.zeros(80, np.uint64)
        self.h8 = np.zeros(8, np.uint64)
