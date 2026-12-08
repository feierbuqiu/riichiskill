"""向听数、有效进张、听牌面、各打法的向听数（Numba 实现，表驱动，精确）。

输入约定
--------
counts：长度 34 的整数数组，下标是 type34（赤五并入五），每个元素 0..4，是手牌里**未副露部分**的枚数。
n_meld：已副露的面子数（吃、碰、杠各算一组，0..4）。未副露部分应有 13−3m（打牌后）或 14−3m（摸牌后）枚。
有副露时只算一般形；无副露时取一般形、七对子、国士无双三者的最小值。−1 表示已和了，0 表示听牌。

定义（与 `_tables.py` 开头一致）：一般形向听数 = 3k+1 − 最大重合枚数，k = 4 − n_meld；
和牌型 H 里每种牌至多 4 枚。副露里的牌不计入这个 4 枚上限（输入里只有副露组数）。

有效进张：对 3k+1 枚的手牌，摸进第 t 种牌（手里已有 4 枚的不可能摸到）之后，
14−3m 枚的手牌的向听数比现在小，就记 t 为有效进张。
听牌面：摸进第 t 种牌之后和了（向听数 = −1）。只看牌形，不判役；手里已有 4 枚的牌种不算。

下面带下划线的函数是给别的 Numba 函数调用的内核（要自己传表和草稿数组）；不带下划线的 Python 函数做了输入检查。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ._tables import get_tables

NOT_IN_HAND = 99          # discard_shanten 里「这种牌不在手里」的占位值
NA = 99                   # 某一形不适用时的占位值（有副露时没有七对子和国士）


# ---------------------------------------------------------------------------
# 内核
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def _merge(A, B, C, k):
    """(最大, 加) 卷积：C[a*2+b] = max over a0+a1=a, b0+b1=b of A[a0*2+b0] + B[a1*2+b1]，a = 0..k。"""
    for a in range(k + 1):
        best0 = -1000
        best1 = -1000
        for a0 in range(a + 1):
            a1 = a - a0
            x0 = A[a0 * 2]
            x1 = A[a0 * 2 + 1]
            y0 = B[a1 * 2]
            y1 = B[a1 * 2 + 1]
            v0 = x0 + y0
            if v0 > best0:
                best0 = v0
            v1 = x1 + y0
            w1 = x0 + y1
            if w1 > v1:
                v1 = w1
            if v1 > best1:
                best1 = v1
        C[a * 2] = best0
        C[a * 2 + 1] = best1


@njit(cache=True, nogil=True)
def _regular_from_rows(r0, r1, r2, rh, k, scratch):
    """四个分组（万、筒、索、字）的表行 → 一般形的最大重合枚数。scratch 形状 (2, 10)，int16。"""
    m01 = scratch[0]
    m012 = scratch[1]
    _merge(r0, r1, m01, k)
    _merge(m01, r2, m012, k)
    best = -1000
    for ah in range(k + 1):
        e0 = m012[(k - ah) * 2]
        e1 = m012[(k - ah) * 2 + 1]
        v = e0 + rh[ah * 2 + 1]
        if v > best:
            best = v
        v = e1 + rh[ah * 2]
        if v > best:
            best = v
    return best


@njit(cache=True, nogil=True)
def _suit_code(counts, base):
    code = 0
    for i in range(8, -1, -1):
        code = code * 5 + counts[base + i]
    return code


@njit(cache=True, nogil=True)
def _honor_code(counts):
    code = 0
    for i in range(33, 26, -1):
        code = code * 5 + counts[i]
    return code


@njit(cache=True, nogil=True)
def _regular_shanten(counts, n_meld, suit_tab, hon_tab, scratch):
    k = 4 - n_meld
    c0 = _suit_code(counts, 0)
    c1 = _suit_code(counts, 9)
    c2 = _suit_code(counts, 18)
    ch = _honor_code(counts)
    best = _regular_from_rows(suit_tab[c0], suit_tab[c1], suit_tab[c2], hon_tab[ch], k, scratch)
    return 3 * k + 1 - best


@njit(cache=True, nogil=True)
def _chiitoitsu_shanten(counts):
    pairs = 0
    kinds = 0
    for t in range(34):
        c = counts[t]
        if c >= 1:
            kinds += 1
            if c >= 2:
                pairs += 1
    if pairs >= 7:
        return -1
    s = 6 - pairs
    if kinds < 7:
        s += 7 - kinds
    return s


@njit(cache=True, nogil=True)
def _kokushi_shanten(counts):
    kinds = 0
    dup = 0
    for i in range(3):
        for j in range(0, 9, 8):
            c = counts[i * 9 + j]
            if c >= 1:
                kinds += 1
                if c >= 2:
                    dup = 1
    for t in range(27, 34):
        c = counts[t]
        if c >= 1:
            kinds += 1
            if c >= 2:
                dup = 1
    return 13 - kinds - dup


@njit(cache=True, nogil=True)
def _shanten(counts, n_meld, suit_tab, hon_tab, scratch):
    """向听数：有副露只算一般形；无副露取三形最小。"""
    s = _regular_shanten(counts, n_meld, suit_tab, hon_tab, scratch)
    if n_meld == 0:
        s2 = _chiitoitsu_shanten(counts)
        if s2 < s:
            s = s2
        s3 = _kokushi_shanten(counts)
        if s3 < s:
            s = s3
    return s


@njit(cache=True, nogil=True)
def _effective_into(counts, n_meld, suit_tab, hon_tab, scratch, flags):
    """有效进张标记写入 flags（uint8[34]）；返回当前手牌（3k+1 枚）的向听数。
    函数内会临时给 counts[t] 加 1 再还原。"""
    s0 = _shanten(counts, n_meld, suit_tab, hon_tab, scratch)
    for t in range(34):
        c = counts[t]
        if c >= 4:
            flags[t] = 0
            continue
        counts[t] = c + 1
        s1 = _shanten(counts, n_meld, suit_tab, hon_tab, scratch)
        counts[t] = c
        flags[t] = 1 if s1 < s0 else 0
    return s0


@njit(cache=True, nogil=True)
def _winning_into(counts, n_meld, suit_tab, hon_tab, scratch, flags):
    """听牌面标记写入 flags（uint8[34]）；返回当前手牌（3k+1 枚）的向听数。非听牌时全 0。"""
    s0 = _shanten(counts, n_meld, suit_tab, hon_tab, scratch)
    for t in range(34):
        flags[t] = 0
    if s0 != 0:
        return s0
    for t in range(34):
        c = counts[t]
        if c >= 4:
            continue
        counts[t] = c + 1
        s1 = _shanten(counts, n_meld, suit_tab, hon_tab, scratch)
        counts[t] = c
        if s1 == -1:
            flags[t] = 1
    return s0


@njit(cache=True, nogil=True)
def _discard_into(counts, n_meld, suit_tab, hon_tab, scratch, out):
    """14−3m 枚的手牌：打出第 t 种牌之后的向听数写入 out（int8[34]）；不在手里的写 NOT_IN_HAND。"""
    for t in range(34):
        c = counts[t]
        if c == 0:
            out[t] = NOT_IN_HAND
            continue
        counts[t] = c - 1
        out[t] = _shanten(counts, n_meld, suit_tab, hon_tab, scratch)
        counts[t] = c


@njit(cache=True, nogil=True)
def _shanten_batch(counts2d, n_meld1d, suit_tab, hon_tab, out):
    scratch = np.empty((2, 10), np.int16)
    for i in range(counts2d.shape[0]):
        out[i] = _shanten(counts2d[i], n_meld1d[i], suit_tab, hon_tab, scratch)


@njit(cache=True, nogil=True)
def _forms_batch(counts2d, n_meld1d, suit_tab, hon_tab, out):
    """out 形状 (N, 3)：一般形、七对子、国士（不适用写 NA）。"""
    scratch = np.empty((2, 10), np.int16)
    for i in range(counts2d.shape[0]):
        m = n_meld1d[i]
        out[i, 0] = _regular_shanten(counts2d[i], m, suit_tab, hon_tab, scratch)
        if m == 0:
            out[i, 1] = _chiitoitsu_shanten(counts2d[i])
            out[i, 2] = _kokushi_shanten(counts2d[i])
        else:
            out[i, 1] = NA
            out[i, 2] = NA


@njit(cache=True, nogil=True)
def _effective_batch(counts2d, n_meld1d, suit_tab, hon_tab, flags_out, shanten_out):
    scratch = np.empty((2, 10), np.int16)
    work = np.empty(34, np.uint8)
    for i in range(counts2d.shape[0]):
        for t in range(34):
            work[t] = counts2d[i, t]
        shanten_out[i] = _effective_into(work, n_meld1d[i], suit_tab, hon_tab, scratch, flags_out[i])


@njit(cache=True, nogil=True)
def _winning_batch(counts2d, n_meld1d, suit_tab, hon_tab, flags_out, shanten_out):
    scratch = np.empty((2, 10), np.int16)
    work = np.empty(34, np.uint8)
    for i in range(counts2d.shape[0]):
        for t in range(34):
            work[t] = counts2d[i, t]
        shanten_out[i] = _winning_into(work, n_meld1d[i], suit_tab, hon_tab, scratch, flags_out[i])


@njit(cache=True, nogil=True)
def _discard_batch(counts2d, n_meld1d, suit_tab, hon_tab, out):
    scratch = np.empty((2, 10), np.int16)
    work = np.empty(34, np.uint8)
    for i in range(counts2d.shape[0]):
        for t in range(34):
            work[t] = counts2d[i, t]
        _discard_into(work, n_meld1d[i], suit_tab, hon_tab, scratch, out[i])


# ---------------------------------------------------------------------------
# 输入检查与 Python 接口
# ---------------------------------------------------------------------------

def _as_counts(counts) -> np.ndarray:
    a = np.ascontiguousarray(counts, dtype=np.uint8)
    if a.shape[-1] != 34:
        raise ValueError(f"counts 的最后一维应为 34，实际 {a.shape}")
    return a


def check_hand(counts, n_meld: int = 0, expect: str | None = None) -> int:
    """检查一手牌合法：每种 0..4 枚；副露数 0..4；枚数是 13−3m 或 14−3m。返回枚数。
    expect = '13' 或 '14' 时进一步要求枚数是 13−3m 或 14−3m。"""
    a = np.asarray(counts)
    if a.shape != (34,):
        raise ValueError(f"counts 形状应为 (34,)，实际 {a.shape}")
    if a.min() < 0 or a.max() > 4:
        raise ValueError("每种牌的枚数必须在 0..4")
    if not 0 <= n_meld <= 4:
        raise ValueError("副露数必须在 0..4")
    n = int(a.sum())
    if n not in (13 - 3 * n_meld, 14 - 3 * n_meld):
        raise ValueError(f"枚数 {n} 与副露数 {n_meld} 不符（应为 {13 - 3 * n_meld} 或 {14 - 3 * n_meld}）")
    if expect == "13" and n != 13 - 3 * n_meld:
        raise ValueError(f"需要 {13 - 3 * n_meld} 枚的手牌，实际 {n} 枚")
    if expect == "14" and n != 14 - 3 * n_meld:
        raise ValueError(f"需要 {14 - 3 * n_meld} 枚的手牌，实际 {n} 枚")
    return n


def shanten(counts, n_meld: int = 0, check: bool = True) -> int:
    """一手牌的向听数。有副露只算一般形；无副露取一般形、七对子、国士的最小值。"""
    a = _as_counts(counts)
    if check:
        check_hand(a, n_meld)
    st, ht = get_tables()
    scratch = np.empty((2, 10), np.int16)
    return int(_shanten(a, n_meld, st, ht, scratch))


def shanten_forms(counts, n_meld: int = 0, check: bool = True) -> tuple[int, int, int]:
    """(一般形, 七对子, 国士) 各自的向听数；有副露时后两项为 NA（99）。"""
    a = _as_counts(counts)
    if check:
        check_hand(a, n_meld)
    out = np.empty((1, 3), np.int16)
    st, ht = get_tables()
    _forms_batch(a[None, :], np.array([n_meld], np.int8), st, ht, out)
    return int(out[0, 0]), int(out[0, 1]), int(out[0, 2])


def _meld_array(n_meld, n: int) -> np.ndarray:
    m = np.asarray(n_meld)
    if m.ndim == 0:
        m = np.full(n, int(m), dtype=np.int8)
    else:
        m = np.ascontiguousarray(m, dtype=np.int8)
        if m.shape != (n,):
            raise ValueError("n_meld 应为标量或长度 N 的数组")
    if n and (m.min() < 0 or m.max() > 4):
        raise ValueError("副露数必须在 0..4")
    return m


def _batch_counts(counts2d) -> np.ndarray:
    a = _as_counts(counts2d)
    if a.ndim != 2:
        raise ValueError("counts2d 应为 (N, 34)")
    return a


def shanten_many(counts2d, n_meld=0) -> np.ndarray:
    """批量向听数：counts2d 形状 (N, 34)；n_meld 为标量或长度 N 的数组。返回 int8[N]。不做逐手合法性检查。"""
    a = _batch_counts(counts2d)
    m = _meld_array(n_meld, a.shape[0])
    out = np.empty(a.shape[0], np.int8)
    st, ht = get_tables()
    _shanten_batch(a, m, st, ht, out)
    return out


def shanten_forms_many(counts2d, n_meld=0) -> np.ndarray:
    """批量三形向听数，返回 int16[N, 3]（一般形、七对子、国士；不适用为 99）。"""
    a = _batch_counts(counts2d)
    m = _meld_array(n_meld, a.shape[0])
    out = np.empty((a.shape[0], 3), np.int16)
    st, ht = get_tables()
    _forms_batch(a, m, st, ht, out)
    return out


def effective_tiles(counts, n_meld: int = 0, unseen=None, check: bool = True):
    """3k+1 枚手牌的有效进张。

    返回 (flags, shanten, count)：
      flags   uint8[34]，有效进张的牌种标记（手里已有 4 枚的牌种记 0）；
      shanten 当前手牌的向听数；
      count   有效进张的枚数：给了 unseen（长度 34 的未见枚数）就是 Σ flags[t]·unseen[t]，
              没给就按「只知道自己手牌」算，即 Σ flags[t]·(4 − counts[t])。
    """
    a = _as_counts(counts).copy()
    if check:
        check_hand(a, n_meld, expect="13")
    st, ht = get_tables()
    flags = np.zeros(34, np.uint8)
    scratch = np.empty((2, 10), np.int16)
    s0 = int(_effective_into(a, n_meld, st, ht, scratch, flags))
    return flags, s0, _count_tiles(flags, a, unseen)


def winning_tiles(counts, n_meld: int = 0, unseen=None, check: bool = True):
    """3k+1 枚手牌的听牌面（只看牌形，不判役）。返回 (flags, shanten, count)，含义同 effective_tiles。
    手牌不是听牌（向听数 ≠ 0）时 flags 全 0。"""
    a = _as_counts(counts).copy()
    if check:
        check_hand(a, n_meld, expect="13")
    st, ht = get_tables()
    flags = np.zeros(34, np.uint8)
    scratch = np.empty((2, 10), np.int16)
    s0 = int(_winning_into(a, n_meld, st, ht, scratch, flags))
    return flags, s0, _count_tiles(flags, a, unseen)


def _count_tiles(flags: np.ndarray, counts: np.ndarray, unseen) -> int:
    if unseen is None:
        return int((flags.astype(np.int64) * (4 - counts.astype(np.int64))).sum())
    u = np.asarray(unseen, dtype=np.int64)
    if u.shape != (34,):
        raise ValueError("unseen 应为长度 34 的数组")
    return int((flags.astype(np.int64) * u).sum())


def discard_shanten(counts, n_meld: int = 0, check: bool = True) -> np.ndarray:
    """14−3m 枚手牌各种打法的向听数。返回 int8[34]：第 t 项是打出第 t 种牌之后（13−3m 枚）的向听数；
    手里没有的牌种记 NOT_IN_HAND（99）。"""
    a = _as_counts(counts).copy()
    if check:
        check_hand(a, n_meld, expect="14")
    st, ht = get_tables()
    out = np.empty(34, np.int8)
    scratch = np.empty((2, 10), np.int16)
    _discard_into(a, n_meld, st, ht, scratch, out)
    return out


def effective_tiles_many(counts2d, n_meld=0):
    """批量有效进张：返回 (flags uint8[N,34], shanten int8[N])。每手须为 3k+1 枚，不逐手检查。"""
    a = _batch_counts(counts2d)
    m = _meld_array(n_meld, a.shape[0])
    flags = np.zeros((a.shape[0], 34), np.uint8)
    sh = np.empty(a.shape[0], np.int8)
    st, ht = get_tables()
    _effective_batch(a, m, st, ht, flags, sh)
    return flags, sh


def winning_tiles_many(counts2d, n_meld=0):
    """批量听牌面：返回 (flags uint8[N,34], shanten int8[N])。每手须为 3k+1 枚，不逐手检查。"""
    a = _batch_counts(counts2d)
    m = _meld_array(n_meld, a.shape[0])
    flags = np.zeros((a.shape[0], 34), np.uint8)
    sh = np.empty(a.shape[0], np.int8)
    st, ht = get_tables()
    _winning_batch(a, m, st, ht, flags, sh)
    return flags, sh


def discard_shanten_many(counts2d, n_meld=0) -> np.ndarray:
    """批量各打法向听数：返回 int8[N, 34]。每手须为 14−3m 枚，不逐手检查。"""
    a = _batch_counts(counts2d)
    m = _meld_array(n_meld, a.shape[0])
    out = np.empty((a.shape[0], 34), np.int8)
    st, ht = get_tables()
    _discard_batch(a, m, st, ht, out)
    return out
