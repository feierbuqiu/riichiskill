"""14 枚手牌各种打法的向听数、字符串转换、查表本身的核对。"""
import numpy as np
import pytest
from mahjong.shanten import Shanten

from riichiskill import hand as H
from riichiskill.hand import counts_from_string as cs
from riichiskill.hand._tables import HONOR_SIZE, SUIT_SIZE, get_tables
from riichiskill.hand.oracle import SET_M, SET_T


# ---------------------------------------------------------------- 各种打法的向听数
def test_discard_by_definition(sample14):
    cnt, meld, _ = sample14
    n = 3000
    got = H.discard_shanten_many(cnt[:n], meld[:n])
    for i in range(n):
        c = cnt[i]
        for t in range(34):
            if c[t] == 0:
                assert got[i, t] == H.NOT_IN_HAND
            else:
                c2 = c.copy()
                c2[t] -= 1
                assert got[i, t] == Shanten.calculate_shanten(c2.tolist()), (H.counts_to_string(c), t)


def test_discard_min_equals_hand_shanten(sample14):
    """14 枚手牌的向听数 = 各种打法里向听数的最小值（已和了的手牌除外：打一枚后是听牌，向听 0，而 14 枚本身是 −1）。"""
    cnt, meld, _ = sample14
    n = 5000
    d = H.discard_shanten_many(cnt[:n], meld[:n])
    s = H.shanten_many(cnt[:n], meld[:n])
    best = d.min(axis=1)
    not_agari = s >= 0
    assert np.array_equal(best[not_agari], s[not_agari])
    assert np.all(best[~not_agari] == 0)


def test_discard_api_single_matches_batch(sample14):
    cnt, meld, _ = sample14
    for i in range(50):
        one = H.discard_shanten(cnt[i], int(meld[i]))
        many = H.discard_shanten_many(cnt[i][None, :], int(meld[i]))[0]
        assert np.array_equal(one, many)


def test_discard_known():
    d = H.discard_shanten(cs("123456789m12p12s5z"))        # 14 枚
    # 打出 5z（白，下标 31）得到 13 枚「123456789m12p12s」：一向听
    assert d[31] == 1
    # 手里没有的牌种是占位值
    assert d[0] != H.NOT_IN_HAND and d[30] == H.NOT_IN_HAND


# ---------------------------------------------------------------- 字符串转换
def test_string_roundtrip_and_red_five():
    c = cs("0m5m55p1234567z")
    assert c[4] == 2 and c[13] == 2 and c[27:34].sum() == 7
    assert H.counts_to_string(cs("123m456p789s1122z")) == "123m456p789s1122z"
    assert H.counts_to_string(cs("1z1z2m")) == "2m11z"
    with pytest.raises(ValueError):
        cs("123")
    with pytest.raises(ValueError):
        cs("8z")
    with pytest.raises(ValueError):
        cs("1x")


def test_counts_from_mjai():
    c = H.counts_from_mjai(["1m", "5mr", "5m", "E", "C", "5sr"])
    assert c[0] == 1 and c[4] == 2 and c[27] == 1 and c[33] == 1 and c[22] == 1 and c.sum() == 6


# ---------------------------------------------------------------- 查表本身
def _suit_brute(c):
    """单门花色的暴力解：(a, b) → 最大重合枚数。枚举面子的可重集合与雀头，每种牌 ≤ 4 枚。"""
    sets = []
    for r in range(7):
        sets.append(((r, 1), (r + 1, 1), (r + 2, 1)))
    for t in range(9):
        sets.append(((t, 3),))
    best = {}

    def rec(depth, start, a_max, H, ov, a):
        # 记录当前（a 个面子、不带雀头）以及带各种雀头的结果
        key0 = (a, 0)
        best[key0] = max(best.get(key0, -1), ov)
        for t in range(9):
            if H[t] + 2 <= 4:
                g = min(H[t] + 2, c[t]) - min(H[t], c[t])
                key1 = (a, 1)
                best[key1] = max(best.get(key1, -1), ov + g)
        if a == a_max:
            return
        for s in range(start, len(sets)):
            ok = all(H[t] + m <= 4 for t, m in sets[s])
            if not ok:
                continue
            g = 0
            for t, m in sets[s]:
                g += min(H[t] + m, c[t]) - min(H[t], c[t])
                H[t] += m
            rec(depth + 1, s, a_max, H, ov + g, a + 1)
            for t, m in sets[s]:
                H[t] -= m

    rec(0, 0, 4, [0] * 9, 0, 0)
    return best


def test_suit_table_vs_brute_force():
    st, _ = get_tables()
    assert st.shape == (SUIT_SIZE, 10)
    rng = np.random.default_rng(5)
    checked = 0
    while checked < 150:
        c = rng.integers(0, 5, size=9)
        if c.sum() > 14:
            continue
        # 偏向复杂牌型：多取相邻的牌
        code = int(sum(int(x) * 5 ** i for i, x in enumerate(c)))
        best = _suit_brute(c.tolist())
        for a in range(5):
            for b in range(2):
                assert st[code, a * 2 + b] == best[(a, b)], (c.tolist(), a, b)
        checked += 1


def test_honor_table_vs_brute_force():
    _, ht = get_tables()
    assert ht.shape == (HONOR_SIZE, 10)
    rng = np.random.default_rng(6)
    for _ in range(300):
        c = rng.integers(0, 5, size=7)
        code = int(sum(int(x) * 5 ** i for i, x in enumerate(c)))
        # 暴力：每种牌取 无/刻子/雀头
        import itertools
        best = {}
        for pick in itertools.product(range(3), repeat=7):
            a = sum(1 for p in pick if p == 1)
            b = sum(1 for p in pick if p == 2)
            if b > 1 or a > 4:
                continue
            v = sum(min(3 if p == 1 else 2, int(c[i])) for i, p in enumerate(pick) if p)
            best[(a, b)] = max(best.get((a, b), -1), v)
        for a in range(5):
            for b in range(2):
                assert ht[code, a * 2 + b] == best[(a, b)], (c.tolist(), a, b)


def test_set_tables_consistent():
    assert SET_T.shape == (55, 3) and (SET_M.sum(axis=1) == 3).all()
