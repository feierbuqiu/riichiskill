"""里宝枚举的测试：k = 1、2、3，手里有赤五，指示牌本身是赤五，双响联合枚举；与逐一枚举的精确结果逐项比较。"""
import itertools
import random
from fractions import Fraction

import pytest

from riichiskill.scoring.points import Win, score_hand
from riichiskill.scoring.ura import (DORA_OF_T37, UraWinner, enumerate_ura, enumerate_ura_single, hand_counts34,
                                     merge_by_delta, meld_tiles34, ura_distribution, ura_han_of, ura_joint_distribution)
from riichiskill.tiles import MJAI_TO_37, to34, total_counts37


def t37(name: str) -> int:
    return MJAI_TO_37[name]


def counts_from(tiles: list[str]) -> list[int]:
    """牌名列表 → 34 种计数（赤五按五算）。"""
    h = [0] * 34
    for n in tiles:
        h[to34(t37(n))] += 1
    return h


def unseen_from(seen: list[str], aka: bool = True) -> list[int]:
    """全部 136 枚牌里扣掉 seen 之后的未见牌 37 种计数。"""
    c = total_counts37(aka)
    for n in seen:
        t = t37(n)
        assert c[t] > 0, n
        c[t] -= 1
    return c


# ---------------------------------------------------------------- 逐一枚举的参照实现

def brute_ordered(hands34, k, unseen37):
    """不放回的有序抽取，逐一枚举全部 k 元序列，用精确分数累加。返回 {各和了者里宝番数元组: 概率}。"""
    out: dict[tuple, Fraction] = {}

    def rec(depth, counts, prob, sums):
        if depth == k:
            out[sums] = out.get(sums, Fraction(0)) + prob
            return
        total = sum(counts)
        for c in range(37):
            if counts[c] == 0:
                continue
            p = Fraction(counts[c], total)
            d = DORA_OF_T37[c]
            s2 = tuple(s + h[d] for s, h in zip(sums, hands34))
            counts[c] -= 1
            rec(depth + 1, counts, prob * p, s2)
            counts[c] += 1

    rec(0, list(unseen37), Fraction(1), (0,) * len(hands34))
    return out


# 14 枚牌的例子：一个暗刻、一个对子、一个暗杠、赤五万
HAND_A = ["1m", "2m", "3m", "5mr", "5m", "5m", "9p", "9p", "9p", "9p", "E", "E", "E", "C"]    # 5万 ×3（含赤），九筒杠 ×4
HAND_B = ["2p", "2p", "3s", "3s", "3s", "3s", "4s", "4s", "5s", "6s", "7s", "W", "W", "W"]


# ---------------------------------------------------------------- 基本的数番

def test_dora_of_t37_red_five_indicator_points_to_six():
    assert DORA_OF_T37[t37("5mr")] == to34(t37("6m")) == 5
    assert DORA_OF_T37[t37("5m")] == 5
    assert DORA_OF_T37[t37("9m")] == 0                       # 九万指示一万
    assert DORA_OF_T37[t37("N")] == t37("E")                 # 北指示东
    assert DORA_OF_T37[t37("C")] == t37("P")                 # 中指示白


def test_ura_han_of_counts_copies_in_hand_including_red_five_as_five():
    h = counts_from(HAND_A)
    assert h[4] == 3 and h[17] == 4 and sum(h) == 14
    assert ura_han_of(h, [t37("4m")]) == 3                   # 四万指示五万：手里 3 枚（含赤）
    assert ura_han_of(h, [t37("8p")]) == 4                   # 八筒指示九筒：暗杠 4 枚
    assert ura_han_of(h, [t37("4m"), t37("8p"), t37("S")]) == 3 + 4 + 0   # 南指示西：手里没有西
    assert ura_han_of(h, [t37("N")]) == 3                    # 北指示东：手里 3 枚东
    assert ura_han_of(h, [t37("F")]) == 1                    # 发指示中：手里 1 枚中
    assert ura_han_of(h, [t37("W")]) == 0                    # 西指示北：手里没有北
    assert ura_han_of(h, [t37("5mr")]) == 0                  # 赤五万当五万指示六万：手里没有六万


def test_hand_counts34_with_melds():
    # 门内 11 枚加一个暗杠（和了时共 15 枚）：暗杠九筒（type34 = 17）的编码是 (17 * 4) << 8
    hand = [t37(n) for n in ["1m", "2m", "3m", "5mr", "5m", "6p", "6p", "E", "E", "E", "C"]]
    code = (17 * 4) << 8
    assert meld_tiles34(code) == [17] * 4
    h = hand_counts34(hand, [code])
    assert h[17] == 4 and h[4] == 2 and h[27] == 3 and sum(h) == 15


def test_meld_decoding_round_trip():
    # 吃：m = ((7*(base//9) + base%9)*3 + called) << 10 | 0x4 | 低位里的牌编号
    for base in [b for s in range(3) for b in range(s * 9, s * 9 + 7)]:
        for called in range(3):
            m = ((7 * (base // 9) + base % 9) * 3 + called) << 10 | 0x4 | 1
            assert meld_tiles34(m) == [base, base + 1, base + 2]
    for tile in range(34):                                   # 碰、加杠、大明杠或暗杠
        assert meld_tiles34(((tile * 3 + 1) << 9) | 0x8 | 2) == [tile] * 3
        assert meld_tiles34(((tile * 3 + 1) << 9) | 0x10 | 2) == [tile] * 4
        assert meld_tiles34(((tile * 4 + 1) << 8) | 3) == [tile] * 4
        assert meld_tiles34(((tile * 4 + 2) << 8)) == [tile] * 4


def test_meld_codes_from_real_games():
    # 目录库里出现过的编码（hora 表 meld_codes）：碰發、碰中、加杠一筒、加杠九筒、大明杠白、加杠南
    assert meld_tiles34(49193) == [32] * 3 and meld_tiles34(51819) == [33] * 3
    assert meld_tiles34(14930) == [9] * 4 and meld_tiles34(26194) == [17] * 4
    assert meld_tiles34(32258) == [31] * 4 and meld_tiles34(44050) == [28] * 4


# ---------------------------------------------------------------- 分布

def test_k0_is_zero_with_prob_one():
    u = unseen_from(["1m"] * 4)
    assert ura_distribution(counts_from(HAND_A), 0, u, exact=True) == {0: Fraction(1)}


def test_k1_matches_manual_37_way_sum():
    h = counts_from(HAND_A)
    u = unseen_from(HAND_A + ["2p", "7s"])                    # 手牌和两枚别的已见牌
    total = sum(u)
    manual: dict[int, Fraction] = {}
    for c in range(37):
        if u[c]:
            v = h[DORA_OF_T37[c]]
            manual[v] = manual.get(v, Fraction(0)) + Fraction(u[c], total)
    got = ura_distribution(h, 1, u, exact=True)
    assert got == manual
    assert sum(got.values()) == 1
    assert max(got) == 4 and min(got) == 0


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("hand", [HAND_A, HAND_B])
def test_grouped_hypergeometric_equals_ordered_enumeration(hand, k):
    h = counts_from(hand)
    u = unseen_from(hand + ["1p", "2s", "4m", "4m", "7p", "N", "N", "F"])
    got = ura_joint_distribution([h], k, u, exact=True)
    want = brute_ordered([h], k, u)
    assert got == want
    assert sum(got.values()) == 1


def test_red_five_in_hand_counts_as_five():
    # 手里只有一枚赤五万，指示牌四万指到五万：1 番
    h = counts_from(["5mr", "1p", "1p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E", "E"])
    assert h[4] == 1
    u = [0] * 37
    u[t37("4m")] = 1
    assert ura_distribution(h, 1, u, exact=True) == {1: Fraction(1)}


def test_indicator_itself_red_five():
    # 指示牌是赤五万：指到六万。手里有两枚六万
    h = counts_from(["6m", "6m", "1p", "1p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "E"])
    u = [0] * 37
    u[t37("5mr")] = 1                                         # 只剩赤五万
    assert ura_distribution(h, 1, u, exact=True) == {2: Fraction(1)}
    u2 = [0] * 37
    u2[t37("5mr")] = 1
    u2[t37("5m")] = 1                                         # 赤五与普通五万都指到六万
    assert ura_distribution(h, 1, u2, exact=True) == {2: Fraction(1)}
    # k = 2 时两枚都抽到：2 + 2
    assert ura_distribution(h, 2, u2, exact=True) == {4: Fraction(1)}


def test_not_enough_unseen_tiles_raises():
    u = [0] * 37
    u[0] = 1
    with pytest.raises(ValueError):
        ura_distribution([0] * 34, 2, u)


def test_float_and_exact_agree():
    h = counts_from(HAND_B)
    u = unseen_from(HAND_B + ["1m", "1m"])
    ex = ura_distribution(h, 3, u, exact=True)
    fl = ura_distribution(h, 3, u)
    assert set(ex) == set(fl)
    assert all(abs(float(ex[key]) - fl[key]) < 1e-15 for key in ex)
    assert abs(sum(fl.values()) - 1) < 1e-12


def test_random_unseen_counts_match_enumeration_k2():
    rng = random.Random(7)
    for _ in range(25):
        h = [0] * 34
        for _ in range(14):
            i = rng.randrange(34)
            if h[i] < 4:
                h[i] += 1
        u = [rng.choice([0, 0, 1, 2, 3, 4]) for _ in range(37)]
        u[34:] = [rng.choice([0, 1]) for _ in range(3)]
        if sum(u) < 3:
            continue
        assert ura_joint_distribution([h], 2, u, exact=True) == brute_ordered([h], 2, u)


# ---------------------------------------------------------------- 双响

@pytest.mark.parametrize("k", [1, 2, 3])
def test_double_ron_joint_equals_enumeration(k):
    ha, hb = counts_from(HAND_A), counts_from(HAND_B)
    u = unseen_from(HAND_A + HAND_B[:6] + ["1p", "N", "N"])
    got = ura_joint_distribution([ha, hb], k, u, exact=True)
    want = brute_ordered([ha, hb], k, u)
    assert got == want
    assert sum(got.values()) == 1
    # 边缘分布与各自单独算的相同
    for pos, h in enumerate([ha, hb]):
        marg: dict[int, Fraction] = {}
        for key, p in got.items():
            marg[key[pos]] = marg.get(key[pos], Fraction(0)) + p
        assert marg == ura_distribution(h, k, u, exact=True)
    # 两家的里宝番数一般不独立
    ia = ura_distribution(ha, k, u, exact=True)
    ib = ura_distribution(hb, k, u, exact=True)
    assert any(got.get((a, b), 0) != ia[a] * ib[b] for a in ia for b in ib) or k == 0


# ---------------------------------------------------------------- 带点数变动的枚举

def test_enumerate_ura_single_winner_values_and_caps():
    hand = counts_from(HAND_A)
    u = unseen_from(HAND_A + ["1p", "2p"])
    w = UraWinner(winner=1, hand34=hand, han_without_ura=3, fu=30)
    outs = enumerate_ura([w], k=1, unseen37=u, dealer=0, is_tsumo=False, loser=2, honba=1, sticks=1, exact=True)
    assert sum(o.prob for o in outs) == 1
    by = {o.ura_han[0]: o for o in outs}
    # 3 番 30 符荣和：3900 + 300 本场 + 1000 供托
    assert by[0].delta == (0, 3900 + 300 + 1000, -(3900 + 300), 0)
    # 里宝 1 番：4 番 30 符 7700（不切上）；里宝 2 番：5 番满贯 8000；里宝 3 番：6 番跳满 12000；里宝 4 番：7 番跳满 12000
    assert set(by) == {0, 1, 3, 4}                           # 手里九筒 4 枚、五万 3 枚、东 3 枚、一二三万与中各 1 枚
    assert by[1].delta[1] == 7700 + 300 + 1000
    assert by[3].delta[1] == 12000 + 300 + 1000
    assert by[4].delta[1] == 12000 + 300 + 1000
    for ura, o in by.items():
        ref = score_hand([Win(1, 3 + ura, 30)], dealer=0, is_tsumo=False, loser=2, honba=1, sticks=1)
        assert o.delta == ref
    merged = merge_by_delta(outs)
    assert sum(merged.values()) == 1


def test_enumerate_ura_single_is_the_one_winner_case():
    hand = counts_from(HAND_A)
    u = unseen_from(HAND_A + ["1p", "2p"])
    a = enumerate_ura_single(hand, k=2, unseen37=u, han_without_ura=3, fu=30, winner=1, dealer=0, is_tsumo=False,
                             loser=2, honba=1, sticks=1, exact=True)
    b = enumerate_ura([UraWinner(winner=1, hand34=hand, han_without_ura=3, fu=30)], k=2, unseen37=u, dealer=0,
                      is_tsumo=False, loser=2, honba=1, sticks=1, exact=True)
    assert a == b and sum(o.prob for o in a) == 1
    # k = 0（没有立直或没有里宝指示牌可翻）：唯一的结果，里宝 0 番
    z = enumerate_ura_single(hand, k=0, unseen37=u, han_without_ura=3, fu=30, winner=1, dealer=0, is_tsumo=True)
    assert len(z) == 1 and z[0].ura_han == (0,) and z[0].prob == 1


def test_enumerate_ura_k2_matches_bruteforce_and_scoring():
    hand = counts_from(HAND_B)
    u = unseen_from(HAND_B + ["8m", "8m"])
    w = UraWinner(winner=3, hand34=hand, han_without_ura=2, fu=40)
    outs = enumerate_ura([w], k=2, unseen37=u, dealer=3, is_tsumo=True, loser=None, honba=0, sticks=2, exact=True)
    want = brute_ordered([hand], 2, u)
    assert {(o.ura_han[0],): o.prob for o in outs} == want
    for o in outs:
        assert o.delta == score_hand([Win(3, 2 + o.ura_han[0], 40)], dealer=3, is_tsumo=True, loser=None, honba=0, sticks=2)


def test_enumerate_ura_yakuman_and_non_riichi_are_fixed():
    hand = counts_from(HAND_A)
    u = unseen_from(HAND_A)
    y = UraWinner(winner=0, hand34=hand, han_without_ura=0, fu=0, yakuman=1)
    outs = enumerate_ura([y], k=1, unseen37=u, dealer=0, is_tsumo=True, loser=None, honba=0, sticks=0)
    assert len(outs) == 1 and outs[0].prob == 1 and outs[0].ura_han == (0,) and outs[0].delta == (48000, -16000, -16000, -16000)
    n = UraWinner(winner=1, hand34=hand, han_without_ura=2, fu=30, riichi=False)
    outs = enumerate_ura([n], k=1, unseen37=u, dealer=0, is_tsumo=False, loser=2, honba=0, sticks=0)
    assert len(outs) == 1 and outs[0].ura_han == (0,) and outs[0].delta == (0, 2000, -2000, 0)


def test_enumerate_ura_kazoe_threshold_via_ura():
    # 12 番 + 里宝 1 番 → 13 番数え役满 32000（子家荣和）
    hand = counts_from(["5s"] * 3 + ["1p", "1p", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "E", "E"])
    u = [0] * 37
    u[t37("4s")] = 1                                           # 指示牌四索 → 五索 3 枚
    w = UraWinner(winner=2, hand34=hand, han_without_ura=11, fu=30)
    outs = enumerate_ura([w], k=1, unseen37=u, dealer=0, is_tsumo=False, loser=1, honba=0, sticks=0)
    assert len(outs) == 1 and outs[0].ura_han == (3,)          # 11 + 3 = 14 番
    assert outs[0].delta == (0, -32000, 32000, 0)


def test_enumerate_ura_double_ron_both_riichi_joint():
    ha, hb = counts_from(HAND_A), counts_from(HAND_B)
    u = unseen_from(HAND_A + HAND_B + ["1m"])
    wa = UraWinner(winner=3, hand34=ha, han_without_ura=3, fu=30)     # 下家，先和：拿本场与供托
    wb = UraWinner(winner=0, hand34=hb, han_without_ura=2, fu=40)
    outs = enumerate_ura([wa, wb], k=2, unseen37=u, dealer=1, is_tsumo=False, loser=2, honba=2, sticks=1, exact=True)
    assert sum(o.prob for o in outs) == 1
    want = brute_ordered([ha, hb], 2, u)
    assert {o.ura_han: o.prob for o in outs} == want
    for o in outs:
        ref = score_hand([Win(3, 3 + o.ura_han[0], 30), Win(0, 2 + o.ura_han[1], 40)],
                         dealer=1, is_tsumo=False, loser=2, honba=2, sticks=1)
        assert o.delta == ref
        assert sum(o.delta) == 1000                          # 供托 1 根归第一个和了者，没有别的出入


def test_enumerate_ura_double_ron_only_one_riichi():
    ha, hb = counts_from(HAND_A), counts_from(HAND_B)
    u = unseen_from(HAND_A + HAND_B)
    wa = UraWinner(winner=3, hand34=ha, han_without_ura=3, fu=30, riichi=False)
    wb = UraWinner(winner=0, hand34=hb, han_without_ura=2, fu=40)
    outs = enumerate_ura([wa, wb], k=1, unseen37=u, dealer=1, is_tsumo=False, loser=2, honba=0, sticks=0, exact=True)
    assert all(o.ura_han[0] == 0 for o in outs)
    assert {o.ura_han[1]: o.prob for o in outs} == ura_distribution(hb, 1, u, exact=True)


def test_enumerate_ura_pao_and_tsumo_with_ura():
    # 立直自摸里宝；包牌（大三元）手牌是役满，里宝不起作用
    h = counts_from(HAND_B)
    u = unseen_from(HAND_B)
    y = UraWinner(winner=1, hand34=h, han_without_ura=0, fu=0, yakuman=1, pao=3)
    outs = enumerate_ura([y], k=1, unseen37=u, dealer=0, is_tsumo=True, loser=None, honba=1, sticks=0)
    assert len(outs) == 1 and outs[0].delta == (0, 32300, 0, -32300)
