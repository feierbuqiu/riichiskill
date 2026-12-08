"""向听数：手算的已知答案、三形分别的值、输入检查、副露。"""
import numpy as np
import pytest

from riichiskill.hand import (
    NA,
    check_hand,
    counts_from_string as cs,
    shanten,
    shanten_forms,
    shanten_many,
)


@pytest.mark.parametrize(
    "hand,n_meld,expected",
    [
        # 已和了（14 枚）
        ("123456789m123p11s", 0, -1),
        ("123m456p789s11222z", 0, -1),
        ("11223344556677m", 0, -1),            # 七对子
        ("19m19p19s12345677z", 0, -1),         # 国士无双（7z 成对）
        ("11122345678999m", 0, -1),            # 九莲宝灯
        # 听牌（13 枚）
        ("123456789m123p1s", 0, 0),
        ("123456789m13p11s", 0, 0),
        ("1122m3344p5566s7z", 0, 0),           # 七对子听牌
        ("19m19p19s1234567z", 0, 0),           # 国士十三面
        ("1112345678999m", 0, 0),              # 纯正九莲宝灯
        # 一向听、二向听
        ("123456789m12p12s5z", 0, 1),
        ("1469m1469p1469s12z", 0, 5),
        ("135m246p357s1234z", 0, 5),
        # 有副露：未副露部分
        ("123m456p789s11z", 1, -1),            # 11 枚，一组副露，和了
        ("123m456p789s1z", 1, 0),              # 10 枚，一组副露，听牌
        ("123m456p11z", 2, -1),                # 8 枚，两组副露
        ("123m4p", 3, 0),                      # 4 枚，三组副露：123m 加单骑待 4p? 实为 123m + 4p 单骑
        ("11z", 4, -1),                        # 2 枚，四组副露：只剩雀头
        ("1z", 4, 0),                          # 1 枚，四组副露，单骑
    ],
)
def test_known_values(hand, n_meld, expected):
    assert shanten(cs(hand), n_meld) == expected


def test_forms():
    # 七对子听牌：一般形比七对子远
    reg, chi, kok = shanten_forms(cs("1122m3344p5566s7z"))
    assert chi == 0 and reg > 0 and kok > 0
    # 国士十三面
    reg, chi, kok = shanten_forms(cs("19m19p19s1234567z"))
    assert kok == 0
    # 有副露：七对子和国士不适用
    reg, chi, kok = shanten_forms(cs("123m456p789s1z"), 1)
    assert (chi, kok) == (NA, NA) and reg == 0


def test_four_copies_limit():
    # 1111z222z333z44z5z：东东东 + 南南南 + 西西西 三个刻子，北北做雀头，剩下第 4 枚东和 1 枚白两张单牌，
    # 没有搭子（第 5 枚东不存在），所以还差一个面子 → 1 向听。
    h = cs("1111z222z333z44z5z")
    assert h.sum() == 13
    assert shanten(h) == 1
    # 把第 4 枚东换成白：东东东 南南南 西西西 + 北北 + 白白，三个刻子加两个对子，听北或白（双碰）→ 听牌。
    h2 = cs("111z222z333z44z55z")
    assert h2.sum() == 13 and shanten(h2) == 0


def test_check_hand_errors():
    with pytest.raises(ValueError):
        shanten(np.zeros(33, np.uint8))
    bad = cs("123m456p789s11z")
    bad[0] = 5
    with pytest.raises(ValueError):
        shanten(bad)
    with pytest.raises(ValueError):
        check_hand(cs("123m456p789s11z"), n_meld=0, expect="13")      # 14 枚不是 13 枚
    with pytest.raises(ValueError):
        shanten(cs("123m456p789s11z"), n_meld=5)
    with pytest.raises(ValueError):
        shanten(cs("123m"), n_meld=0)                                   # 枚数与副露数不符


def test_shanten_many_matches_single(sample):
    cnt, meld, _ = sample
    got = shanten_many(cnt[:500], meld[:500])
    for i in range(500):
        assert got[i] == shanten(cnt[i], int(meld[i]))


def test_determinism_across_calls(sample):
    cnt, meld, _ = sample
    a = shanten_many(cnt[:2000], meld[:2000])
    b = shanten_many(cnt[:2000], meld[:2000])
    assert np.array_equal(a, b)


def test_symmetries(sample):
    """规则对三门花色对称，门内的顺子关系对「一 ↔ 九」镜像对称：向听数不变。"""
    cnt, meld, _ = sample
    base = shanten_many(cnt, meld)
    rng = np.random.default_rng(3)
    for _ in range(3):
        perm = rng.permutation(3)
        flip = rng.integers(0, 2, size=3)
        out = cnt.copy()
        for new_suit, old_suit in enumerate(perm):
            block = cnt[:, old_suit * 9:(old_suit + 1) * 9]
            if flip[new_suit]:
                block = block[:, ::-1]
            out[:, new_suit * 9:(new_suit + 1) * 9] = block
        # 字牌之间也任意换（字牌无顺子，7 种牌完全对称）
        hp = rng.permutation(7)
        out[:, 27:34] = cnt[:, 27:34][:, hp]
        assert np.array_equal(shanten_many(out, meld), base)
