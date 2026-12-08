"""与两个外部参照逐一比对：mahjong 库（2.3.0）和按定义穷举的暴力核对器。"""
import numpy as np
import pytest
from mahjong.shanten import Shanten

from riichiskill.hand import counts_to_string, shanten_forms_many, shanten_many
from riichiskill.hand.oracle import oracle_chiitoitsu, oracle_kokushi, oracle_regular, oracle_shanten


def test_vs_mahjong_20000(sample):
    cnt, meld, _ = sample
    got = shanten_many(cnt, meld)
    bad = []
    for i in range(len(cnt)):
        m = Shanten.calculate_shanten(cnt[i].tolist())
        if m != got[i]:
            bad.append((int(meld[i]), counts_to_string(cnt[i]), int(got[i]), m))
    assert not bad, bad[:10]


def test_vs_oracle_by_mode(sample):
    """每种生成方式各取 400 手，与暴力核对器比对（含 4 枚上限的刁钻手牌）。"""
    cnt, meld, mode = sample
    got = shanten_many(cnt, meld)
    for md in range(6):
        idx = np.nonzero(mode == md)[0][:400]
        bad = []
        for i in idx:
            o = oracle_shanten(cnt[i], int(meld[i]))
            if o != got[i]:
                bad.append((int(meld[i]), counts_to_string(cnt[i]), int(got[i]), o))
        assert not bad, (md, bad[:10])


def test_forms_vs_oracle(sample):
    cnt, meld, _ = sample
    forms = shanten_forms_many(cnt[:1500], meld[:1500])
    for i in range(1500):
        m = int(meld[i])
        assert forms[i, 0] == oracle_regular(cnt[i], m)
        if m == 0:
            assert forms[i, 1] == oracle_chiitoitsu(cnt[i])
            assert forms[i, 2] == oracle_kokushi(cnt[i])


def test_oracle_vs_mahjong_sanity(sample13):
    """暴力核对器本身也与 mahjong 库对一遍，防止核对器写错。"""
    cnt, meld, _ = sample13
    for i in range(600):
        assert oracle_shanten(cnt[i], int(meld[i])) == Shanten.calculate_shanten(cnt[i].tolist())


@pytest.mark.parametrize("hand,expected", [
    # 4 枚上限的典型情形，期望值由暴力核对器（按定义穷举）与 mahjong 库同时给出
    ("1111m", None), ("1111z222z333z44z5z", None), ("1111m2222m3333m4m", None),
    ("11112222m3333p44s", None), ("1111233m4444p55s6z", None), ("1112223334445z", None),
])
def test_special_four_copies(hand, expected):
    from riichiskill.hand import counts_from_string
    h = counts_from_string(hand)
    n = int(h.sum())
    if n % 3 == 0:
        pytest.skip("枚数是 3 的倍数，不是合法手牌")
    m = {1: 4, 2: 4, 4: 3, 5: 3, 7: 2, 8: 2, 10: 1, 11: 1, 13: 0, 14: 0}[n]
    got = shanten_many(h[None, :], m)[0]
    assert got == oracle_shanten(h, m) == Shanten.calculate_shanten(h.tolist())
