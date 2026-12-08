"""有效进张、听牌面：用定义本身（逐一加一枚牌再算向听数）交叉核对，参照是 mahjong 库和暴力核对器。"""
import numpy as np
import pytest
from mahjong.shanten import Shanten

from riichiskill import hand as H
from riichiskill.hand import counts_from_string as cs
from riichiskill.hand.oracle import oracle_shanten


def _flags_by_definition_mahjong(c, kind):
    """kind='eff'：有效进张；kind='win'：听牌面。用 mahjong 库逐一加一枚牌。"""
    s0 = Shanten.calculate_shanten(c.tolist())
    out = np.zeros(34, np.uint8)
    for t in range(34):
        if c[t] >= 4:
            continue
        c2 = c.copy()
        c2[t] += 1
        s1 = Shanten.calculate_shanten(c2.tolist())
        if kind == "eff":
            out[t] = s1 < s0
        else:
            out[t] = s1 == -1
    return out, s0


def _flags_by_definition_oracle(c, m, kind):
    s0 = oracle_shanten(c, m)
    out = np.zeros(34, np.uint8)
    for t in range(34):
        if c[t] >= 4:
            continue
        c2 = c.copy()
        c2[t] += 1
        s1 = oracle_shanten(c2, m)
        out[t] = (s1 < s0) if kind == "eff" else (s1 == -1)
    return out, s0


def test_effective_vs_mahjong_definition(sample13):
    cnt, meld, _ = sample13
    n = 4000
    flags, sh = H.effective_tiles_many(cnt[:n], meld[:n])
    for i in range(n):
        if meld[i] != 0 and cnt[i].sum() < 13:
            # mahjong 库靠枚数推断副露数，副露手牌同样适用
            pass
        ref, s0 = _flags_by_definition_mahjong(cnt[i], "eff")
        assert sh[i] == s0
        assert np.array_equal(flags[i], ref), (H.counts_to_string(cnt[i]), int(meld[i]))


def test_winning_vs_mahjong_definition(sample13):
    cnt, meld, _ = sample13
    n = 6000
    flags, sh = H.winning_tiles_many(cnt[:n], meld[:n])
    n_tenpai = 0
    for i in range(n):
        ref, s0 = _flags_by_definition_mahjong(cnt[i], "win")
        assert sh[i] == s0
        assert np.array_equal(flags[i], ref), (H.counts_to_string(cnt[i]), int(meld[i]))
        n_tenpai += s0 == 0
    assert n_tenpai > 500        # 样本里听牌手牌足够多，核对才有意义


def test_effective_and_winning_vs_oracle(sample13):
    cnt, meld, mode = sample13
    idx = np.concatenate([np.nonzero(mode == md)[0][:25] for md in range(6)])
    for i in idx:
        m = int(meld[i])
        for kind, fn in (("eff", H.effective_tiles), ("win", H.winning_tiles)):
            ref, s0 = _flags_by_definition_oracle(cnt[i], m, kind)
            flags, sh, _ = fn(cnt[i], m)
            assert sh == s0
            assert np.array_equal(flags, ref), (kind, H.counts_to_string(cnt[i]), m)


def test_winning_subset_of_effective_and_consistency(sample13):
    cnt, meld, _ = sample13
    n = 5000
    ef, sh = H.effective_tiles_many(cnt[:n], meld[:n])
    wf, sh2 = H.winning_tiles_many(cnt[:n], meld[:n])
    assert np.array_equal(sh, sh2)
    # 听牌的手牌：听牌面 = 有效进张；非听牌：听牌面为空
    ten = sh == 0
    assert np.array_equal(ef[ten], wf[ten])
    assert wf[~ten].sum() == 0
    # 听牌的手牌至少有一个听牌面（4 枚都在手里的空听除外，用「手里已有 4 枚不算」的约定，这种手牌可以没有听牌面）
    assert (wf[ten].sum(axis=1) > 0).mean() > 0.97
    # 已经和了的 13 枚手牌不存在（13 枚手牌向听数 ≥ 0）
    assert sh.min() >= 0


def test_known_waits():
    def w(hand, m=0):
        f, s, _ = H.winning_tiles(cs(hand), m)
        return s, [H.tile_name34(t) for t in np.nonzero(f)[0]]

    assert w("123456789m123p1s") == (0, ["1s"])                           # 单骑
    assert w("123456789m13p11s") == (0, ["2p"])                           # 嵌张
    assert w("123456789m12p11s") == (0, ["3p"])                           # 边张
    assert w("123456789m23p11s") == (0, ["1p", "4p"])                     # 两面
    assert w("123456789m11p11s")[1] == ["1p", "1s"]                       # 双碰
    s, tiles = w("1112345678999m")                                        # 纯正九莲宝灯：九面听
    assert s == 0 and tiles == [f"{i}m" for i in range(1, 10)]
    s, tiles = w("19m19p19s1234567z")                                     # 国士十三面
    assert s == 0 and len(tiles) == 13
    s, tiles = w("1122m3344p5566s7z")                                     # 七对子单骑
    assert s == 0 and tiles == ["中"]
    # 有副露（碰过一组）：10 枚，听牌
    assert w("123m456p789s1z", 1) == (0, ["东"])
    # 手里已有 4 枚的牌种不算听牌面：1111m 的 1m 不能再和
    s, tiles = w("111123m456p789s1z")          # 1111m 23m 456p 789s 1z：只有东单骑；4 枚都在手里的 1m 不算
    assert s == 0 and tiles == ["东"]


def test_unseen_count():
    c = cs("123456789m123p1s")
    unseen = np.full(34, 4, np.int64)
    unseen[27] = 0
    unseen[18] = 2                       # 1s 只剩 2 枚
    f, s, n = H.winning_tiles(c, 0, unseen=unseen)
    assert n == 2
    # 不给 unseen：按「只知道自己手牌」算，1s 手里 1 枚 → 剩 3
    f, s, n = H.winning_tiles(c, 0)
    assert n == 3
    f, s, n = H.effective_tiles(cs("123456789m12p12s"), 0, unseen=np.ones(34, np.int64))
    assert s == 1 and n == int(f.sum()) and n > 0


def test_effective_input_checks():
    with pytest.raises(ValueError):
        H.effective_tiles(cs("123456789m123p11s"))        # 14 枚
    with pytest.raises(ValueError):
        H.winning_tiles(cs("123456789m123p11s"))
    with pytest.raises(ValueError):
        H.effective_tiles(cs("123456789m123p1s"), unseen=np.ones(33))
