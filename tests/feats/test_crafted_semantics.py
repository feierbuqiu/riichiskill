"""手工构造的小局：逐行检查向听数、有效进张、听牌面、振听标记、宝牌枚数的语义（不经过重放引擎）。

默认的四家手牌（每家 13 枚，各牌种不超过 4 枚）：
  座位 0：13479s 234567z 18p                （散牌）
  座位 1：123456789m 46p 11z                  （听 5p，坎张；5p 还剩 4 枚）
  座位 2：5p 5p 2m 258s 39p 2345z 7z          （手里有一对 5p，可以碰）
  座位 3：14m 147p 147s 1234z 6z              （散牌）
宝牌指示牌 4p（宝牌是 5p）。
"""
from __future__ import annotations

import pytest

from feats_craft import Scn, T, bit, hand, mask_of
from riichiskill.feats import consts as FC

H0 = hand("13479s234567z18p")
H1 = hand("123456789m46p11z")
H2 = ["5p", "5p"] + hand("2m258s39p2345z7z")
H3 = hand("14m147p147s1234z6z")
IND = "4p"
W5P = bit("5p")


def base(h2=None, h3=None, ind=IND):
    return Scn([H0, H1, h2 or H2, h3 or H3], ind)


def test_default_hands_are_legal_and_as_described():
    r = base().run()
    assert r.valid.all()
    # 开局：座位 1 听 5p；5p 还剩 4 − 2（座位 2 手里）= 2 枚
    assert r.sh[0, 1] == 0 and r.mask[0, 1] == W5P and r.eff[0, 1] == 2
    assert not r.st14[0].any() and not r.fr[0].any() and not r.fp[0].any()
    # 宝牌 5p：座位 2 手里两枚
    assert list(r.dora[0]) == [0, 0, 2, 0]


# ----------------------------------------------------------------------------------------------------------
# 同巡振听
# ----------------------------------------------------------------------------------------------------------
def scenario_same_turn():
    s = base()
    s.tsumo(0, "5p").dahai(0, "5p", True)                       # e0 e1
    s.pon(2, 0, "5p", ("5p", "5p"))                              # e2：座位 2 碰，座位 1 没有和了
    s.dahai(2, "9p")                                             # e3
    s.tsumo(3, "2p").dahai(3, "2p", True)                        # e4 e5
    s.tsumo(0, "8m").dahai(0, "8m", True)                        # e6 e7
    s.tsumo(1, "2s").dahai(1, "2s", True)                        # e8 e9：座位 1 自己摸、打，同巡振听解除
    s.tsumo(2, "3m").dahai(2, "3m", True)                        # e10 e11
    return s.run()


def test_same_turn_furiten_is_registered_one_event_later_and_cleared_on_own_discard():
    r = scenario_same_turn()
    assert r.valid.all() and r.stats[FC.SX_PASS_TEMP] == 1 and r.stats[FC.SX_PASS_RIICHI] == 0
    # 行 j = 处理了 j 个事件之后
    assert r.eff[1, 1] == 1                                      # 座位 0 摸到 5p：未见枚数 2 → 1
    assert r.sh[2, 1] == 0 and r.eff[2, 1] == 1 and not r.fp[2, 1] and not r.fr[2, 1]   # 5p 刚打出，座位 1 还能和
    assert r.fp[3, 1] and not r.st14[3, 1]                       # 碰发生，座位 1 放过了：同巡振听
    assert r.st14[3, 2] and not r.fp[3, 2]                       # 碰的人是 14 枚状态
    for row in range(3, 9):                                      # 直到座位 1 自己摸牌之前一直有
        assert r.fp[row, 1], row
    assert r.st14[9, 1] and not r.fp[9, 1]                       # 摸牌后是 14 枚状态：振听标记不带
    assert not r.fp[10, 1] and r.sh[10, 1] == 0                  # 自己打牌后同巡振听解除
    assert r.mask[10, 1] == W5P and not r.fr[10, 1]
    # 其他座位在整个过程中没有标记
    assert not r.fp[:, [0, 2, 3]].any() and not r.fr.any()


def test_no_pass_when_the_ron_actually_happens():
    s = base()
    s.tsumo(0, "5p").dahai(0, "5p", True).hora(1, 0)
    r = s.run()
    assert r.valid.all() and r.stats[FC.SX_PASS_TEMP] == 0
    assert not r.fp.any() and not r.fr.any()
    assert r.sh[2, 1] == 0 and r.mask[2, 1] == W5P               # 和了前一行：听牌、牌种在听牌面里


def test_pass_is_registered_even_when_the_next_event_is_a_call():
    """舍牌之后紧接着的事件只要不是和了（这里是别家碰），听这张牌的人就放过了和了机会。"""
    s = base()
    s.tsumo(0, "5p").dahai(0, "5p", True)
    s.pon(2, 0, "5p", ("5p", "5p"))
    r = s.run()
    assert r.fp[3, 1]


# ----------------------------------------------------------------------------------------------------------
# 立直后见逃
# ----------------------------------------------------------------------------------------------------------
def scenario_riichi_pass():
    s = base()
    s.tsumo(0, "2m").dahai(0, "2m", True)                        # e0 e1
    s.tsumo(1, "2s").reach(1).dahai(1, "2s", True).reach_accepted(1)   # e2 e3 e4 e5
    s.tsumo(2, "5p").dahai(2, "5p", True)                        # e6 e7：座位 1（立直）可以和 5p
    s.tsumo(3, "2p").dahai(3, "2p", True)                        # e8 e9：座位 1 没有和 → 立直后见逃
    s.tsumo(0, "8m").dahai(0, "8m", True)                        # e10 e11
    s.tsumo(1, "6s").dahai(1, "6s", True)                        # e12 e13
    s.tsumo(2, "3m").dahai(2, "3m", True)                        # e14 e15
    return s.run()


def test_riichi_pass_is_permanent():
    r = scenario_riichi_pass()
    assert r.valid.all() and r.stats[FC.SX_PASS_RIICHI] == 1 and r.stats[FC.SX_PASS_TEMP] == 0
    assert r.sh[5, 1] == 0 and r.mask[5, 1] == W5P
    assert not r.fp[8, 1]                                        # 5p 刚打出（e7）：座位 1 还能和
    assert r.eff[8, 1] == 1                                      # 4 − 2（座位 2 配牌）− 1（座位 2 摸到）
    assert r.fp[9, 1] and not r.st14[9, 1]                       # e8 是座位 3 摸牌：没有和了 → 立直后见逃
    assert r.fp[10, 1] and r.fp[12, 1]
    assert r.st14[13, 1] and not r.fp[13, 1]                     # 摸牌后 14 枚状态不带标记
    assert r.fp[14, 1] and r.fp[16, 1]                           # 打牌之后仍然有（永久）
    assert not r.fr.any()


def test_riichi_declaration_discard_itself_is_not_a_pass_for_the_declarer():
    r = scenario_riichi_pass()
    # 立直宣言牌 2s 不是座位 1 的听牌面，且不会让他自己振听
    assert not r.fr[5, 1] and r.sh[4, 1] == 0


# ----------------------------------------------------------------------------------------------------------
# 河振听
# ----------------------------------------------------------------------------------------------------------
def test_river_furiten_includes_called_discards_and_persists():
    s = base()
    s.tsumo(0, "2m").dahai(0, "2m", True)                        # e0 e1
    s.tsumo(1, "5p")                                             # e2：座位 1 摸到听牌面（自摸和了形）
    s.dahai(1, "5p", True)                                       # e3：却打了出去
    s.pon(2, 1, "5p", ("5p", "5p"))                              # e4：被碰走的舍牌仍留在河里
    s.dahai(2, "9p")                                             # e5
    s.tsumo(3, "2p").dahai(3, "2p", True)                        # e6 e7
    r = s.run()
    assert r.valid.all()
    assert r.sh[3, 1] == -1 and r.st14[3, 1] and not r.fr[3, 1]  # 摸到 5p：自摸和了形（14 枚状态不带标记）
    assert r.mask[3, 1] == W5P and r.eff[3, 1] == 1             # 标记沿用，未见枚数 4 − 2 − 1 = 1
    for row in range(4, 9):
        assert r.fr[row, 1] and r.sh[row, 1] == 0 and not r.st14[row, 1], row
    assert not r.fr[:4].any()                                    # 打出之前没有
    # 河振听不影响别家
    assert not r.fr[:, [0, 2, 3]].any()


def test_river_with_non_wait_tiles_is_not_furiten():
    s = base()
    s.tsumo(0, "2m").dahai(0, "2m", True)
    s.tsumo(1, "2s").dahai(1, "2s", True).tsumo(2, "3m").dahai(2, "3m", True)
    r = s.run()
    assert not r.fr.any() and not r.fp.any()


# ----------------------------------------------------------------------------------------------------------
# 加杠与暗杠
# ----------------------------------------------------------------------------------------------------------
def test_kakan_is_a_pass_opportunity_but_ankan_is_not():
    s = base()
    s.tsumo(0, "5p").dahai(0, "5p", True)                        # e0 e1
    s.pon(2, 0, "5p", ("5p", "5p"))                              # e2：登记（同巡）
    s.dahai(2, "9p")                                             # e3
    s.tsumo(3, "2p").dahai(3, "2p", True)                        # e4 e5
    s.tsumo(0, "8m").dahai(0, "8m", True)                        # e6 e7
    s.tsumo(1, "2s").dahai(1, "2s", True)                        # e8 e9：同巡振听解除
    s.tsumo(2, "5p")                                             # e10：第 4 枚 5p
    s.kakan(2, "5p", ("5p", "5p", "5p"))                         # e11：加杠，座位 1 可以抢杠
    s.tsumo(2, "3m")                                             # e12：岭上牌（没有人抢杠）
    r = s.run()
    assert r.valid.all() and r.stats[FC.SX_PASS_TEMP] == 2
    assert not r.fp[10, 1]                                       # 同巡振听已经解除
    assert not r.fp[12, 1] and r.mask[12, 1] == W5P and r.eff[12, 1] == 0   # 加杠之后：5p 全部已见，但此刻还能抢杠
    assert r.fp[13, 1]                                           # 下一事件不是和了：放过了抢杠


def test_daiminkan_returns_to_thirteen_tile_state_and_is_a_pass_opportunity():
    h2 = hand("555p2m258s39p2345z")
    s = base(h2=h2)
    s.tsumo(0, "5p").dahai(0, "5p", True)                        # e0 e1：第 4 枚 5p
    s.daiminkan(2, 0, "5p", ("5p", "5p", "5p"))                  # e2：大明杠，座位 1 没有和了
    s.tsumo(2, "3m")                                             # e3：岭上牌
    s.dora("2s")                                                 # e4：杠宝牌指示牌
    s.dahai(2, "3m", True)                                       # e5
    r = s.run()
    assert r.valid.all() and r.stats[FC.SX_PASS_TEMP] == 1
    assert not r.st14[3, 2] and r.st14[4, 2] and not r.st14[6, 2]    # 大明杠之后回到 13 枚状态，岭上牌后是 14 枚
    assert r.eff[2, 1] == 0 and r.mask[2, 1] == W5P              # 5p 已全部见到
    assert not r.fp[2, 1] and r.fp[3, 1]                         # 下一事件不是和了：放过
    assert r.dora[0, 2] == 3 and r.dora[3, 2] == 4               # 大明杠把第 4 枚 5p 算进副露
    assert list(r.dora[5]) == [1, 0, 4, 0]                       # 新宝牌指示牌 2s（宝牌 3s）：只有座位 0 手里有 3s
    assert list(r.dora[6]) == [1, 0, 4, 0]


def test_ankan_by_another_seat_is_not_a_pass():
    h2 = hand("2m258s3689p2345z7z")
    h3 = hand("555p149m147s1234z")
    s = base(h2=h2, h3=h3)
    s.tsumo(0, "2m").dahai(0, "2m", True)                        # e0 e1
    s.tsumo(1, "2s").dahai(1, "2s", True)                        # e2 e3
    s.tsumo(2, "3m").dahai(2, "3m", True)                        # e4 e5
    s.tsumo(3, "5p")                                             # e6：第 4 枚 5p
    s.ankan(3, ("5p", "5p", "5p", "5p"))                         # e7
    s.tsumo(3, "2p").dahai(3, "2p", True)                        # e8 e9
    s.tsumo(0, "8m").dahai(0, "8m", True)                        # e10 e11
    r = s.run()
    assert r.valid.all() and r.stats[FC.SX_PASS_TEMP] == 0 and r.stats[FC.SX_PASS_RIICHI] == 0
    assert r.eff[0, 1] == 1 and r.eff[7, 1] == 0                 # 5p 只剩 1 枚，被座位 3 摸走
    assert not r.fp.any() and not r.fr.any()
    assert r.dora[0, 3] == 3 and r.dora[8, 3] == 4               # 宝牌 5p：暗杠前后都算


# ----------------------------------------------------------------------------------------------------------
# 14 枚状态
# ----------------------------------------------------------------------------------------------------------
def test_fourteen_tile_state_carries_mask_and_recounts_unseen():
    s = base()
    s.tsumo(0, "2m").dahai(0, "2m", True)                        # e0 e1
    s.tsumo(1, "2s")                                             # e2
    s.dahai(1, "4p")                                             # e3：拆掉听牌
    r = s.run()
    assert r.st14[3, 1] and r.sh[3, 1] == 0 and r.mask[3, 1] == W5P and r.eff[3, 1] == 2
    assert not r.st14[4, 1] and r.sh[4, 1] > 0 and r.mask[4, 1] != W5P     # 重算了
    assert not r.fr[3, 1] and not r.fp[3, 1] and not r.fp[4, 1]
    # 自摸和了形
    s2 = base()
    s2.tsumo(0, "2m").dahai(0, "2m", True).tsumo(1, "5p")
    r2 = s2.run()
    assert r2.sh[3, 1] == -1 and r2.st14[3, 1] and r2.eff[3, 1] == 1 and r2.mask[3, 1] == W5P


def test_tsumogiri_reuses_the_mask_and_hand_change_recomputes_it():
    s = base()
    s.tsumo(1, "2s").dahai(1, "2s", True)                        # 摸切：向听数、标记沿用
    s.tsumo(1, "7s").dahai(1, "4p")                              # 打 4p：重算
    r = s.run()
    assert r.stats[FC.SX_MASK_REUSE] >= 1 and r.mask[2, 1] == W5P
    assert r.mask[4, 1] != W5P


def test_unseen_counts_follow_draws_and_kan_dora_indicators():
    s = base()
    s.tsumo(0, "5p").dahai(0, "5p", True)                        # 5p：2 → 1
    s.dora("5p")                                                 # 杠宝牌指示牌也是 5p：1 → 0（宝牌变成 6p）
    r = s.run()
    assert [int(r.eff[i, 1]) for i in range(4)] == [2, 1, 1, 0]
    # 宝牌：指示牌 4p（宝牌 5p）之外再加指示牌 5p（宝牌 6p）；座位 2 手里两枚 5p，座位 1 手里 6p 一枚
    assert list(r.dora[3]) == [0, 1, 2, 0]


def test_dora_counts_hand_and_melds_red_and_new_indicators():
    h2 = ["5pr", "5p"] + hand("2m258s39p2345z7z")                # 一枚赤五筒、一枚普通五筒
    s = base(h2=h2)
    assert list(s.run().dora[0]) == [0, 0, 3, 0]                 # 两枚 5p 是宝牌，赤五再加 1
    s.tsumo(0, "5p")                                             # e0
    s.dahai(0, "5p", True)                                       # e1
    s.pon(2, 0, "5p", ("5pr", "5p"))                             # e2：碰进 3 枚（含赤）
    s.dora("9p", seat=0)                                         # e3：新宝牌指示牌 9p（宝牌 1p）
    s.dahai(2, "9p")                                             # e4
    r = s.run()
    assert list(r.dora[1]) == [1, 0, 3, 0]                       # 座位 0 摸到的 5p 本身是宝牌
    assert list(r.dora[2]) == [0, 0, 3, 0]                       # 打出去就没有了
    assert list(r.dora[3]) == [0, 0, 4, 0]                       # 碰进手里的 5p 又多一枚（含在副露里）
    assert list(r.dora[4]) == [1, 0, 4, 1]                       # 新指示牌 9p：座位 0、3 手里各有一枚 1p
    assert list(r.dora[5]) == [1, 0, 4, 1]                       # 打出 9p 与宝牌无关
    # 打出赤五：宝牌少 2（赤 + 5p）
    s2 = base(h2=h2)
    s2.tsumo(2, "2m").dahai(2, "5pr")
    r2 = s2.run()
    assert r2.dora[2, 2] == 1


# ----------------------------------------------------------------------------------------------------------
# 听牌面只剩“第 5 枚”的手牌
# ----------------------------------------------------------------------------------------------------------
def test_hand_whose_only_winning_tile_would_be_a_fifth_copy_is_one_shanten_not_tenpai():
    """向听数库把“每种牌至多 4 枚”当硬约束：1111m 234p 567p 789s 要第 5 枚 1m 才能和，所以是一向听，不是听牌。
    因此向听数 0 的手牌牌种标记不会为空，字里的“标记为空”位（NOWAIT）在这个定义下从不出现。"""
    h1 = hand("1111m234567p789s")
    h3 = hand("49m147p147s1234z6z")
    s = Scn([H0, h1, H2, h3], "9s")
    s.tsumo(0, "2m").dahai(0, "2m", True)
    r = s.run()
    assert r.valid.all()
    assert r.sh[0, 1] == 1 and not r.nw.any() and not r.fr.any() and not r.fp.any()
    assert r.mask[0, 1] & bit("1m") == 0 and r.mask[0, 1] != 0


# ----------------------------------------------------------------------------------------------------------
# 内核的自我校验
# ----------------------------------------------------------------------------------------------------------
def test_cache_err_kyoku_is_skipped():
    s = base()
    s.err = 5
    s.tsumo(0, "2m").dahai(0, "2m", True)
    r = s.run()
    assert (r.words == FC.INVALID_WORD).all() and not r.valid.any()
    assert r.stats[FC.SX_KYOKU_ERRSKIP] == 1 and r.stats[FC.SX_KYOKU_BAD] == 0 and r.cnt == 4
    assert (r.mask == 0).all() and (r.dora == 0).all()


@pytest.mark.parametrize("bad, status", [
    ("unseen", FC.ST_UNSEEN_NEG), ("discard", FC.ST_HAND_COUNT), ("meld", FC.ST_BAD_MELD),
])
def test_inconsistent_kyoku_is_invalidated_not_corrupted(bad, status):
    s = base()
    if bad == "unseen":                                          # 1m 只剩 2 枚，被摸了 3 次
        s.tsumo(0, "1m").dahai(0, "1m", True).tsumo(1, "1m").dahai(1, "1m", True).tsumo(2, "1m")
    elif bad == "discard":                                       # 打出手里没有的牌
        s.tsumo(0, "2m").dahai(0, "9m")
    else:                                                        # 碰没有对应的副露行
        s.tsumo(0, "5p").dahai(0, "5p", True)
        s.ev.append((4, 2, T("5p"), 0))
    r = s.run()
    assert (r.words == FC.INVALID_WORD).all()
    assert r.stats[FC.SX_KYOKU_BAD] == 1 and r.stats[FC.SX_LASTERR] == status


def test_kyoku_too_long_for_the_record_field_is_rejected():
    s = base()
    for i in range(2100):                                        # 超过 4095 个事件：摸切同一张牌
        s.tsumo(0, "2m" if i % 2 == 0 else "3m")
        s.dahai(0, "2m" if i % 2 == 0 else "3m", True)
    r = s.run()
    assert (r.words == FC.INVALID_WORD).all() and r.stats[FC.SX_LASTERR] == FC.ST_TOO_LONG


def test_mask_never_includes_a_kind_outside_0_33_and_words_fit_16_bits():
    r = scenario_riichi_pass()
    assert (r.mask >> 34 == 0).all() and r.words.max() < (1 << 15)
    assert (r.eff <= FC.EFF_MASK).all()
    assert mask_of("5p") == W5P == 1 << 13 and mask_of("1m", "E") == 1 | 1 << 27
