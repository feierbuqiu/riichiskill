"""点数重算的测试：标准点数表、本场与供托、双响、包牌。数字都是天凤规则下的已知结果。"""
import pytest

from riichiskill.scoring.points import (Win, base_points, ceil100, ron_order, score_hand, score_win, win_points,
                                        yakuman_multiple)


def test_ceil100():
    assert ceil100(0) == 0 and ceil100(1) == 100 and ceil100(100) == 100 and ceil100(101) == 200 and ceil100(960) == 1000


@pytest.mark.parametrize("han,fu,yk,base", [
    (1, 30, 0, 240), (2, 30, 0, 480), (3, 30, 0, 960), (4, 30, 0, 1920),          # 4 番 30 符不进满贯
    (4, 40, 0, 2000), (3, 70, 0, 2000), (3, 60, 0, 1920), (2, 110, 0, 1760),
    (5, 30, 0, 2000), (6, 30, 0, 3000), (7, 30, 0, 3000), (8, 30, 0, 4000), (10, 30, 0, 4000),
    (11, 30, 0, 6000), (12, 30, 0, 6000), (13, 30, 0, 8000), (21, 30, 0, 8000),
    (0, 0, 1, 8000), (0, 0, 2, 16000), (0, 0, 3, 24000),
])
def test_base_points(han, fu, yk, base):
    assert base_points(han, fu, yk) == base


def test_base_points_rejects_no_yaku():
    with pytest.raises(ValueError):
        base_points(0, 30)


@pytest.mark.parametrize("han,fu,dealer_win,tsumo,expect_points", [
    (1, 30, False, False, 1000), (1, 30, True, False, 1500),
    (1, 30, False, True, 500 + 300 + 300), (1, 30, True, True, 3 * 500),
    (4, 30, False, False, 7700), (4, 30, True, False, 11600),
    (4, 30, False, True, 3900 + 2000 + 2000), (4, 30, True, True, 3 * 3900),
    (5, 30, False, False, 8000), (5, 30, True, False, 12000),
    (5, 30, False, True, 4000 + 2000 + 2000), (5, 30, True, True, 3 * 4000),
    (6, 30, False, False, 12000), (8, 30, False, False, 16000), (11, 30, False, False, 24000),
    (13, 30, False, False, 32000), (13, 30, True, False, 48000),
])
def test_win_points(han, fu, dealer_win, tsumo, expect_points):
    winner, dealer = (0, 0) if dealer_win else (1, 0)
    assert win_points(han=han, fu=fu, winner=winner, dealer=dealer, is_tsumo=tsumo) == expect_points


def test_ron_child_with_honba_and_sticks():
    # 子家 2 号座和了 3 号座的铳，30 符 4 番 7700，两本场，场上 3 根供托
    d = score_win(han=4, fu=30, winner=2, dealer=0, is_tsumo=False, loser=3, honba=2, sticks=3)
    assert d == (0, 0, 7700 + 600 + 3000, -(7700 + 600))
    assert sum(d) == 3000


def test_tsumo_child_with_honba():
    # 30 符 4 番自摸 2000 / 3900，一本场：每个付款人多付 100
    d = score_win(han=4, fu=30, winner=1, dealer=0, is_tsumo=True, honba=1, sticks=0)
    assert d == (-(3900 + 100), 3900 + 2000 + 2000 + 300, -(2000 + 100), -(2000 + 100))
    assert sum(d) == 0                                       # 本场由付款人付，和了者收走，四家合计不变


def test_tsumo_dealer():
    d = score_win(han=5, fu=30, winner=0, dealer=0, is_tsumo=True, honba=0, sticks=1)
    assert d == (12000 + 1000, -4000, -4000, -4000)


def test_yakuman_ron_and_tsumo():
    assert score_win(han=0, fu=0, yakuman=1, winner=1, dealer=0, is_tsumo=False, loser=2) == (0, 32000, -32000, 0)
    assert score_win(han=0, fu=0, yakuman=1, winner=0, dealer=0, is_tsumo=False, loser=2) == (48000, 0, -48000, 0)
    assert score_win(han=0, fu=0, yakuman=1, winner=1, dealer=0, is_tsumo=True) == (-16000, 32000, -8000, -8000)
    assert score_win(han=0, fu=0, yakuman=2, winner=1, dealer=0, is_tsumo=False, loser=2) == (0, 64000, -64000, 0)


def test_yakuman_multiple_counts_distinct_ids():
    assert yakuman_multiple([]) == 0
    assert yakuman_multiple([41]) == 1            # 四暗刻单骑：天凤算 1 倍
    assert yakuman_multiple([49]) == 1            # 大四喜：1 倍
    assert yakuman_multiple([39, 42]) == 2        # 大三元加字一色
    assert yakuman_multiple([50, 42, 40]) == 3


def test_pao_tsumo_pays_everything_including_honba():
    # 大三元自摸，3 号座包牌；子家 2 号座和了，亲家 1，一本场，一根供托
    d = score_win(han=0, fu=0, yakuman=1, winner=2, dealer=1, is_tsumo=True, honba=1, sticks=1, pao=3)
    assert d == (0, 0, 32000 + 300 + 1000, -(32000 + 300))


def test_pao_ron_split_and_honba_on_pao():
    # 大三元荣和，放铳者 2，包牌者 3，和了者 0（子家，亲家是 1），两本场
    d = score_win(han=0, fu=0, yakuman=1, winner=0, dealer=1, is_tsumo=False, loser=2, honba=2, sticks=0, pao=3)
    assert d == (32000 + 600, 0, -16000, -(16000 + 600))
    # 亲家和了
    d = score_win(han=0, fu=0, yakuman=1, winner=1, dealer=1, is_tsumo=False, loser=0, honba=0, sticks=1, pao=3)
    assert d == (-24000, 48000 + 1000, 0, -24000)


def test_pao_equal_to_loser_is_plain_ron():
    d = score_win(han=0, fu=0, yakuman=1, winner=0, dealer=1, is_tsumo=False, loser=2, honba=1, pao=2)
    assert d == (32300, 0, -32300, 0)


def test_double_ron_order_and_honba_sticks_go_to_first_winner():
    # 放铳者 2，下家是 3，对家 0，上家 1：顺序 3, 0, 1
    assert ron_order([0, 3], 2) == [3, 0]
    assert ron_order([1, 0], 2) == [0, 1]
    wins = [Win(winner=0, han=5, fu=30), Win(winner=3, han=4, fu=30)]
    d = score_hand(wins, dealer=1, is_tsumo=False, loser=2, honba=3, sticks=2)
    # 3 号座（下家）先：7700 + 900 + 2000 ；0 号座只拿 8000
    assert d == (8000, 0, -(7700 + 900) - 8000, 7700 + 900 + 2000)
    assert sum(d) == 2000


def test_double_ron_dealer_second():
    wins = [Win(winner=0, han=4, fu=30), Win(winner=1, han=4, fu=30)]    # 亲家 0，放铳者 3：先 0 后 1？(0-3)%4=1,(1-3)%4=2
    d = score_hand(wins, dealer=0, is_tsumo=False, loser=3, honba=1, sticks=0)
    assert d == (11600 + 300, 7700, 0, -(11600 + 300 + 7700))


def test_triple_ron_rejected_and_tsumo_multi_rejected():
    wins = [Win(0, 1, 30), Win(1, 1, 30), Win(2, 1, 30)]
    with pytest.raises(ValueError):
        score_hand(wins, dealer=0, is_tsumo=False, loser=3, honba=0, sticks=0)
    with pytest.raises(ValueError):
        score_hand(wins[:2], dealer=0, is_tsumo=True, loser=None, honba=0, sticks=0)


def test_ron_needs_loser():
    with pytest.raises(ValueError):
        score_win(han=1, fu=30, winner=0, dealer=0, is_tsumo=False, loser=None)
    with pytest.raises(ValueError):
        score_win(han=1, fu=30, winner=0, dealer=0, is_tsumo=False, loser=0)
