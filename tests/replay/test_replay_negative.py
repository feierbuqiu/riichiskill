"""故意弄坏的输入：引擎必须认出来，并指明是哪一类错误。"""
from __future__ import annotations

import random

import numpy as np
import pytest

import replay_gen as G
from replay_cmp import to_bytes
from riichiskill.replay import api
from riichiskill.replay import consts as C


def make(seed, n=3, **kw):
    return api.parse_bytes(to_bytes(G.gen_game(random.Random(seed), n, **kw)))


def make_long(first_seed, need=8, n=3, **kw):
    """找一个第一个小局至少有 need 次打牌的对局。"""
    for seed in range(first_seed, first_seed + 500):
        ga = make(seed, n, **kw)
        if int((ga.kyoku_events(0)[:, 0] == C.EV_DAHAI).sum()) >= need:
            return ga
    raise AssertionError("生成器没有产出足够长的小局")


def codes(res):
    return [e[2] for e in res.errors]


def test_baseline_is_clean(ws):
    ga = make(1)
    assert api.replay_arrays(ga, ws=ws).status == 0


def test_discard_not_in_hand(ws):
    ga = make_long(2)
    evs = ga.kyoku_events(0)
    rel = int(np.nonzero(evs[:, 0] == C.EV_DAHAI)[0][5])
    err, trace = api.kyoku_trace(ga, 0, ws=ws)
    dec = api.decode_snapshot(trace[rel])
    seat = int(evs[rel, 1])
    missing = [c for c in range(37) if dec["hand"][seat, c] == 0]
    evs[rel, 2] = missing[0]
    r = api.replay_arrays(ga, ws=ws)
    assert C.ERR_DISCARD_NOT_IN_HAND in codes(r)
    assert r.errors[0][0] == 0 and r.errors[0][1] == rel


def test_draw_of_a_tile_that_has_no_unseen_copy(ws):
    for seed in range(20):
        ga = make(seed)
        evs = ga.kyoku_events(0)
        err, trace = api.kyoku_trace(ga, 0, ws=ws)
        for rel in np.nonzero(evs[:, 0] == C.EV_TSUMO)[0]:
            dec = api.decode_snapshot(trace[int(rel)])
            gone = [c for c in range(37) if dec["n"][c] == 0]
            if gone:
                evs[int(rel), 2] = gone[0]
                r = api.replay_arrays(ga, ws=ws)
                assert r.errors[0][2] == C.ERR_DRAW_UNSEEN_ZERO
                assert r.errors[0][1] == int(rel)
                return
    pytest.fail("没有找到可以篡改的摸牌事件")


def test_wrong_delta_breaks_the_score_chain(ws):
    ga = make(3, 3)
    assert api.replay_arrays(ga, ws=ws).status == 0
    kh = ga.kh
    if kh[0, C.KH_NHORA] > 0:
        kh[0, C.KH_H1 + C.H_DELTA + 0] += 100
    else:
        kh[0, C.KH_RY_DELTA0] += 100
    r = api.replay_arrays(ga, ws=ws)
    assert r.errors and r.errors[0][2] == C.ERR_SCORE_CHAIN and r.errors[0][0] == 0


def test_wrong_kyotaku_breaks_the_kyotaku_chain(ws):
    ga = make(4, 3)
    ga.kh[1, C.KH_KYOTAKU] += 1
    r = api.replay_arrays(ga, ws=ws)
    assert r.errors and r.errors[0][2] == C.ERR_KYOTAKU_CHAIN


def _find_abort_with_pending(ws, want_paid):
    for seed in range(3000):
        ga = make(seed, 4, p_call=1.0, p_reach=3.0, p_end=2.0)
        r = api.replay_arrays(ga, ws=ws)
        assert r.status == 0, (seed, r.errors)
        for k in range(ga.n_kyoku - 1):
            v = int(ga.kh[k, C.KH_ABORT_PEND])
            if (v & 15) and (v & 256) and (((v >> 4) & 15) != 0) == want_paid:
                return ga, k, v
    pytest.fail("生成器里没找到所需的中途流局")


def test_pending_riichi_stick_paid_or_not_both_accepted(ws):
    for want_paid in (True, False):
        ga, k, v = _find_abort_with_pending(ws, want_paid)
        assert (((v >> 4) & 15) != 0) == want_paid


def test_pending_riichi_stick_must_be_exactly_one_thousand(ws):
    ga, k, v = _find_abort_with_pending(ws, False)
    seat = (v & 15).bit_length() - 1
    ga.kh[k + 1, C.KH_SCORE0 + seat] -= 500            # 既不是原点数，也不是少 1000
    r = api.replay_arrays(ga, ws=ws)
    assert r.errors and r.errors[0][2] == C.ERR_SCORE_CHAIN


def test_pending_riichi_stick_must_match_the_kyotaku_count(ws):
    ga, k, v = _find_abort_with_pending(ws, True)
    ga.kh[k + 1, C.KH_KYOTAKU] += 1                    # 少了 1000 点却没多出供托
    r = api.replay_arrays(ga, ws=ws)
    assert r.errors and r.errors[0][2] == C.ERR_KYOTAKU_CHAIN


def test_non_pending_seat_must_not_lose_one_thousand(ws):
    """只有“宣言了立直却没有 reach_accepted”的座位可以少 1000 点；别的座位少了就是点数衔接错误。"""
    ga, k, v = _find_abort_with_pending(ws, False)
    other = [s for s in range(4) if not (v >> s) & 1][0]
    ga.kh[k + 1, C.KH_SCORE0 + other] -= 1000
    r = api.replay_arrays(ga, ws=ws)
    assert r.errors and r.errors[0][2] == C.ERR_SCORE_CHAIN


def test_wrong_actor_on_discard(ws):
    ga = make_long(5)
    evs = ga.kyoku_events(0)
    rel = int(np.nonzero(evs[:, 0] == C.EV_DAHAI)[0][3])
    evs[rel, 1] = (evs[rel, 1] + 1) % 4
    assert api.replay_arrays(ga, ws=ws).status != 0


def test_five_copies_of_a_tile_in_the_opening_hands(ws):
    ga = make(6)
    ga.kh[0, C.KH_TEHAI0: C.KH_TEHAI0 + 5] = 0          # 座位 0 的头 5 枚都是 1m
    r = api.replay_arrays(ga, ws=ws)
    assert r.errors and r.errors[0][2] in (C.ERR_KYOKU_HEADER, C.ERR_CONSERVE_TILE)


def test_chi_with_an_impossible_shape(ws):
    for seed in range(60):
        ga = make(seed, 2, p_call=3.0)
        rows = np.nonzero(ga.meld[:, 0] == C.EV_CHI)[0]
        if len(rows):
            ga.meld[int(rows[0]), 4] = 33       # 北：不可能与别的牌构成顺子
            r = api.replay_arrays(ga, ws=ws)
            assert r.errors and r.errors[0][2] in (C.ERR_CALL_SHAPE, C.ERR_CALL_CONSUMED)
            return
    pytest.fail("没有找到吃")


def test_hora_whose_header_names_a_different_winner(ws):
    for seed in range(60):
        ga = make(seed, 2, p_end=3.0)
        for k in range(ga.n_kyoku):
            if ga.kh[k, C.KH_NHORA] > 0:
                ga.kh[k, C.KH_H1 + C.H_ACTOR] = (ga.kh[k, C.KH_H1 + C.H_ACTOR] + 1) % 4
                r = api.replay_arrays(ga, ws=ws)
                assert r.errors and r.errors[0][2] == C.ERR_HORA_STATE
                return
    pytest.fail("没有找到和了")
