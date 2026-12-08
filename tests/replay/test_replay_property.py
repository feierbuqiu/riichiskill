"""性质测试：随机生成合法对局（replay_gen），内核与纯 Python 参考实现逐事件一致，并满足守恒与节点计数关系。"""
from __future__ import annotations

import random

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import replay_gen as G
from replay_cmp import compare_game, to_bytes
from riichiskill.replay import api
from riichiskill.replay import consts as C

# derandomize：每次运行用同一批例子（可复现）；database=None：不在仓库里留 .hypothesis 目录
SETTINGS = settings(max_examples=150, deadline=None, derandomize=True, database=None,
                    suppress_health_check=[HealthCheck.too_slow])


def make_game(seed, n_kyoku=3, p_call=1.0, p_kan=1.0, p_reach=1.0, p_end=1.0, p_suufon=0.0):
    return to_bytes(G.gen_game(random.Random(seed), n_kyoku, p_call, p_kan, p_reach, p_end, p_suufon))


@SETTINGS
@given(seed=st.integers(0, 2**31 - 1), n_kyoku=st.integers(1, 4),
       p_call=st.sampled_from([0.0, 1.0, 2.5]), p_kan=st.sampled_from([0.0, 1.0, 4.0]),
       p_reach=st.sampled_from([0.0, 1.0, 3.0]), p_end=st.sampled_from([0.2, 1.0, 3.0]),
       p_suufon=st.sampled_from([0.0, 0.0, 0.4]))
def test_generated_game_matches_reference(ws, seed, n_kyoku, p_call, p_kan, p_reach, p_end, p_suufon):
    data = make_game(seed, n_kyoku, p_call, p_kan, p_reach, p_end, p_suufon)
    ga, table = compare_game(data, ws)
    # 每个节点的概率之和为 1，未见牌向量非负，总数等于各牌种之和
    P = api.node_probs(table)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert (table["n"] >= 0).all()
    assert (table["total"] == table["n"].sum(axis=1)).all()
    # 开出的牌在节点发生时是有的
    ok = table["tile"] < 37
    idx = np.nonzero(ok)[0]
    assert (table["n"][idx, table["tile"][idx]] > 0).all()
    # 每个小局恰有一个开局宝牌节点，且排在这个小局所有节点的最前
    for k in range(ga.n_kyoku):
        tk = table[table["kyoku"] == k]
        assert tk["kind"][0] == C.NK_OPEN_DORA and (tk["kind"] == C.NK_OPEN_DORA).sum() == 1
        assert tk["total"][0] == 84
    # 节点个数与事件个数的关系：摸牌与岭上节点数 = tsumo 事件数；杠宝牌节点数 = dora 事件数
    ev_types = ga.ev[:, 0]
    assert ((table["kind"] == C.NK_DRAW) | (table["kind"] == C.NK_RINSHAN)).sum() == (ev_types == C.EV_TSUMO).sum()
    assert (table["kind"] == C.NK_KAN_DORA).sum() == (ev_types == C.EV_DORA).sum()


@SETTINGS
@given(seed=st.integers(0, 2**31 - 1))
def test_generated_game_has_zero_errors_at_all_check_levels(ws, seed):
    data = make_game(seed, 4)
    for level in (0, 1, 2):
        ga = api.parse_bytes(data, ws)
        r = api.replay_arrays(ga, check=level, ws=ws)
        assert r.status == 0 and r.errors == []


def test_generator_reaches_all_interesting_endings(ws):
    """生成器要真能产出各种结局，否则上面的性质测试没有意义。"""
    seen_result = set()
    seen_ev = set()
    pending = set()
    configs = [dict(p_call=2.0, p_kan=4.0, p_reach=3.0, p_end=2.0, p_suufon=0.2),
               dict(p_call=1.0, p_kan=1.0, p_reach=1.0, p_end=0.05)]
    for cfg in configs:
        for seed in range(300):
            data = make_game(seed, 4, **cfg)
            ga = api.parse_bytes(data, ws)
            r = api.replay_arrays(ga, ws=ws)
            assert r.status == 0, (seed, r.errors)
            for k in range(ga.n_kyoku):
                seen_result.add(int(ga.kh[k, C.KH_RESULT]))
                v = int(ga.kh[k, C.KH_ABORT_PEND])
                if v & 15:
                    pending.add((v >> 4) & 15 != 0)
            seen_ev |= set(int(t) for t in np.unique(ga.ev[:, 0]))
    for need in (C.RES_RON, C.RES_TSUMO, C.RES_DOUBLE_RON, C.RES_EXHAUSTIVE, C.RES_SUUFON, C.RES_KYUUSHU):
        assert need in seen_result, f"生成器没有产出结果种类 {C.RES_NAMES[need]}"
    for need in (C.EV_CHI, C.EV_PON, C.EV_DAIMINKAN, C.EV_ANKAN, C.EV_KAKAN, C.EV_REACH, C.EV_REACH_ACCEPTED,
                 C.EV_DORA, C.EV_HORA, C.EV_RYUKYOKU):
        assert need in seen_ev, f"生成器没有产出事件 {need}"
    assert pending == {True, False}, "中途流局里宣言立直的座位，付与不付 1000 点两种情形都应出现"


@pytest.mark.parametrize("seed", range(8))
def test_check_levels_agree_on_node_tables(ws, seed):
    """检查级别不影响节点输出：级别 0、1、2 得到完全一样的节点表。"""
    data = make_game(seed, 3)
    tabs = []
    for level in (0, 1, 2):
        ga = api.parse_bytes(data, ws)
        r = api.replay_arrays(ga, check=level, nodes=True, ws=ws)
        assert r.status == 0
        tabs.append(r.nodes.copy())
    assert np.array_equal(tabs[0], tabs[1]) and np.array_equal(tabs[1], tabs[2])


def test_calibration_accumulators_equal_node_table(ws):
    """校准累计量（O、E、V）与从节点表重新算出来的一致。"""
    data = make_game(11, 4, p_call=2.0, p_kan=3.0, p_reach=2.0)
    ga = api.parse_bytes(data, ws)
    ws.ACC[:] = 0
    r = api.replay_arrays(ga, check=2, acc=True, nodes=True, ws=ws)
    assert r.status == 0
    tab = api.node_table(r.nodes)
    acc = ws.ACC.copy()
    P = api.node_probs(tab)
    n_cell = np.zeros(C.N_CELL, np.int64)
    O = np.zeros((C.N_CELL, 37))
    E = np.zeros((C.N_CELL, 37))
    V = np.zeros((C.N_CELL, 37))
    for i in range(len(tab)):
        seg = 0
        t = int(tab["turn"][i])
        if t > 0:
            seg = 0 if t <= 3 else 1 if t <= 6 else 2 if t <= 9 else 3 if t <= 12 else 4
        cell = ((int(tab["kind"][i]) * 5 + seg) * 3 + int(tab["pstate"][i])) * 3 + int(tab["nreach"][i])
        O[cell, tab["tile"][i]] += 1
        E[cell] += P[i]
        V[cell] += P[i] * (1 - P[i])
    assert np.array_equal(acc[0], O)
    assert np.allclose(acc[1], E) and np.allclose(acc[2], V)
