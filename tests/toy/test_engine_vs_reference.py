"""穷举器（Numba）与纯 Python 参照实现逐叶一致；规则与键的基本性质。"""
import numpy as np
import pytest

from riichiskill.toy import rules as RU
from riichiskill.toy.engine import enumerate_game
from riichiskill.toy.policies import Profile, ConstPolicy, leaf_weights, random_profile
from riichiskill.toy.reference import leaves_of_shuffle


def test_shuffle_count_and_composition():
    sh = RU.all_shuffles()
    assert sh.shape == (34650, 12)
    assert len({tuple(r) for r in sh.tolist()}) == 34650
    for k in range(3):
        assert np.all((sh == k).sum(axis=1) == 4)


def test_hand_value_rules():
    assert RU.hand_value([3, 0, 0]) == 4.0 and RU.hand_value([0, 3, 0]) == 6.0 and RU.hand_value([0, 0, 3]) == 8.0
    assert RU.hand_value([1, 1, 1]) == 2.0
    assert RU.hand_value([2, 1, 0]) is None and RU.hand_value([0, 1, 2]) is None
    # 宝牌：指示牌种 0 → 宝牌种 1；和牌里每枚宝牌种加 2
    assert RU.hand_value([1, 1, 1], ind=0) == 4.0
    assert RU.hand_value([0, 3, 0], ind=0) == 12.0
    assert RU.hand_value([3, 0, 0], ind=0) == 4.0


def test_key_roundtrip():
    k = RU.state_key(RU.TAG_RON, [[1, 1, 0], [0, 2, 0]], [2, 0, 1], 2, 1)
    d = RU.decode_state(k)
    assert d["tag"] == RU.TAG_RON and d["actor"] == 1 and d["nd"] == 3 and d["disc"] == [2, 0, 1] and d["ind"] == 2
    assert d["hands"][0] == [1, 1, 0] and d["hands"][1] == [0, 2, 0]


@pytest.mark.parametrize("n,dora", [(2, False), (3, False), (2, True), (3, True)])
def test_engine_matches_reference_leaf_by_leaf(n, dora):
    en = enumerate_game(n, dora)
    rng = np.random.default_rng(7)
    picks = sorted(set(rng.integers(0, 34650, 150).tolist()) | {0, 34649})
    sh = en.shuffles
    lo = np.searchsorted(en.leaf_shuffle, picks, side="left")
    hi = np.searchsorted(en.leaf_shuffle, picks, side="right")
    j0 = 1 + int(dora)
    for s, a, b in zip(picks, lo, hi):
        ref = leaves_of_shuffle(sh[s], n, en.K, dora)
        assert b - a == len(ref), (s, b - a, len(ref))
        for li, (R, rpath, dpath) in zip(range(a, b), ref):
            assert np.allclose(en.R[li], R, atol=1e-12)
            nd = int(en.ndec[li])
            assert nd == len(dpath)
            for q, (key, act) in enumerate(dpath):
                assert int(en.dstate_keys[en.dstate_id[li, q]]) == key and int(en.dact[li, q]) == act
            for q in range(en.NR):
                if q < len(rpath):
                    assert int(en.pre_keys[en.r_pre[li, q]]) == rpath[q][0] and int(en.r_out[li, q]) == rpath[q][1]
                else:
                    assert en.r_pre[li, q] == -1
        # 随机节点槽位：配牌 [指示牌] 摸牌
        assert en.NR == j0 + en.K


def test_weights_sum_to_one_and_zero_sum(en_all):
    en = en_all
    for prof in (random_profile(en.n, 3), Profile([ConstPolicy(0.0, 1.0)] * en.n), Profile([ConstPolicy(1.0, 0.0)] * en.n)):
        w = leaf_weights(en, prof)
        assert abs(w.sum() - 1.0) < 1e-12
    assert np.abs(en.R.sum(axis=1)).max() < 1e-12


def test_weights_vs_python_reference_expected_score(en2):
    """子样本上：穷举器权重算出的期望得分 = 纯 Python 递归按策略概率算出的期望得分。"""
    en = en2
    prof = random_profile(2, 11)
    p1 = prof.p1_states(en)
    w = leaf_weights(en, prof, p1)
    rng = np.random.default_rng(5)
    picks = rng.integers(0, 34650, 60)
    lo = np.searchsorted(en.leaf_shuffle, picks, side="left")
    hi = np.searchsorted(en.leaf_shuffle, picks, side="right")
    tot_engine = sum(float((w[a:b][:, None] * en.R[a:b]).sum(axis=0)[0]) for a, b in zip(lo, hi))
    key2id = {int(k): i for i, k in enumerate(en.dstate_keys)}
    tot_ref = 0.0
    for s in picks:
        for R, rpath, dpath in leaves_of_shuffle(en.shuffles[s], 2, 6, False):
            pr = 1.0
            for key, act in dpath:
                q = p1[key2id[key]]
                pr *= q if act == 1 else 1 - q
            tot_ref += en.prior * pr * R[0]
    assert abs(tot_engine - tot_ref) < 1e-12


def _leaves_of(en, tiles):
    """某个具体洗牌结果下的全部叶子：[(得分, [(决策类型标签, 动作)...])]。"""
    s = int(np.nonzero((en.shuffles == np.array(tiles, np.int8)).all(axis=1))[0][0])
    a, b = np.searchsorted(en.leaf_shuffle, [s, s + 1])
    out = []
    for li in range(a, b):
        dec = [(RU.decode_state(en.dstate_keys[en.dstate_id[li, q]])["tag"], int(en.dact[li, q])) for q in range(en.ndec[li])]
        out.append((tuple(float(x) for x in en.R[li]), dec))
    return out


def test_hand_checked_two_player_scenarios(en2):
    # 座位0 {0,0}，座位1 {1,1}；座位0 第一摸是 0 → 刻子 000，自摸 4 点，没有决策
    lv = _leaves_of(en2, [0, 0, 1, 1, 0, 1, 2, 2, 2, 2, 0, 1])
    assert lv == [((4.0, -4.0), [])]
    # 座位0 第一摸是 1 → {0,0,1}：动作 0 = 打 1（留对子），座位1 {1,1} 加 1 成 111（6 点）可荣和
    lv = _leaves_of(en2, [0, 0, 1, 1, 1, 2, 0, 0, 2, 2, 2, 1])
    assert ((-6.0, 6.0), [(RU.TAG_DISC, 0), (RU.TAG_RON, 1)]) in lv
    # 动作 1 = 打 0（拆对子）：座位1 {1,1}+0 不成和牌形，没有荣和决定
    assert all(dec[1][0] != RU.TAG_RON for _, dec in lv if dec and dec[0] == (RU.TAG_DISC, 1))
    # 荣和的叶子恰好一个（座位0 第一次打牌后）
    assert sum(1 for R, dec in lv if len(dec) == 2 and dec[0] == (RU.TAG_DISC, 0) and dec[1] == (RU.TAG_RON, 1)) == 1


def test_hand_checked_three_player_head_bump(en3):
    # 座位0 {0,2} 摸 2 → {0,2,2}；动作 1 打 2：座位1 {0,1}、座位2 {0,1} 都可凭 2 成顺子（2 点）荣和，座位1 先
    lv = _leaves_of(en3, [0, 2, 0, 1, 0, 1, 2, 0, 1, 1, 2, 2])
    D, Rn = RU.TAG_DISC, RU.TAG_RON
    assert ((-2.0, 2.0, 0.0), [(D, 1), (Rn, 1)]) in lv
    assert ((-2.0, 0.0, 2.0), [(D, 1), (Rn, 0), (Rn, 1)]) in lv
    # 座位1 荣和之后座位2 不再有决定：以 (D,1),(Rn,1) 开头的叶子没有第三个决策
    assert [dec for _, dec in lv if dec[:2] == [(D, 1), (Rn, 1)]] == [[(D, 1), (Rn, 1)]]
