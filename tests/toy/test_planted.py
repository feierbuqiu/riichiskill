"""植入错误：每种错误都能被量化，且对照（正确做法）保持无偏。"""
import numpy as np
import pytest

from riichiskill.toy import estimator as ES
from riichiskill.toy import planted as PL
from riichiskill.toy.policies import ConstPolicy, Profile, Weird, leaf_weights, random_profile

TOL = 1e-12


def _summ(en, w, fn):
    Ri = en.R[:, 0]
    corr, parts = fn(Ri)
    return PL.summarize(w, Ri, corr, parts)


@pytest.mark.parametrize("fam", ["random", "exact"])
def test_first_part_errors(en2, en3, fam):
    for en in (en2, en3):
        prof = random_profile(en.n, 41)
        other = random_profile(en.n, 42)
        w = leaf_weights(en, prof)
        base = _summ(en, w, lambda R: PL.correct(en, w, R, fam, 0, 5))
        assert base["bias"] < TOL and base["b_max"] < TOL and base["c_max"] < TOL
        peek = _summ(en, w, lambda R: PL.peek_next_wall_tile(en, w, R, fam, 0, 5, 2.0))
        assert peek["bias"] > 1e-3 and peek["b_max"] > 1e-3
        for mode in ("omit_kind0", "opp_unseen"):
            s = _summ(en, w, lambda R: PL.wrong_unseen(en, w, R, fam, 0, 5, mode))
            assert s["bias"] > 1e-3 and s["b_max"] > 1e-2, (mode, s)
        flip = _summ(en, w, lambda R: PL.sign_flipped(en, w, R, fam, 0, 5))
        assert flip["bias"] < TOL and flip["b_max"] < TOL          # 均值不变，条件均值仍为 0
        if fam == "exact":
            # 理论：翻转后方差比 = 1 + 3(1 − 正确估计量的方差比)
            assert abs(flip["var_ratio"] - (1 + 3 * (1 - base["var_ratio"]))) < 1e-9
            assert flip["var_ratio"] > 1.0 > base["var_ratio"]
        matched = _summ(en, w, lambda R: PL.correct_opponent_decisions(en, w, R, fam, 0, 5, prof))
        assert matched["bias"] < TOL and matched["b_max"] < TOL and matched["c_max"] < TOL
        mism = _summ(en, w, lambda R: PL.correct_opponent_decisions(en, w, R, fam, 0, 5, other))
        assert mism["bias"] > 1e-3 and mism["b_max"] > 1e-2
        if fam == "exact":
            assert matched["var_ratio"] < base["var_ratio"]       # 按真实策略多修一层，方差更低


@pytest.mark.parametrize("fam", ["exact", "random"])
def test_indicator_timeline(en2d, fam):
    en = en2d
    aware = Profile([Weird("dora_chaser"), Weird("dora_chaser")])
    blind = Profile([Weird("contrarian"), ConstPolicy(1.0, 0.0)])
    wa, wb = leaf_weights(en, aware), leaf_weights(en, blind)
    for pl in ("true", "early", ("late", 0)):                      # 对照：不会有偏
        for w in (wa, wb):
            s = _summ(en, w, lambda R: PL.timeline_estimator(en, w, R, fam, 0, 5, pl))
            assert s["bias"] < TOL and s["b_max"] < TOL and s["c_max"] < TOL, (pl, s)
    # 玩家看过指示牌再决策，指示牌节点推后：有偏、条件均值不为零
    worst_bias = 0.0
    for d in (1, 2, 3):
        s = _summ(en, wa, lambda R: PL.timeline_estimator(en, wa, R, fam, 0, 5, ("late", d)))
        assert s["b_max"] > 0.1
        worst_bias = max(worst_bias, s["bias"])
    assert worst_bias > 1e-3
    # 玩家没看过指示牌：推后后均值仍无偏，但节点间不再不相关
    for d in (1, 2, 3):
        s = _summ(en, wb, lambda R: PL.timeline_estimator(en, wb, R, fam, 0, 5, ("late", d)))
        assert s["bias"] < TOL and s["b_max"] < TOL
        assert s["c_max"] > 1e-3
