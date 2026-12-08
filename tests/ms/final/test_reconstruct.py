# -*- coding: utf-8 -*-
"""MS-FINAL 重建模块的单元测试：精确枚举与暴力逐张抽取一致、倾斜、杠宝牌翻开时机、取整。"""
import itertools
import json
import math
from pathlib import Path

import numpy as np

from riichiskill.ms.final import reconstruct as R
from riichiskill.replay import consts as RC
from riichiskill.scoring.ura import DORA_OF_T37


def _brute(hands34, kan_on, ura_on, m_kan, m_ura, unseen37, tilt_w=None):
    tiles = [t for t in range(37) for _ in range(int(unseen37[t]))]
    nw = len(hands34)
    out = {}
    tot = 0.0
    for seq in itertools.permutations(range(len(tiles)), m_kan + m_ura):
        add = [0] * nw
        kadd = [0] * nw
        for i, idx in enumerate(seq):
            d = DORA_OF_T37[tiles[idx]]
            for w in range(nw):
                v = hands34[w][d]
                if i < m_kan and kan_on[w]:
                    add[w] += v
                    kadd[w] += v
                elif i >= m_kan and ura_on[w]:
                    add[w] += v
        p = 1.0
        if tilt_w is not None:
            p = math.exp(sum(tilt_w[w] * kadd[w] for w in range(nw) if kan_on[w]))
        out[tuple(add)] = out.get(tuple(add), 0.0) + p
        tot += p
    return {k: v / tot for k, v in out.items()}


def _small_case():
    unseen = np.zeros(37, np.int64)
    for t, c in ((0, 2), (1, 1), (4, 1), (34, 1), (27, 2), (31, 1)):
        unseen[t] = c
    h1 = [0] * 34
    h2 = [0] * 34
    for t, c in ((1, 2), (2, 1), (5, 1), (28, 3)):
        h1[t] = c
    for t, c in ((1, 1), (5, 2), (32, 2)):
        h2[t] = c
    return [h1, h2], unseen


def test_enumeration_matches_bruteforce():
    hands, unseen = _small_case()
    for kan_on, ura_on, mk, mu in (([True, True], [True, False], 1, 2), ([True, False], [True, True], 0, 1), ([True, True], [False, True], 2, 3)):
        got = R.indicator_distribution(hands, kan_on, ura_on, mk, mu, unseen)
        want = _brute(hands, kan_on, ura_on, mk, mu, unseen)
        assert set(got) == set(want)
        for k in want:
            assert abs(got[k] - want[k]) < 1e-12


def test_tilt_matches_bruteforce_and_zero_tilt():
    hands, unseen = _small_case()
    tw = [0.7, -0.4]
    got = R.indicator_distribution(hands, [True, True], [True, False], 2, 3, unseen, tilt_w=tw)
    want = _brute(hands, [True, True], [True, False], 2, 3, unseen, tilt_w=tw)
    for k in want:
        assert abs(got[k] - want[k]) < 1e-12
    a = R.indicator_distribution(hands, [True, True], [True, False], 2, 3, unseen, tilt_w=[0.0, 0.0])
    b = R.indicator_distribution(hands, [True, True], [True, False], 2, 3, unseen)
    assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-12 for k in a)


def test_tilt_raises_expected_kan_dora():
    hands, unseen = _small_case()
    base = R.indicator_distribution(hands, [True, True], [False, False], 1, 0, unseen)
    up = R.indicator_distribution(hands, [True, True], [False, False], 1, 0, unseen, tilt_w=[1.0, 0.0])
    m0 = sum(k[0] * p for k, p in base.items())
    m1 = sum(k[0] * p for k, p in up.items())
    assert m1 > m0


def _ev(rows):
    ev = np.zeros((len(rows), 4), np.uint8)
    for i, (t, a, tile) in enumerate(rows):
        ev[i] = (t, a, tile, 0)
    return ev


def test_kan_dora_reveal_timing():
    # 暗杠立即翻开
    ev = _ev([(RC.EV_TSUMO, 0, 5), (RC.EV_ANKAN, 0, 5), (RC.EV_TSUMO, 0, 6)])
    assert R.kan_dora_revealed(ev, 0, len(ev)) == 1
    # 大明杠：开杠者打出牌之后才翻开
    ev = _ev([(RC.EV_DAHAI, 1, 3), (RC.EV_DAIMINKAN, 0, 3), (RC.EV_TSUMO, 0, 7), (RC.EV_DAHAI, 0, 7)])
    n, first = R.kan_dora_revealed(ev, 0, len(ev), with_first=True)
    assert n == 1 and first == 3
    # 大明杠之后岭上开花（hora 之前没有打牌）：不翻
    ev = _ev([(RC.EV_DAHAI, 1, 3), (RC.EV_DAIMINKAN, 0, 3), (RC.EV_TSUMO, 0, 7)])
    assert R.kan_dora_revealed(ev, 0, len(ev)) == 0
    # 加杠被抢杠：不翻；别家打牌不触发
    ev = _ev([(RC.EV_TSUMO, 2, 9), (RC.EV_KAKAN, 2, 9), (RC.EV_DAHAI, 1, 4)])
    assert R.kan_dora_revealed(ev, 0, len(ev)) == 0


def test_ceil_and_score():
    assert [R.ceil_k(x) for x in (-1500, -1000, -100, 0, 100, 1000, 1100)] == [-1, -1, 0, 0, 1, 1, 2]
    y = R.score_y([40000, 30000, 20000, 10000], [1, 2, 3, 4], R.W_JADE)
    assert list(y) == [15 + 125, 5 + 60, -5 - 5, -15 - 195]


def test_kan_tilt_is_packaged_with_the_module():
    """默认读软件包里的参数文件（普通安装之后也在）；仓库里有 results/ms_final/kan_tilt.json 时，两份内容相同。"""
    here = Path(R.__file__).resolve().parent
    packaged = here / "kan_tilt.json"
    assert packaged.is_file()
    for room in ("throne", "jade"):
        th = R.load_kan_tilt(room)
        assert sorted(th) == [0, 1, 2] and all(math.isfinite(v) for v in th.values())
    in_results = here.parents[3] / "results" / "ms_final" / "kan_tilt.json"
    if in_results.is_file():
        assert json.loads(in_results.read_text(encoding="utf-8")) == json.loads(packaged.read_text(encoding="utf-8"))
        assert R.load_kan_tilt("jade", str(in_results)) == R.load_kan_tilt("jade")
