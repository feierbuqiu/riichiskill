"""MS-3：目标量（riichiskill.ms.decision.targets）按 docs/定义与被估量规格_v1.md 第四节的规则算出。

逐个手算的例子：向上取整、四个名次的段位分与马点、魂天规则、只含名次的版本、pre_rank 版本、玉之间的雀豪二。
"""
from __future__ import annotations

import numpy as np

import riichiskill.ms.decision  # noqa: F401
from riichiskill.ms.decision import targets as TG


def test_seisan_rounds_up():
    # (终局点数 − 25000) ÷ 1000 + 马点，向上取整
    assert TG.seisan([45200], [1])[0] == 36          # 20.2 + 15 = 35.2 → 36
    assert TG.seisan([31300], [2])[0] == 12          # 6.3 + 5 = 11.3 → 12
    assert TG.seisan([18700], [3])[0] == -11         # -6.3 - 5 = -11.3 → -11
    assert TG.seisan([5000], [4])[0] == -35          # -20 - 15 = -35（整数，不进位）
    assert TG.seisan([25000], [1])[0] == 15
    assert TG.seisan([24900], [3])[0] == -5          # -0.1 - 5 = -5.1 → -5


def test_full_targets_by_hand():
    f = TG.full_targets([1, 2, 3, 4], [45200, 31300, 18700, 5000])
    assert f.shape == (4, 4)
    np.testing.assert_allclose(f[:, 0], [36 + 120, 12 + 60, -11 + 0, -35 - 225])          # T1
    np.testing.assert_allclose(f[:, 1], [0.5, 0.2, -0.2, -0.5])                           # T2 魂天规则
    np.testing.assert_allclose(f[:, 2], [1, 2, 3, 4])                                     # T3 名次
    np.testing.assert_allclose(f[:, 3], [35.2, 11.3, -11.3, -35.0])                       # T4 素点 + 马点（不取整）


def test_rank_only_targets():
    t = TG.rank_only_targets([1, 2, 3, 4])
    np.testing.assert_allclose(t[:, 0], [120, 60, 0, -225])
    np.testing.assert_allclose(t[:, 1], [0.5, 0.2, -0.2, -0.5])
    np.testing.assert_allclose(t[:, 2], [1, 2, 3, 4])
    np.testing.assert_allclose(t[:, 3], [15, 5, -5, -15])
    j = TG.rank_only_targets([1, 2, 3, 4], jade=True)
    np.testing.assert_allclose(j[:, 0], [110, 55, 0, -180])                               # 雀豪二，没有素点部分
    np.testing.assert_allclose(j[:, 1:], t[:, 1:])


def test_throne_matrix_columns():
    assert TG.THRONE_CH == ["T1", "T2", "T3", "T4", "T1r", "T4r", "T1p", "T2p", "T3p", "T4p"]
    m = TG.throne_matrix([2], [30000], [1])
    assert m.shape == (1, 10)
    f = TG.full_targets([2], [30000])
    np.testing.assert_allclose(m[0, :4], f[0])
    assert m[0, 4] == 60 and m[0, 5] == 5                      # T1r、T4r：终局名次 2 的段位分与马点
    np.testing.assert_allclose(m[0, 6:], [120, 0.5, 1, 15])    # T1p、T2p、T3p、T4p：pre_rank = 1


def test_jade_matrix_columns():
    assert TG.JADE_CH == ["T1J", "T2J", "T3J", "T4J"]
    m = TG.jade_matrix([1, 2, 3, 4])
    np.testing.assert_allclose(m[:, 0], [110, 55, 0, -180])
    np.testing.assert_allclose(m[:, 1], [0.5, 0.2, -0.2, -0.5])
    np.testing.assert_allclose(m[:, 2], [1, 2, 3, 4])
    np.testing.assert_allclose(m[:, 3], [15, 5, -5, -15])


def test_rank_point_totals_are_zero_sum_where_expected():
    # 马点、魂天规则四个名次之和为 0；段位分之和：雀圣二 −45，雀豪二 −15（规则本身的性质）
    assert abs(TG.UMA.sum()) < 1e-12 and abs(TG.KONTEN.sum()) < 1e-12
    assert TG.THRONE_RANK_PTS.sum() == -45
    assert TG.JADE_RANK_PTS.sum() == -15
