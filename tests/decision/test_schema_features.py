"""列定义（schema）与比率特征（features）的一致性。"""
from __future__ import annotations

import numpy as np

from riichiskill.decision import features as FT
from riichiskill.decision import schema as S


def test_schema_registry_consistent():
    assert len(set(S.NAMES)) == S.NCOL == len(S.DESC) == len(S.DTYPE) == len(S.GROUP)
    assert set(S.GROUP.tolist()) <= {1, 2, 3, 4, 5, 6}
    for i, n in enumerate(S.NAMES):
        assert S.INDEX[n] == i
        assert getattr(S, "X_" + n.upper()) == i
    assert all(len(d) > 3 for d in S.DESC)
    # 决策格的 7 列连续
    assert S.NAMES[S.X_DG0] == "dg_c0_m_s0_n" and S.NAMES[S.X_DG0 + 6] == "dg_c0_m_s0_dealin"
    # 局况拆分：总数 = 亲家 + 子家，只验证列存在且名次四列连续
    for j in range(len(S.ITEMS)):
        for r in range(4):
            assert S.NAMES[S.ITEM_R1[j] + r].endswith(f"_r{r + 1}")


def test_features_reference_existing_columns_and_groups():
    assert FT.NF == len(set(FT.NAMES)) > 100
    for f in FT.FEATS:
        assert 1 <= f.group <= 6
        for _, ci in f.num + f.den:
            assert 0 <= ci < S.NCOL
    # 第 7 组（名次、段位、R）不是计数列，也不会出现在特征里
    assert not any(n in ("rank", "dan", "rate", "final_pts") for f in FT.FEATS for n in (f.num_expr + f.den_expr).split("+"))


def test_feature_formulas_on_synthetic_sums():
    sums = np.zeros(S.NCOL)
    sums[S.INDEX["n_kyoku"]] = 1000
    sums[S.INDEX["agari"]] = 210
    sums[S.INDEX["agari_val_sum"]] = 210 * 6000
    sums[S.INDEX["agari_tsumo"]] = 84
    sums[S.INDEX["t2_sum"]] = 5000
    sums[S.INDEX["t3_sumnx"]] = 2000
    sums[S.INDEX["t2_n"]] = 500
    sums[S.INDEX["n_kyoku_oya"]] = 250
    sums[S.INDEX["agari_oya"]] = 80
    v = FT.compute(sums)
    g = lambda n: v[FT.INDEX[n]]  # noqa: E731
    assert abs(g("agari_rate") - 0.21) < 1e-12
    assert abs(g("agari_val") - 6000) < 1e-9
    assert abs(g("tsumo_share") - 0.4) < 1e-12
    assert abs(g("dur_3to2") - (5000 - 2000) / 500) < 1e-12          # (t2_sum − t3_sumnx) / t2_n
    assert abs(g("agari_oya") - 80 / 250) < 1e-12
    assert abs(g("agari_ko") - (210 - 80) / (1000 - 250)) < 1e-12     # 子家：总数减亲家
    assert np.isnan(g("riichi_success"))                              # 分母 riichi_decl = 0 < 下限
    # 批量形状
    many = FT.compute(np.stack([sums, sums * 2]))
    assert many.shape == (2, FT.NF)
    assert abs(many[1, FT.INDEX["agari_rate"]] - 0.21) < 1e-12
