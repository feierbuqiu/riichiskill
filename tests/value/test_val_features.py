import numpy as np
import pytest

from riichiskill.value import features as F
from riichiskill.value import perms as P
from val_helpers import random_states


def test_spec_dims_add_up():
    spec = F.DEFAULT_SPEC
    assert spec.dim == sum(spec.dims().values())
    s = random_states(10)
    for groups in (F.FEATURE_GROUPS, ("round", "pts"), ("rank",), ("diff", "thr", "dealer", "remain")):
        sp = F.FeatureSpec(groups)
        assert F.build_features(s, sp).shape == (10, sp.dim)
    assert F.build_features(s, F.DEFAULT_SPEC).dtype == np.float32


def test_numpy_and_torch_features_are_identical():
    torch = pytest.importorskip("torch")
    s = random_states(3000, seed=3)
    for spec in (F.DEFAULT_SPEC, F.FeatureSpec(("round", "pts", "rank")), F.FeatureSpec(("diff", "thr", "dealer", "remain", "stick", "oya"))):
        a = F.build_features(s, spec)
        b = F.build_features(torch.from_numpy(s), spec).numpy()
        assert a.shape == b.shape
        assert np.abs(a - b).max() <= 1e-6


def test_rank_features_match_rank_rule():
    s = random_states(2000, seed=4)
    spec = F.FeatureSpec(("rank",))
    f = F.build_features(s, spec)
    oh = f[:, :16].reshape(-1, 4, 4)                      # [样本, 座位, 名次]
    assert (oh.sum(axis=2) == 1).all()
    got = oh.argmax(axis=2)
    assert (got == P.ranks_from_points(s[:, 4:8].astype(np.int64))).all()
    # 按名次排好的点数递减
    srt = f[:, 16:20]
    assert (np.diff(srt, axis=1) <= 0).all()


def test_opening_state_features():
    s = F.make_states([0], [1], [0], [0], [0], [[25000] * 4])
    assert s.shape == (1, 8) and s[0, 0] == 0
    spec = F.FeatureSpec(("round", "oya", "rank", "diff", "remain", "dealer"))
    f = F.build_features(s, spec)
    assert f.shape == (1, spec.dim)
    assert f[0, 0] == 1 and f[0, 1:12].sum() == 0           # 局序独热：东一
    # 全部同分：按座位号 0,1,2,3 排名（rank 组从第 16 列开始，前 16 维是每个座位的名次独热）
    oh = f[0, 16:32].reshape(4, 4)
    assert (oh == np.eye(4)).all()


def test_make_states_round_index():
    s = F.make_states([0, 0, 1, 1, 2, 2], [1, 4, 1, 4, 1, 4], [0] * 6, [0] * 6, [0, 3, 0, 3, 0, 3], np.zeros((6, 4)))
    assert s[:, 0].tolist() == [0, 3, 4, 7, 8, 11]


def test_round_clip_merges_north_into_west4():
    s = random_states(5)
    s[:, 0] = [11, 12, 13, 14, 15]
    f = F.build_features(s, F.FeatureSpec(("round",)))
    assert (f.argmax(axis=1) == 11).all() and f.shape[1] == 12


def test_as_state_array_checks_shape():
    with pytest.raises(ValueError):
        F.as_state_array(np.zeros((3, 7)))
    assert F.as_state_array(np.zeros(8)).shape == (1, 8)
