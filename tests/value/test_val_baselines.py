import numpy as np

from riichiskill.value import baselines as B
from riichiskill.value import perms as P
from val_helpers import random_states


def _current_perm(X):
    return P.perm_index(P.ranks_from_points(X[:, 4:8].astype(np.int64)))


def test_uniform_baseline():
    X = random_states(50)
    p = B.UniformBaseline().predict(X)
    assert p.shape == (50, 24) and np.abs(p - 1 / 24).max() < 1e-15


def test_current_rank_baseline_formula():
    X = random_states(6000, seed=3)
    y = _current_perm(X)                                        # 终局排列恒等于当前排列
    m = B.CurrentRankBaseline(alpha=1.0).fit(X, y)
    r = np.minimum(X[:, 0].astype(int), 11)
    n = np.bincount(r, minlength=12).astype(float)
    p = m.predict(X)
    assert np.abs(p.sum(axis=1) - 1).max() < 1e-12
    cur = _current_perm(X)
    assert np.abs(p[np.arange(len(X)), cur] - (n[r] + 1) / (n[r] + 24)).max() < 1e-12       # (m+1)/(n+24)，这里 m = n
    other = np.ones_like(p, dtype=bool)
    other[np.arange(len(X)), cur] = False
    assert np.abs(p[other].reshape(len(X), 23) - (1 / (n[r] + 24))[:, None]).max() < 1e-12   # 其余 23 种平分


def test_table_baseline_maps_relative_outcomes_back_to_absolute_permutations():
    X = random_states(40000, seed=4)
    ranks_now = P.ranks_from_points(X[:, 4:8].astype(np.int64))
    # 终局名次 = 当前名次反过来（当前一位得四位，当前二位得三位 …）：不是恒等，能检验“相对结果 → 绝对排列”的换算
    y = P.perm_index(3 - ranks_now)
    m = B.TableBaseline().fit(X, y)
    p = m.predict(X[:5000])
    assert np.abs(p.sum(axis=1) - 1).max() < 1e-12 and (p > 0).all()
    assert (p.argmax(axis=1) == y[:5000]).all()
    assert p[np.arange(5000), y[:5000]].min() > 0.9


def test_fit_does_not_depend_on_chunk_size():
    X = random_states(7000, seed=5)
    rng = np.random.default_rng(6)
    y = rng.integers(0, 24, size=len(X)).astype(np.int8)
    a = B.TableBaseline().fit(X, y, chunk=1 << 21)
    b = B.TableBaseline().fit(X, y, chunk=999)
    assert np.array_equal(a.counts, b.counts) and np.array_equal(a.parent, b.parent)
    assert a.counts.sum() == len(X)
    c = B.CurrentRankBaseline().fit(X, y, chunk=1 << 21)
    d = B.CurrentRankBaseline().fit(X, y, chunk=999)
    assert np.array_equal(c.p_match, d.p_match) and np.array_equal(c.p_other, d.p_other)
