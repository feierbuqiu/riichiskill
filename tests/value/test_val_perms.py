import itertools

import numpy as np
import pytest

from riichiskill.value import perms as P


def test_perms_are_the_fixed_lexicographic_list():
    assert P.PERMS.shape == (24, 4)
    assert [tuple(r) for r in P.PERMS] == list(itertools.permutations(range(4)))
    assert tuple(P.PERMS[0]) == (0, 1, 2, 3)
    assert tuple(P.PERMS[1]) == (0, 1, 3, 2)
    assert tuple(P.PERMS[23]) == (3, 2, 1, 0)


def test_perm_index_roundtrip():
    idx = P.perm_index(P.PERMS)
    assert (idx == np.arange(24)).all()
    assert (P.ranks_of_perm(idx) == P.PERMS).all()


def test_perm_index_rejects_non_permutations():
    with pytest.raises(ValueError):
        P.perm_index(np.array([[0, 0, 1, 2]]))
    with pytest.raises(ValueError):
        P.perm_index(np.array([[1, 2, 3, 4]]))


def test_seat_rank_marginals_sum_to_one_both_ways():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(24), size=500)
    m = P.seat_rank_probs(probs)
    assert m.shape == (500, 4, 4)
    assert np.abs(m.sum(axis=2) - 1).max() < 1e-12       # 每个座位的四个名次之和为 1
    assert np.abs(m.sum(axis=1) - 1).max() < 1e-12       # 每个名次的四个座位之和为 1


def test_seat_rank_of_point_mass_is_the_permutation():
    for p in range(24):
        one = np.zeros((1, 24))
        one[0, p] = 1
        m = P.seat_rank_probs(one)[0]
        for s in range(4):
            assert m[s, P.PERMS[p, s]] == 1.0 and m[s].sum() == 1.0


def test_seat_rank_meaning_is_rank_of_each_seat():
    # 排列 (3, 0, 1, 2)：0 号座位四位、1 号一位、2 号二位、3 号三位
    p = P.perm_index(np.array([[3, 0, 1, 2]]))
    one = np.zeros((1, 24))
    one[0, p[0]] = 1
    m = P.seat_rank_probs(one)[0]
    assert m[0, 3] == 1 and m[1, 0] == 1 and m[2, 1] == 1 and m[3, 2] == 1


def test_terminal_probs_is_one_hot():
    r = np.array([[2, 0, 3, 1], [0, 1, 2, 3]])
    t = P.terminal_probs(r)
    assert t.shape == (2, 24) and (t.sum(axis=1) == 1).all()
    assert (P.PERMS[t.argmax(axis=1)] == r).all()


def test_expected_rank_sums_to_ten():
    rng = np.random.default_rng(1)
    m = P.seat_rank_probs(rng.dirichlet(np.ones(24), size=100))
    e = P.expected_rank(m)
    assert e.shape == (100, 4)
    assert np.abs(e.sum(axis=1) - 10).max() < 1e-12
    one = P.seat_rank_probs(P.terminal_probs(np.array([[0, 1, 2, 3]])))
    assert (P.expected_rank(one)[0] == [1, 2, 3, 4]).all()


def test_ranks_from_points_ties_go_to_the_smaller_seat():
    pts = np.array([[25000, 25000, 25000, 25000], [30000, 20000, 30000, 20000], [10000, 40000, 25000, 25000]])
    r = P.ranks_from_points(pts)
    assert (r[0] == [0, 1, 2, 3]).all()
    assert (r[1] == [0, 2, 1, 3]).all()
    assert (r[2] == [3, 0, 1, 2]).all()
    order = P.seat_at_rank(pts)
    assert (order[2] == [1, 2, 3, 0]).all()
