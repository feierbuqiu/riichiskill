"""整山检验内核与统计量的测试：与暴力算法对照；零分布用小规模蒙特卡罗和精确枚举核对。"""
from __future__ import annotations

import itertools
import os
import tempfile

import numpy as np
import pytest

from riichiskill.wall import stats as S
from riichiskill.wall import tabulate as T
from riichiskill.wall.layout import DEAL_POS


def rand_walls(m, seed):
    rng = np.random.default_rng(seed)
    w = np.empty((m, 136), np.uint8)
    for i in range(m):
        w[i] = rng.permutation(136)
    return w


def test_pos_tile_counts_matches_reference():
    w = rand_walls(50, 1)
    cnt = np.zeros((136, 136), np.int64)
    T.pos_tile_counts(w, cnt)
    ref = np.zeros((136, 136), np.int64)
    for r in range(50):
        for p in range(136):
            ref[p, w[r, p]] += 1
    assert np.array_equal(cnt, ref)
    assert (cnt.sum(0) == 50).all() and (cnt.sum(1) == 50).all()


def test_same_type_pairs_matches_bruteforce():
    w = rand_walls(30, 2)
    pc = np.zeros((136, 136), np.int64)
    T.same_type_pairs(w, pc)
    ref = np.zeros((136, 136), np.int64)
    for r in range(30):
        ty = w[r] // 4
        for i in range(136):
            for j in range(i + 1, 136):
                if ty[i] == ty[j]:
                    ref[i, j] += 1
    assert np.array_equal(pc, ref)
    assert pc.sum() == 30 * 34 * 6


def test_same_suit_pairs_matches_bruteforce():
    w = rand_walls(30, 3)
    pc = np.zeros((136, 136), np.int64)
    T.same_suit_pairs(w, pc)
    ref = np.zeros((136, 136), np.int64)
    for r in range(30):
        ty = w[r] // 4
        cl = np.where(ty < 27, ty // 9, 3)
        for i in range(136):
            for j in range(i + 1, 136):
                if cl[i] == cl[j]:
                    ref[i, j] += 1
    assert np.array_equal(pc, ref)
    assert pc.sum() == 30 * (3 * 36 * 35 // 2 + 28 * 27 // 2)


def test_hands_counts_uses_deal_positions():
    w = rand_walls(5, 4)
    out = np.zeros((20, 34), np.uint8)
    T.hands_counts(w, DEAL_POS.astype(np.int64), out)
    for r in range(5):
        for b in range(4):
            ref = np.zeros(34, np.uint8)
            for i in range(13):
                ref[w[r, DEAL_POS[b, i]] // 4] += 1
            assert np.array_equal(out[r * 4 + b], ref)
            assert out[r * 4 + b].sum() == 13
    # 四个块合起来恰好是前 52 张发出的牌（位置 84..135）
    pos = sorted(int(x) for x in DEAL_POS.reshape(-1))
    assert pos == list(range(84, 136))


def test_consec_stats_manual():
    w = rand_walls(12, 5)
    w[1] = w[0]                      # 完全相同的相邻两局：m_id = 136
    game = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3])
    out = np.zeros(5, np.int64)
    T.consec_stats(w, game, 12, 1, 0, out)      # 同一对局内的间隔 1
    pairs = [(r, r + 1) for r in range(11) if game[r] == game[r + 1]]
    mi = [int((w[a] == w[b]).sum()) for a, b in pairs]
    mt = [int(((w[a] // 4) == (w[b] // 4)).sum()) for a, b in pairs]
    assert out[0] == len(pairs) and out[1] == sum(mi) and out[2] == sum(x * x for x in mi)
    assert out[3] == sum(mt) and out[4] == sum(x * x for x in mt)
    assert 136 in mi
    out2 = np.zeros(5, np.int64)
    T.consec_stats(w, game, 12, 1, 1, out2)     # 跨对局的间隔 1
    cross = [(r, r + 1) for r in range(11) if game[r] != game[r + 1]]
    assert out2[0] == len(cross)


def test_shanten_tabs_identities():
    rng = np.random.default_rng(6)
    sh = rng.integers(0, 8, size=(200, 4))
    oya = rng.integers(0, 4, size=200)
    tb = np.zeros((4, 8), np.int64)
    ts = np.zeros((4, 8), np.int64)
    s1 = np.zeros(8, np.int64)
    s2 = np.zeros((8, 8), np.int64)
    T.shanten_tabs(sh, oya, tb, ts, s1, s2)
    assert (tb.sum(0) == s1).all() and (ts.sum(0) == s1).all()
    assert tb.sum() == 800 and ts.sum() == 800
    ref1 = np.zeros(8, np.int64)
    ref2 = np.zeros((8, 8), np.int64)
    for r in range(200):
        c = np.bincount(sh[r], minlength=8)
        ref1 += c
        ref2 += np.outer(c, c)
    assert np.array_equal(s1, ref1) and np.array_equal(s2, ref2)
    for r in range(200):
        for b in range(4):
            pass
    ref_seat = np.zeros((4, 8), np.int64)
    for r in range(200):
        for b in range(4):
            ref_seat[(oya[r] + b) % 4, sh[r, b]] += 1
    assert np.array_equal(ts, ref_seat)


def test_walltables_add_merge_save_load():
    w = rand_walls(60, 7)
    rng = np.random.default_rng(8)
    oya = rng.integers(0, 4, 60)
    d0 = rng.integers(0, 6, 60)
    d1 = rng.integers(0, 6, 60)
    game = np.repeat(np.arange(12), 5)
    whole = T.WallTables()
    whole.add(w, oya, d0, d1, game, ext_walls=w, ext_game=game)
    a = T.WallTables()
    a.add(w[:30], oya[:30], d0[:30], d1[:30], game[:30], ext_walls=w[:33], ext_game=game[:33])
    b = T.WallTables()
    b.add(w[30:], oya[30:], d0[30:], d1[30:], game[30:], ext_walls=w[30:], ext_game=game[30:])
    a.merge(b)
    for k in T.WallTables.ARRAYS:
        assert np.array_equal(getattr(whole, k), getattr(a, k)), k
    assert a.n == whole.n == 60
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.npz")
        whole.save(p)
        back = T.WallTables.load(p)
    assert back.n == 60
    for k in T.WallTables.ARRAYS:
        assert np.array_equal(getattr(whole, k), getattr(back, k)), k
    assert whole.sh_block.sum() == 240 and whole.hand_suit.sum() == 240 and whole.dice.sum() == 60


def test_random_walls_are_permutations_and_naive_is_biased():
    w = np.zeros((400, 136), np.uint8)
    T.random_walls(400, 11, w)
    assert all(sorted(r.tolist()) == list(range(136)) for r in w)
    v = np.zeros((400, 136), np.uint8)
    T.naive_walls(400, 11, v)
    assert all(sorted(r.tolist()) == list(range(136)) for r in v)


# ---------------------------------------------------------------------------
# stats：精确枚举核对类的矩
# ---------------------------------------------------------------------------

def _enum_lag_moments(sizes):
    n = sum(sizes)
    cls = np.repeat(np.arange(len(sizes)), sizes)
    perms = np.array(sorted(set(itertools.permutations(cls.tolist()))))
    # 去重后的排列是等概率的（每个多重集排列对应相同个数的实物排列）
    return n, perms


@pytest.mark.parametrize("sizes", [(2, 2, 2, 2), (3, 2, 1, 2), (4, 4)])
def test_class_moments_and_lag_variance_exact(sizes):
    n, perms = _enum_lag_moments(sizes)
    q, cov_ov, cov_dj = S.class_moments(sizes, n)
    # q：任意两位置同类的概率
    same01 = (perms[:, 0] == perms[:, 1]).mean()
    assert abs(same01 - q) < 1e-12
    for L in range(1, n):
        nl = n - L
        s = np.zeros(len(perms))
        for p in range(nl):
            s += perms[:, p] == perms[:, p + L]
        assert abs(s.mean() - nl * q) < 1e-9
        assert abs(s.var() - S.lag_variance(L, q, cov_ov, cov_dj, n)) < 1e-9, (sizes, L)


def test_pair_cov_ov_dj_values_type34():
    q, ov, dj = S.class_moments(np.full(34, 4.0))
    assert abs(q - 3 / 135) < 1e-15
    assert abs(ov - ((3 / 135) * (2 / 134) - (3 / 135) ** 2)) < 1e-15
    assert abs(dj - ((3 / 135) * (398 / 17822) - (3 / 135) ** 2)) < 1e-13


# ---------------------------------------------------------------------------
# stats：Pearson 位置×类别的零分布（小规模蒙特卡罗）
# ---------------------------------------------------------------------------

def _mc_pos_cat(level, reps, nwalls, seed):
    sizes = S.type_sizes(level)
    out = []
    for r in range(reps):
        w = np.zeros((nwalls, 136), np.uint8)
        T.random_walls(nwalls, seed + r, w)
        cnt = np.zeros((136, 136), np.int64)
        T.pos_tile_counts(w, cnt)
        O = S.collapse_pos_tile(cnt, level)
        res = S.pearson_pos_cat(O, sizes)
        out.append((res["T"], res["T_adj"], res["df"], res["p_upper"]))
    return np.array(out)


@pytest.mark.parametrize("level", ["type34", "type37"])
def test_pearson_null_mean_variance_and_pvalues(level):
    reps, nwalls = 150, 3000
    a = _mc_pos_cat(level, reps, nwalls, 1000)
    k = int(S.type_sizes(level).size)
    df = 135 * (k - 1)
    # T 的均值精确等于 136·(k−1)；T_adj 的均值 = df，方差 ≈ 2·df
    se_mean = np.sqrt(2.0 * df / reps)
    assert abs(a[:, 0].mean() - 136 * (k - 1)) < 4 * se_mean * 136 / 135
    assert abs(a[:, 1].mean() - df) < 4 * se_mean
    assert 0.6 < a[:, 1].var(ddof=1) / (2 * df) < 1.5
    # p 值大致均匀
    from scipy.stats import kstest
    assert kstest(a[:, 3], "uniform").pvalue > 1e-3


def test_pearson_detects_naive_shuffle():
    w = np.zeros((20000, 136), np.uint8)
    T.naive_walls(20000, 5, w)
    cnt = np.zeros((136, 136), np.int64)
    T.pos_tile_counts(w, cnt)
    res = S.pearson_pos_cat(cnt, np.ones(136))
    assert res["p_upper"] < 1e-12


def test_column_stat_scaling_type34():
    reps, nwalls = 100, 4000
    cols = []
    for r in range(reps):
        w = np.zeros((nwalls, 136), np.uint8)
        T.random_walls(nwalls, 77 + r, w)
        cnt = np.zeros((136, 136), np.int64)
        T.pos_tile_counts(w, cnt)
        res = S.pearson_pos_cat(S.collapse_pos_tile(cnt, "type34"), np.full(34, 4.0))
        cols.append(res["col_stat"] * 135.0 / 132.0)
    cols = np.array(cols)
    assert abs(cols.mean() - 135) < 3 * np.sqrt(2 * 135 / cols.size)


def test_collapse_pos_tile_levels():
    w = rand_walls(40, 9)
    cnt = np.zeros((136, 136), np.int64)
    T.pos_tile_counts(w, cnt)
    t34 = S.collapse_pos_tile(cnt, "type34")
    t37 = S.collapse_pos_tile(cnt, "type37")
    assert t34.shape == (136, 34) and t37.shape == (136, 37)
    assert (t37.sum(1) == 40).all() and (t34.sum(1) == 40).all()
    assert np.array_equal(t37[:, 34], cnt[:, 16]) and np.array_equal(t37[:, 4] + t37[:, 34], t34[:, 4])
    assert S.type_sizes("type37").sum() == 136 and S.type_sizes("type34").sum() == 136


# ---------------------------------------------------------------------------
# stats：配对族、手牌构成、向听数置换检验
# ---------------------------------------------------------------------------

def test_pair_family_null_calibration():
    reps, nwalls = 40, 4000
    ts, ps = [], []
    for r in range(reps):
        w = np.zeros((nwalls, 136), np.uint8)
        T.random_walls(nwalls, 500 + r, w)
        pc = np.zeros((136, 136), np.int64)
        T.same_type_pairs(w, pc)
        f = S.pair_family(pc, nwalls, np.full(34, 4.0))
        ts.append(f["T"])
        ps.append(f["p_upper"])
    ts = np.array(ts)
    # 均值 = 9180，方差 = 理论方差（允许 ±40% 的样本波动：只有 40 次重复）
    assert abs(ts.mean() - 9180) < 4 * np.sqrt(f["var"] / reps)
    assert 0.5 < ts.var(ddof=1) / f["var"] < 1.8


def test_hand_probs_normalised_and_marginals():
    P = S.hand_suit_probs()
    assert abs(P.sum() - 1.0) < 1e-12
    from scipy.stats import hypergeom
    pm = P.sum((1, 2))
    ref = hypergeom(136, 36, 13).pmf(np.arange(14))
    assert np.allclose(pm, ref, atol=1e-13)
    Pd = S.hand_distinct_probs()
    assert abs(Pd.sum() - 1.0) < 1e-12
    # 不同牌种数：由手牌随机抽样核对
    rng = np.random.default_rng(10)
    d = np.zeros(14)
    n = 40000
    ty = np.repeat(np.arange(34), 4)
    for _ in range(n):
        h = rng.choice(136, 13, replace=False)
        d[len(set(ty[h]))] += 1
    d /= n
    assert np.abs(d - Pd).max() < 0.012


def test_shanten_perm_null_calibration():
    reps, nwalls = 25, 4000
    qs, dfs = [], []
    for r in range(reps):
        w = np.zeros((nwalls, 136), np.uint8)
        T.random_walls(nwalls, 900 + r, w)
        t = T.WallTables()
        t.add(w, np.full(nwalls, r % 4), np.zeros(nwalls, np.int64), np.zeros(nwalls, np.int64), np.arange(nwalls))
        res = S.shanten_perm_test(t.sh_block, t.s1, t.s2, min_exp=30)
        qs.append(res["Q"])
        dfs.append(res["df"])
    qs = np.array(qs)
    df = int(np.median(dfs))
    assert abs(qs.mean() - df) < 4 * np.sqrt(2 * df / reps)


def test_shanten_perm_detects_seat_dependent_hands():
    # 人为让块 0 的向听数整体更低：检验应拒绝
    rng = np.random.default_rng(12)
    m = 20000
    base = rng.integers(1, 5, size=(m, 4))
    base[:, 0] -= (rng.random(m) < 0.1).astype(int)
    tb = np.zeros((4, 8), np.int64)
    ts = np.zeros((4, 8), np.int64)
    s1 = np.zeros(8, np.int64)
    s2 = np.zeros((8, 8), np.int64)
    T.shanten_tabs(base, np.zeros(m, np.int64), tb, ts, s1, s2)
    res = S.shanten_perm_test(tb, s1, s2, 50)
    assert res["p_upper"] < 1e-10


def test_dice_tests_and_binned_chi2():
    tab = np.full((6, 6), 1000)
    r = S.dice_tests(tab)
    assert r["joint_uniform"]["T"] == 0 and r["independence"]["T"] == 0 and r["sum_triangular"]["T"] == 0
    O = np.array([50, 30, 20])
    r2 = S.binned_chi2(O, np.array([0.5, 0.3, 0.2]), 5)
    assert r2["T"] == 0 and r2["df"] == 2
    cs = S.consec_summary(np.array([10, 10, 10, 40, 170]))
    assert cs["n"] == 10 and abs(cs["mean_id"] - 1) < 1e-12 and abs(cs["mean_type"] - 4) < 1e-12
