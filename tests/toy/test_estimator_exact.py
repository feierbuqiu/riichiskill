"""修正估计量的精确核对：(a) 期望不变 (b) 条件均值为零 (c) 节点间不相关 (d) 方差比 (e)(f) 方差恒等式。"""
import numpy as np
import pytest

from riichiskill.toy import estimator as ES
from riichiskill.toy.policies import Feat, leaf_weights, named_profiles, random_profile

TOL = 1e-12


def _profiles(n):
    return [random_profile(n, 11), random_profile(n, 12)] + named_profiles(n)[:3]


def test_unbiased_orthogonal_identities(en_all):
    en = en_all
    ns = ES.random_nodes(en)
    for pi, prof in enumerate(_profiles(en.n)):
        w = leaf_weights(en, prof)
        for seat in range(en.n):
            Ri = en.R[:, seat]
            Ts = ES.corrections(ns, ES.v_exact(ns, w, Ri))
            for fam in ES.V_FAMILIES:
                T = ES.corrections(ns, ES.v_family(fam, ns, w, Ri, seat, seed=3 + pi))
                r = ES.checks(en, ns, w, T, Ri, Ts)
                assert r["a_bias"] <= TOL, (fam, r["a_bias"])
                assert r["b_max"] <= TOL, (fam, r["b_max"], r["b_where"])
                assert r["c_max"] <= TOL, (fam, r["c_max"])
                assert r["e_diff"] <= TOL, (fam, r["e_diff"])
                assert r["f_diff"] <= TOL, (fam, r["f_diff"])


def test_variance_ratios_order(en_all):
    en = en_all
    ns = ES.random_nodes(en)
    for pi, prof in enumerate(_profiles(en.n)[:3]):
        w = leaf_weights(en, prof)
        for seat in range(en.n):
            Ri = en.R[:, seat]
            ratio = {}
            for fam in ES.V_FAMILIES:
                T = ES.corrections(ns, ES.v_family(fam, ns, w, Ri, seat, seed=9 + pi))
                ratio[fam] = ES.wvar(w, Ri - T.sum(1)) / ES.wvar(w, Ri)
            assert abs(ratio["zero"] - 1.0) < 1e-12
            assert ratio["exact"] < 1.0
            assert ratio["exact"] <= min(ratio.values()) + 1e-12
            assert ratio["random"] > 1.0


def test_lemma1_lemma2_conditional_distribution(en_all):
    """给定随机节点的前状态，结果的条件分布（穷举得到）= 未见枚数之比 / 配牌各分法等概率。"""
    en = en_all
    ns = ES.random_nodes(en)
    w = leaf_weights(en, random_profile(en.n, 21))
    worst = 0.0
    for j in range(ns.pre.shape[1]):
        m = ns.pre[:, j] >= 0
        e = ns.edge[m, j]
        mass = np.bincount(e, weights=w[m], minlength=ns.ne).reshape(ns.npre, ES.E_PER)
        tot = mass.sum(1)
        ok = tot > 0
        cond = mass[ok] / tot[ok, None]
        worst = max(worst, float(np.abs(cond - ns.edge_p.reshape(ns.npre, ES.E_PER)[ok]).max()))
    assert worst < TOL


def test_unseen_counts_equal_unrevealed_wall(en_all):
    """由状态键算出的未见枚数 = 洗牌序列里还没翻开（没发出）的那部分牌的牌种计数。"""
    en = en_all
    rng = np.random.default_rng(3)
    sel = rng.integers(0, en.L, 400)
    j0 = 1 + int(en.dora)
    for li in sel:
        tiles = en.shuffles[en.leaf_shuffle[li]]
        for j in range(1, en.NR):
            pid = en.r_pre[li, j]
            if pid < 0:
                continue
            if en.dora and j == 1:
                start = 2 * en.n
            else:
                start = 2 * en.n + int(en.dora) + (j - j0)
            true_u = np.bincount(tiles[start:], minlength=3)
            assert np.array_equal(ES.unseen_counts(en.pre_keys[[pid]])[0], true_u)


def test_tower_property_exact_value(en_all):
    """Σ_c p(c)·V*(前状态, c) = E[得分 | 前状态]（直接按前状态求条件均值）。"""
    en = en_all
    ns = ES.random_nodes(en)
    w = leaf_weights(en, random_profile(en.n, 31))
    Ri = en.R[:, 0]
    V = ES.v_exact(ns, w, Ri)
    m = (ns.edge_p * V).reshape(ns.npre, ES.E_PER).sum(1)
    worst = 0.0
    for j in range(ns.pre.shape[1]):
        mk = ns.pre[:, j] >= 0
        num = np.bincount(ns.pre[mk, j], weights=(w * Ri)[mk], minlength=ns.npre)
        den = np.bincount(ns.pre[mk, j], weights=w[mk], minlength=ns.npre)
        ok = den > 0
        worst = max(worst, float(np.abs(num[ok] / den[ok] - m[ok]).max()))
    assert worst < TOL


def test_policies_depend_only_on_infoset(en_all):
    """同一信息集（自己的手牌 + 牌河 + 指示牌 + 座位）下，所有策略的动作概率相同；且确有「别人手牌不同、信息集相同」的状态。"""
    en = en_all
    F = Feat(en.dstate_keys)
    order = np.argsort(F.info, kind="stable")
    info_sorted = F.info[order]
    grp = np.concatenate([[0], np.nonzero(np.diff(info_sorted))[0] + 1, [len(info_sorted)]])
    sizes = np.diff(grp)
    assert sizes.max() >= 2          # 有多个状态共用一个信息集（别人的手牌不同）
    for prof in _profiles(en.n):
        p1 = prof.p1_states(en)[:en.NS][order]
        for a, b in zip(grp[:-1], grp[1:]):
            assert p1[a:b].max() - p1[a:b].min() == 0.0


def test_zero_sum_and_score_conservation(en_all):
    assert np.abs(en_all.R.sum(axis=1)).max() < 1e-12


def test_corrections_match_direct_python(en_all):
    """向量化的修正项 = 对参照实现的叶子逐节点直接按定义算出的修正项（价值函数用伪随机的 random 族）。"""
    import math

    from riichiskill.toy import rules as RU
    from riichiskill.toy.policies import hash_uniform
    from riichiskill.toy.reference import leaves_of_shuffle

    en = en_all
    ns = ES.random_nodes(en)
    T = ES.corrections(ns, ES.v_hash(ns, 5, 0))
    rng = np.random.default_rng(1)
    for s in rng.integers(0, 34650, 25):
        a, b = np.searchsorted(en.leaf_shuffle, [s, s + 1])
        ref = leaves_of_shuffle(en.shuffles[s], en.n, en.K, en.dora)
        assert b - a == len(ref)
        for li, (R, rpath, dpath) in zip(range(a, b), ref):
            for j, (key, outc) in enumerate(rpath):
                d = RU.decode_state(key)
                if d["tag"] == RU.TAG_DEAL:
                    fs = [(key >> (6 * q)) & 63 for q in range(en.n)]
                    cnt = ES._deal_arrangements(en.n, fs)
                    cands = [(arr, m / math.factorial(en.n)) for arr, m in sorted(cnt.items())]
                else:
                    u = [4 - sum(d["hands"][q][c] for q in range(en.n)) - d["disc"].count(c) - (d["ind"] == c)
                         for c in range(3)]
                    cands = [(c, u[c] / sum(u)) for c in range(3) if u[c] > 0]

                def v(c, key=key):
                    return 8.0 * (hash_uniform(np.array([key * 7919 + c]), 5, 1)[0] - 0.5)

                direct = v(outc) - sum(p * v(c) for c, p in cands)
                assert abs(direct - T[li, j]) < 1e-12
