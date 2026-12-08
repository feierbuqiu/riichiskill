"""MS-5 的统计部件：槽编号、类合计、事先定的系数、拟合与方差比（合成数据上与直接计算逐位核对）、块刀切、零均值检验。不需要任何真实数据。"""
import numpy as np
import pytest

from riichiskill.ms.luck import b5analysis as AN
from riichiskill.ms.luck import b5common as C
from riichiskill.ms.luck import b5stats as S
from riichiskill.ms.luck import b5tests as T


def test_slot_ids_unique_and_in_range():
    seen = set()
    for cat in range(3):
        for grp in (0, 1):
            for after in (0, 1):
                for last in (0, 1):
                    s = int(C.slot_id(cat, grp, after, last))
                    assert 0 <= s < C.NSLOT
                    seen.add(s)
    assert len(seen) == C.NSLOT
    # 开杠之前的槽 = after 为 0；每个类在“最后小局”维度上有两个槽
    for ci in range(1, len(C.CLASSES)):
        sl = C.class_slots(ci)
        assert len(sl) == 2 and len(set(sl)) == 2
        for s in sl:
            assert (s // 2) % 2 == 0, "class_slots 里只许有开杠之前的槽"


def test_class_sums_only_counts_before_kan_and_ignores_last_flag():
    rng = np.random.default_rng(1)
    acc = rng.normal(size=(7, C.NSLOT, C.NVAL))
    cs = S.class_sums(acc)
    assert cs.shape == (7, 6, C.NVAL)
    for ci, name in enumerate(C.CLASSES[1:]):
        cat = {"deal": 0, "ind": 1, "draw": 2}[name[:-1]]
        g = int(name[-1])
        want = acc[:, C.slot_id(cat, g, 0, 0)] + acc[:, C.slot_id(cat, g, 0, 1)]
        assert np.allclose(cs[:, ci], want)
    # 开杠之后的槽改动不影响类合计；“最后小局”维度只是把两个槽相加
    acc2 = acc.copy()
    for cat in range(3):
        for g in (0, 1):
            acc2[:, C.slot_id(cat, g, 1, 0)] += 5.0
            acc2[:, C.slot_id(cat, g, 1, 1)] -= 3.0
    assert np.allclose(S.class_sums(acc2), cs)
    # B 通道布局 (ng,3,2,20) 与 A 通道布局给出同一个 (ng,6,20)
    b = np.zeros((7, 3, 2, C.NVAL))
    for cat in range(3):
        for g in (0, 1):
            b[:, cat, g] = acc[:, C.slot_id(cat, g, 0, 0)] + acc[:, C.slot_id(cat, g, 0, 1)]
    assert np.allclose(S.class_sums(b), cs)


def test_naive_coefficients_follow_the_preset_rule():
    for hp in (True, False):
        u = S.naive_coef(hp, False)
        for r, v in zip(S.REG, u):
            if r == "start":
                assert v == 1.0
            elif r.endswith("_P") and not hp:
                assert v == 0.0
            elif r.startswith(("deal1", "ind1", "draw1")):
                assert v == 0.0, "南四局及以后的一组事先定为 0"
            else:
                assert v == 1.0
        u1 = S.naive_coef(hp, True)
        assert all(v == 1.0 for r, v in zip(S.REG, u1) if not (r.endswith("_P") and not hp))


@pytest.mark.parametrize("variant,hp,k", [("C", True, 13), ("A", True, 7), ("B", True, 8), ("C", False, 7), ("A", False, 7)])
def test_tie_matrix_shapes(variant, hp, k):
    M, names = S.tie_matrix(variant, hp)
    assert M.shape == (len(S.REG), k) and len(names) == k
    assert set(np.unique(M)) <= {0.0, 1.0}
    if hp and variant == "A":
        # 每类名次与素点共用一个系数：每个修正项列恰好属于一个参数
        assert (M.sum(1) == 1).all()


def _synthetic(n=6000, seed=0, with_extra=True):
    rng = np.random.default_rng(seed)
    Z = np.zeros((n, 4, S.D))
    x = rng.normal(size=(n, 4, len(S.REG)))
    beta = np.linspace(0.4, 1.2, len(S.REG))
    Y = (x * beta).sum(-1) + rng.normal(size=(n, 4)) * 2.0
    for j, r in enumerate(S.REG):
        Z[..., S.CI[r]] = x[..., j]
    Z[..., S.CI["Y"]] = Y
    return Z, beta


def test_ratio_u_matches_direct_variance_ratio_and_fit_recovers_coefficients():
    Z, beta = _synthetic()
    mom = S.MomAcc()
    blk = S.block_ids(len(Z))
    mom.add(Z, blk)
    a = S.coef_dict(beta)
    r, se = S.ratio_u(mom, "Y", a)
    y = Z[..., S.CI["Y"]].reshape(-1)
    z = y - sum(a[c] * Z[..., S.CI[c]].reshape(-1) for c in a)
    assert r == pytest.approx(z.var() / y.var(), rel=1e-9)
    assert 0 < se < 0.05
    # 拟合：全自由的变体 C 回收系数
    M, names = S.tie_matrix("C", True)
    th, th_se = S.theta_jk(mom, "Y", M)
    assert np.allclose(th, beta, atol=0.06)
    assert (th_se > 0).all()
    # 拟合的方差比不高于任何固定系数（含系数 1 与 0）
    rf, _ = S.ratio_u(mom, "Y", S.coef_dict(M @ th))
    r1, _ = S.ratio_u(mom, "Y", S.coef_dict(np.ones(len(S.REG))))
    r0, _ = S.ratio_u(mom, "Y", {})
    assert rf <= r1 + 1e-12 and rf <= r0 + 1e-12 and r0 == pytest.approx(1.0)


def test_block_ids_cover_all_blocks_contiguously():
    b = S.block_ids(100000)
    assert b.min() == 0 and b.max() == S.NB - 1 and (np.diff(b) >= 0).all()
    # 分段累计（偏移）与一次累计的块号相同
    full = S.block_ids(1000, 0, 1000)
    parts = np.concatenate([S.block_ids(400, 0, 1000), S.block_ids(600, 400, 1000)])
    assert (full == parts).all()


def test_block_mean_jackknife_matches_direct_leave_one_block_out():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5000, 4)) + 0.02
    blk = S.block_ids(5000)
    bm = T.BlockMean()
    bm.add(x, blk)
    n, mean, se, z = bm.result()
    assert n == x.size and mean == pytest.approx(x.mean())
    loo = np.array([x[blk != b].mean() for b in range(S.NB)])
    se2 = np.sqrt((S.NB - 1) / S.NB * ((loo - loo.mean()) ** 2).sum())
    assert se == pytest.approx(se2, rel=1e-9) and z == pytest.approx(mean / se2, rel=1e-9)
    m2, se_b, z_b = S.jk_mean(x, blk)
    assert (m2, se_b, z_b) == pytest.approx((mean, se, z))


def test_zero_mean_flags_biased_terms_and_passes_unbiased():
    rng = np.random.default_rng(5)
    n = 40000
    Z = np.zeros((n, 4, S.D))
    for c in S.REG:
        Z[..., S.CI[c]] = rng.normal(size=(n, 4))
    Z[..., S.CI["draw0_R"]] += 0.05                                  # 植入的偏差
    zm = T.ZeroMean(seat_scopes=("s",), skip=(), stats=T.B_STATS)
    zm.add("jade", "actual", "s", Z, S.block_ids(n))
    rows = {(r[2], r[3]): r for r in zm.rows()}
    z_bad = rows[(T.STAT_ZH["draw0"], "起家座位 0")][8]
    z_ok = rows[(T.STAT_ZH["deal0"], "起家座位 0")][8]
    assert z_bad > 4 and abs(z_ok) < 4
    assert rows[(T.STAT_ZH["draw0"], "全部座位")][6] == pytest.approx(0.05, abs=0.01)


def test_start_part_uses_the_other_fold_constants():
    sc = dict(rank=np.stack([np.full((4, 4), 0.1), np.full((4, 4), 0.3)]), pts=np.stack([np.arange(4.0), 10 + np.arange(4.0)]))
    fold = np.array([0, 1, 0])
    w = np.array([1.0, 2.0, 3.0, 4.0])
    R, P = AN.start_part(fold, w, True, sc)
    assert np.allclose(R[0], 0.3 * w.sum()) and np.allclose(R[1], 0.1 * w.sum())      # 折 0 的对局用折 1 的常数
    assert np.allclose(P[0], 10 + np.arange(4)) and np.allclose(P[1], np.arange(4))
    R2, P2 = AN.start_part(fold, w, False, sc)
    assert np.allclose(P2, 0.0)


def test_trunc_score_definition():
    rank = np.array([[1, 2, 3, 4]])
    pts = np.array([[40000, 30000, 24000, 6000]])
    y = S.score_Y(rank, pts, C.SCORINGS["jade"], True)
    assert np.allclose(y[0], [125 + 15, 60 + 5, -5 - 1, -195 - 19])
    assert np.allclose(S.score_Y(rank, pts, C.SCORINGS["rank"], False)[0], [1, 2, 3, 4])
    # 向上取整：25001 点 → +1，25000 点 → 0
    y2 = S.score_Y(np.array([[1, 2, 3, 4]]), np.array([[25001, 25000, 24999, 25000]]), C.SCORINGS["throne"], True)
    assert np.allclose(y2[0], [135 + 1, 65 + 0, -5 + 0, -240 + 0])
