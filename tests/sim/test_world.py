import dataclasses

import numpy as np
import pytest

from riichiskill.sim import calibrate as C
from riichiskill.sim import generate_balanced, generate_world, rules
from riichiskill.sim.world import WorldParams, make_luck_variant

SMALL = WorldParams(n_accounts=800, n_steps=3000, rank_sd=0.04, seed=11)


@pytest.fixture(scope="module")
def world():
    return generate_world(SMALL)


def test_reproducible(world):
    w2 = generate_world(SMALL)
    assert np.array_equal(w2.acc, world.acc) and np.array_equal(w2.rank, world.rank)
    assert np.array_equal(w2.d, world.d)
    w3 = generate_world(dataclasses.replace(SMALL, seed=12))
    assert not np.array_equal(w3.rank[:100], world.rank[:100])


def test_table_structure(world):
    # 每桌四个不同账号，名次是 1..4 的排列，修正项逐桌之和为零，期望名次之和为 10
    acc = world.acc
    assert all(len(set(r)) == 4 for r in acc[:5000])
    assert np.all(np.sort(world.rank, axis=1) == np.arange(1, 5))
    assert np.allclose(world.d.sum(axis=2), 0.0, atol=1e-5)
    assert np.allclose(world.e.sum(axis=1), 10.0, atol=1e-4)
    assert np.all(np.abs(world.d) <= 1.5 * 4.0 + 1e-6)   # |ℓ|≤clip，d = ℓ - 均值
    assert np.all(np.diff(world.step) >= 0)


def test_records_layout(world):
    rec = world.records()
    A = SMALL.n_accounts
    assert rec.offsets[-1] == world.acc.size
    assert np.array_equal(rec.n_games, world.n_games)
    flat = world.acc.reshape(-1)
    for i in (0, 5, 17):
        rows = rec.row[rec.offsets[i]:rec.offsets[i + 1]]
        assert np.all(flat[rows] == i)
        assert np.all(np.diff(rec.step[rec.offsets[i]:rec.offsets[i + 1]]) >= 0)   # 账号内按时间排好
    assert rec.y.dtype == np.int8 and rec.d.shape[0] == 3


def test_dan_rules_replay(world):
    """逐账号重放：下一局的 (段位, 点数) 必须等于由上一局结算推出的状态（或回到七段起始点）。"""
    start, promote, pt4 = rules.dan_arrays()
    rec = world.records()
    flat_dan = world.dan.reshape(-1)
    flat_pts = world.pts.reshape(-1)
    checked = 0
    for i in range(SMALL.n_accounts):
        a, b = rec.offsets[i], rec.offsets[i + 1]
        for j in range(a, b - 1):
            dn, pts, rk = int(rec.dan[j]), float(flat_pts[rec.row[j]]), int(rec.y[j])
            nd, npts = int(rec.dan[j + 1]), float(flat_pts[rec.row[j + 1]])
            if dn == rules.TENHOU_DAN:
                assert nd == dn
                continue
            pt = [rules.PT_FIRST, rules.PT_SECOND, rules.PT_THIRD, pt4[dn]][rk - 1]
            p = pts + pt
            if p < 0:
                if dn - 1 < rules.LOWEST_DAN:
                    assert (nd, npts) == (7, start[7])        # 出局后回来：七段起始
                else:
                    assert (nd, npts) == (dn - 1, start[dn - 1])
            elif p >= promote[dn]:
                assert nd == dn + 1 and npts == (start[dn + 1] if dn + 1 < rules.TENHOU_DAN else 0)
            else:
                assert (nd, npts) == (dn, p)
            checked += 1
    assert checked > 10_000
    assert set(np.unique(world.dan)) <= {7, 8, 9, 10, 11}
    first = rec.offsets[:-1][world.n_games > 0]
    assert np.all(rec.dan[first] == 7) and np.all(flat_pts[rec.row[first]] == start[7])


def test_outcomes_partition(world):
    oc, fo = world.outcome(), world.first_outcome()
    played = world.n_games > 0
    assert np.all((oc >= 0) == played) and np.all((fo >= 0) == played)
    assert np.all(world.n_first[played] >= 1) and np.all(world.n_first <= world.n_games)
    # 第一段没有结束的账号：n_first == n_games
    assert np.all(world.n_first[world.first_reason == 0] == world.n_games[world.first_reason == 0])
    # 自愿停手的永久出局：期末状态为 3 的账号，第一段结局要么是自愿要么先掉过段
    assert np.all(world.status[oc == 2] == 3)
    assert (oc == 0).sum() > 0 and (oc == 1).sum() > 0 and (oc == 2).sum() > 0


def test_no_game_after_exit(world):
    """永久停手/永不回来的账号，最后一局之后不再有对局：用 n_games 与记录长度一致即可；这里核对 target 规则。"""
    tgt = world.target_dan
    rec = world.records()
    for i in np.where((tgt > 0) & (world.status == 3) & (world.reason == 2))[0][:50]:
        last = rec.offsets[i + 1] - 1
        # 最后一局之后账号段位 >= 目标段位：用赛前段位与点数再结算一次
        start, promote, pt4 = rules.dan_arrays()
        dn, pts, rk = int(rec.dan[last]), float(world.pts.reshape(-1)[rec.row[last]]), int(rec.y[last])
        pt = [rules.PT_FIRST, rules.PT_SECOND, rules.PT_THIRD, pt4[dn]][rk - 1]
        assert pts + pt >= promote[dn] and dn + 1 >= tgt[i]


def test_level_not_predicted_by_luck(world):
    """牌运与水平独立：每个账号的 Σd 与真实水平无关，且 E[ŷ - e]=0（含停手：整体层面）。"""
    rec = world.records()
    for k in range(3):
        yhat = rec.corrected(k)
        resid = yhat - rec.e.astype(np.float64)
        # 全体按局合并：鞅差之和的期望为 0（停手下仍成立）
        z = resid.mean() / (resid.std() / np.sqrt(len(resid)))
        assert abs(z) < 4.0
    # 逐账号 mean(d) 与 θ 的相关
    from riichiskill.account.basic import segment_moments
    n, m, _ = segment_moments(rec.d[1].astype(np.float64), rec.offsets)
    ok = n >= 100
    r = np.corrcoef(m[ok], world.theta0[ok])[0, 1]
    assert abs(r) < 4 / np.sqrt(ok.sum())


def test_pooled_games_conserve_rank(world):
    assert world.rank.astype(np.int64).sum() == 10 * world.n_tables


def test_drift_option():
    p0 = dataclasses.replace(SMALL, n_accounts=400, n_steps=2000)
    w0 = generate_world(p0)
    assert np.allclose(w0.theta_end, w0.theta0)
    w1 = generate_world(dataclasses.replace(p0, drift_sd=0.01))
    moved = w1.theta_end - w1.theta0
    assert moved[w1.n_games > 50].std() > 0.02
    # 事前期望名次与漂移后的水平一致：对每桌，e 之和仍为 10
    assert np.allclose(w1.e.sum(axis=1), 10.0, atol=1e-4)


def test_make_luck_variant_matches_construction(world):
    d = make_luck_variant(world.u, 0.7675, 4.0, 5)
    assert d.shape == world.u.shape and np.allclose(d.sum(axis=1), 0, atol=1e-5)
    # ℓ|u 的回归斜率约为 ρ：用 d 与 u 的协方差 Cov(d_j,u_j) = ρ·(3/4)
    cov = np.mean(d * world.u)
    assert cov == pytest.approx(0.7675 * 0.75, abs=0.01)


def test_balanced_world_unbiased_corrections():
    bw = generate_balanced(400, 400, 0.04, seed=3)
    rec = bw.records()
    assert np.all(rec.n_games == 400)
    for k in range(3):
        y = rec.corrected(k).reshape(400, 400)
        e = bw.e.astype(np.float64)
        diff = (y - e).mean(axis=1)                 # 每个账号：修正后均值 - 真值（事前期望的均值）
        se = np.sqrt(((y - e).var(axis=1)).mean() / 400)
        assert abs(diff.mean()) < 4 * se / np.sqrt(400)       # 逐账号无偏：全体平均的偏差为零
        assert abs(np.corrcoef(diff, bw.theta)[0, 1]) < 4 / np.sqrt(400)   # 误差与水平无关
    # 方差降幅：按账号去均值后比较
    y0 = bw.y.astype(np.float64)
    for k, target in enumerate(C.REDUCTION_LEVELS):
        yc = rec.corrected(k).reshape(400, 400)
        red = 1 - (yc - yc.mean(axis=1, keepdims=True)).var() / (y0 - y0.mean(axis=1, keepdims=True)).var()
        assert red == pytest.approx(target, abs=0.015)
