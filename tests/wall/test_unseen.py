"""里宝「未见位置」内核（riichiskill.wall.unseen）与一个独立的纯 Python 实现逐项对照。"""
from __future__ import annotations

import numpy as np

from riichiskill.wall.layout import DEAL_POS, LAY_DORA, LAY_RIN, LAY_URA
from riichiskill.wall import scan as SC
from riichiskill.wall.unseen import N_SLOT, UnseenAcc, expand_positions


def cat37_py(t):
    return {16: 34, 52: 35, 88: 36}.get(int(t), int(t) // 4)


def make_fixture(n, seed):
    rng = np.random.default_rng(seed)
    walls = np.zeros((n, 136), np.uint8)
    fmt = rng.integers(0, 2, n)
    kinfo = np.zeros((n, SC.NKI), np.int32)
    hand = np.zeros((n, 4, 13), np.int16)
    dr = []
    for r in range(n):
        walls[r] = rng.permutation(136)
        w = walls[r]
        f = int(fmt[r])
        oya = int(rng.integers(0, 4))
        kinfo[r, SC.KI_OYA] = oya
        grp = int(rng.integers(0, 3))
        ndraw = int(rng.integers(5, 70))
        nrin = int(rng.integers(0, 3))
        ndtag = int(rng.integers(0, 3))
        kinfo[r, SC.KI_NDRAW] = ndraw
        kinfo[r, SC.KI_NRIN] = nrin
        kinfo[r, SC.KI_NDTAG] = ndtag
        m_rev = 1 + ndtag
        for s in range(4):
            b = (s - oya) % 4
            for i in range(13):
                hand[r, s, i] = w[DEAL_POS[b, i]]
        d0 = len(dr)
        for j in range(ndraw):
            dr.append((int(rng.integers(0, 4)), int(w[83 - j]), 0))
        for j in range(nrin):
            dr.append((int(rng.integers(0, 4)), int(w[LAY_RIN[f, j]]), 1))
        kinfo[r, SC.KI_DR_LO] = d0
        kinfo[r, SC.KI_DR_HI] = len(dr)
        if grp >= 1:
            who = int(rng.integers(0, 4))
            frm = who if rng.random() < 0.4 else (who + 1) % 4
            kinfo[r, SC.KI_NAGARI] = 1
            base = SC.KI_AG
            kinfo[r, base + SC.AG_WHO] = who
            kinfo[r, base + SC.AG_FROM] = frm
            kinfo[r, base + SC.AG_NDORA] = m_rev
            kinfo[r, base + SC.AG_NURA] = m_rev if grp == 2 else 0
    return walls, fmt, kinfo, hand, np.array(dr, np.int16)


def reference(walls, fmt, kinfo, hand, dr):
    pos_cnt = np.zeros((3, 2, N_SLOT, 38), np.int64)
    pos_p = np.zeros((3, 2, N_SLOT, 37))
    pos_v = np.zeros((3, 2, N_SLOT, 37))
    pos_v34 = np.zeros((3, 2, N_SLOT, 34))
    eng_cnt = np.zeros((2, 5, 37), np.int64)
    eng_e = np.zeros((2, 5, 37))
    eng_v34 = np.zeros((2, 5, 34))
    bin_cnt = np.zeros((3, 8, 37), np.int64)
    wpos = np.zeros((2, 3, 84, 37), np.int64)
    npos = np.zeros((2, 3, 84))
    epos = np.zeros((2, 3, 84, 37))
    vpos = np.zeros((2, 3, 84, 37))
    vpos34 = np.zeros((2, 3, 84, 34))
    st = {}
    for r in range(walls.shape[0]):
        w = walls[r]
        f = int(fmt[r])
        nag = int(kinfo[r, SC.KI_NAGARI])
        g = 0
        ra = 0
        if nag:
            g = 1
            if kinfo[r, SC.KI_AG + SC.AG_NURA] > 0:
                g = 2
        m_rev = 1 + int(kinfo[r, SC.KI_NDTAG]) if g == 0 else int(kinfo[r, SC.KI_AG + SC.AG_NDORA])
        m_ura = int(kinfo[r, SC.KI_AG + SC.AG_NURA]) if g == 2 else 0
        nd, nr = int(kinfo[r, SC.KI_NDRAW]), int(kinfo[r, SC.KI_NRIN])
        seen = set(range(84, 136))
        seen |= {83 - j for j in range(nd)}
        seen |= {int(LAY_RIN[f, j]) for j in range(nr)}
        seen |= {int(LAY_DORA[f, j]) for j in range(m_rev)}
        unseen = [q for q in range(136) if q not in seen]
        U = len(unseen)
        n37 = np.zeros(37, int)
        for q in unseen:
            n37[cat37_py(w[q])] += 1
        p = n37 / U
        n34r = n37[:34].copy()
        n34r[4] += n37[34]
        n34r[13] += n37[35]
        n34r[22] += n37[36]
        p34 = n34r / U
        bin_cnt[g, min(nd // 10, 7), cat37_py(w[int(LAY_URA[f, 0])])] += 1
        for q in range(84):
            if q not in seen:
                wpos[f, g, q, cat37_py(w[q])] += 1
                npos[f, g, q] += 1
                epos[f, g, q] += p
                vpos[f, g, q] += p * (1 - p)
                vpos34[f, g, q] += p34 * (1 - p34)
        slots = [int(LAY_URA[f, j]) for j in range(5)] + [int(LAY_DORA[f, j]) for j in range(5)] + \
                [int(LAY_RIN[f, j]) for j in range(4)] + list(range(14, 28))
        for s, q in enumerate(slots):
            if q in seen:
                continue
            flag = 1 if (g == 2 and s < 5 and s < m_ura) else 0
            pos_cnt[g, flag, s, cat37_py(w[q])] += 1
            pos_cnt[g, flag, s, 37] += 1
            pos_p[g, flag, s] += p
            pos_v[g, flag, s] += p * (1 - p)
            pos_v34[g, flag, s] += p34 * (1 - p34)
        if g == 2:
            who = int(kinfo[r, SC.KI_AG + SC.AG_WHO])
            ron = int(who != int(kinfo[r, SC.KI_AG + SC.AG_FROM]))
            n = n37.copy()
            n34s = n34r.copy()
            u = U
            for j in range(m_ura):
                c = cat37_py(w[int(LAY_URA[f, j])])
                eng_cnt[ron, j, c] += 1
                eng_e[ron, j] += n / u
                eng_v34[ron, j] += (n34s / u) * (1 - n34s / u)
                n[c] -= 1
                n34s[{34: 4, 35: 13, 36: 22}.get(c, c)] -= 1
                u -= 1
            hc = np.zeros(34, int)
            for i in range(13):
                hc[int(hand[r, who, i]) // 4] += 1
            for d in range(int(kinfo[r, SC.KI_DR_LO]), int(kinfo[r, SC.KI_DR_HI])):
                if dr[d, 0] == who:
                    hc[int(dr[d, 1]) // 4] += 1
            n34 = n37[:34].copy()
            n34[4] += n37[34]
            n34[13] += n37[35]
            n34[22] += n37[36]
            u0 = cat37_py(w[int(LAY_URA[f, 0])])
            u0 = {34: 4, 35: 13, 36: 22}.get(u0, u0)
            for c in range(34):
                k1, k2 = int(hc[c]), 4 - int(n34[c]) - int(hc[c])
                key = (c, k1, k2)
                a = st.setdefault(key, [0, 0, 0.0, 0.0])
                a[0] += int(u0 == c)
                a[1] += 1
                a[2] += n34[c] / U
                a[3] += n34[c] / U * (1 - n34[c] / U)
    return pos_cnt, pos_p, pos_v, eng_cnt, eng_e, st, pos_v34, eng_v34, bin_cnt, (wpos, npos, epos, vpos, vpos34)


def test_unseen_kernel_matches_reference():
    walls, fmt, kinfo, hand, dr = make_fixture(300, 1)
    acc = UnseenAcc()
    acc.run(walls, fmt, kinfo, hand, dr)
    pos_cnt, pos_p, pos_v, eng_cnt, eng_e, st, pos_v34, eng_v34, bin_cnt, wp = reference(walls, fmt, kinfo, hand, dr)
    assert np.array_equal(acc.pos_cnt, pos_cnt)
    assert np.allclose(acc.pos_ev[:, :, :, 0, :], pos_p, atol=1e-9)
    assert np.allclose(acc.pos_ev[:, :, :, 1, :], pos_v, atol=1e-9)
    assert np.allclose(acc.pos_ev[:, :, :, 2, :34], pos_v34, atol=1e-9)
    assert np.array_equal(acc.eng_cnt, eng_cnt)
    assert np.allclose(acc.eng_ev[:, :, 0, :], eng_e, atol=1e-9)
    assert np.allclose(acc.eng_ev[:, :, 2, :34], eng_v34, atol=1e-9)
    assert np.array_equal(acc.bin_cnt, bin_cnt)
    wpos, npos, epos, vpos, vpos34 = wp
    assert np.array_equal(acc.wpos_cnt, wpos)
    n, E, V37, V34 = expand_positions(acc)
    assert np.allclose(n, npos) and np.allclose(E, epos, atol=1e-9)
    assert np.allclose(V37, vpos, atol=1e-9) and np.allclose(V34, vpos34, atol=1e-9)
    tot_n = 0
    for (c, k1, k2), (o, n, e, v) in st.items():
        assert acc.st_cnt[c, k1, k2, 0] == o and acc.st_cnt[c, k1, k2, 1] == n
        assert abs(acc.st_ev[c, k1, k2, 0] - e) < 1e-9 and abs(acc.st_ev[c, k1, k2, 1] - v) < 1e-9
        tot_n += n
    assert tot_n == 34 * int(acc.grp_info[2, 0])
    assert acc.grp_info[:, 0].sum() == 300


def test_unseen_expectations_sum_to_one_per_kyoku():
    walls, fmt, kinfo, hand, dr = make_fixture(200, 2)
    acc = UnseenAcc()
    acc.run(walls, fmt, kinfo, hand, dr)
    # 每个(组, 旗标, slot)：Σ_牌 E = 局数；Σ_牌 观测 = 局数
    e = acc.pos_ev[:, :, :, 0, :].sum(-1)
    n = acc.pos_cnt[:, :, :, 37]
    assert np.allclose(e, n)
    assert np.array_equal(acc.pos_cnt[:, :, :, :37].sum(-1), n)


def test_unseen_exchangeability_under_uniform_walls():
    # 均匀随机牌山 + 与牌山无关的摸牌次数：每个里宝位置的 (观测 − 期望) 的 z 应是标准正态
    walls, fmt, kinfo, hand, dr = make_fixture(30000, 3)
    acc = UnseenAcc()
    acc.run(walls, fmt, kinfo, hand, dr)
    for g in range(3):
        o = acc.pos_cnt[g, :, 0, :37].sum(0).astype(float)
        e = acc.pos_ev[g, :, 0, 0, :].sum(0)
        v = acc.pos_ev[g, :, 0, 1, :].sum(0)
        ok = v > 25
        z = (o[ok] - e[ok]) / np.sqrt(v[ok])
        assert np.abs(z).max() < 4.5
        assert abs((z ** 2).mean() - 1) < 0.5


def test_permutation_mode_keeps_selection_and_unseen_multiset():
    walls, fmt, kinfo, hand, dr = make_fixture(400, 4)
    a0 = UnseenAcc()
    a0.run(walls, fmt, kinfo, hand, dr)
    a1 = UnseenAcc()
    a1.run(walls, fmt, kinfo, perm=True, seed=5)       # 置换重复：不分层，不需要 hand / dr
    # 期望与方差只取决于每局未见牌的多重集与局的类别，置换不改变它们
    assert np.allclose(a1.pos_ev, a0.pos_ev, atol=1e-9)
    assert np.allclose(a1.eng_ev[:, 0], a0.eng_ev[:, 0], atol=1e-9)      # 第 0 枚里宝的期望不依赖排列；j ≥ 1 的序贯期望依赖本次排列
    assert np.allclose(a1.cls_ev, a0.cls_ev, atol=1e-9)
    assert np.array_equal(a1.pos_cnt[..., 37], a0.pos_cnt[..., 37])
    assert np.array_equal(a1.grp_info, a0.grp_info) and np.array_equal(a1.cls_cnt, a0.cls_cnt)
    # 每局所有未见位置上各种牌的枚数不变（只是换了位置），观测计数本身变了
    assert np.array_equal(a1.wpos_cnt.sum(2), a0.wpos_cnt.sum(2))
    assert not np.array_equal(a1.pos_cnt, a0.pos_cnt)
    # 同一个种子给出同样的置换；不同种子给出不同的置换
    a2 = UnseenAcc()
    a2.run(walls, fmt, kinfo, perm=True, seed=5)
    a3 = UnseenAcc()
    a3.run(walls, fmt, kinfo, perm=True, seed=6)
    assert np.array_equal(a1.pos_cnt, a2.pos_cnt) and not np.array_equal(a1.pos_cnt, a3.pos_cnt)


def test_permutation_null_removes_an_injected_deficit():
    walls, fmt, kinfo, hand, dr = make_fixture(40000, 7)
    for r in range(walls.shape[0]):                      # 人为制造：里宝第 0 枚位置永远不是三筒（与一个已见位置交换）
        q = int(LAY_URA[int(fmt[r]), 0])
        if walls[r, q] // 4 == 11:
            walls[r, q], walls[r, 100] = walls[r, 100], walls[r, q]
    a0 = UnseenAcc()
    a0.run(walls, fmt, kinfo, hand, dr)
    a1 = UnseenAcc()
    a1.run(walls, fmt, kinfo, perm=True, seed=11)

    def z3p(a):
        o = a.pos_cnt[:, :, 0, :37].sum((0, 1))
        e = a.pos_ev[:, :, 0, 0, :].sum((0, 1))
        v = a.pos_ev[:, :, 0, 1, :].sum((0, 1))
        return (o[[11]].sum() - e[[11]].sum()) / np.sqrt(v[[11]].sum())

    assert z3p(a0) < -8.0
    assert abs(z3p(a1)) < 4.0


def test_lean_permutation_kernel_matches_main_kernel_in_perm_mode():
    from riichiskill.wall.unseen import PermAcc
    walls, fmt, kinfo, hand, dr = make_fixture(500, 9)
    a1 = UnseenAcc()
    a1.run(walls, fmt, kinfo, perm=True, seed=21)
    p = PermAcc(1)
    p.run(walls, fmt, kinfo, seed=21)
    assert np.array_equal(p.pos_cnt[0], a1.pos_cnt)
    assert np.array_equal(p.eng_cnt[0], a1.eng_cnt)
    assert np.allclose(p.eng_ev[0], a1.eng_ev, atol=1e-9)
    assert np.array_equal(p.bin_cnt[0], a1.bin_cnt)
    assert np.array_equal(p.wpos_cnt[0], a1.wpos_cnt)
    # 多次重复：各次重复的「每个单元格的局数」相同，不同重复的观测计数不同；存盘、取回、合并一致
    q = PermAcc(3)
    q.run(walls, fmt, kinfo, seed=22)
    assert all(np.array_equal(q.pos_cnt[i, ..., 37], q.pos_cnt[0, ..., 37]) for i in range(3))
    assert not np.array_equal(q.pos_cnt[0], q.pos_cnt[1])
    import os, tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.npz")
        q.save(path)
        q2 = PermAcc.load(path)
        assert q2.nrep == 3 and np.array_equal(q2.pos_cnt, q.pos_cnt) and np.array_equal(q2.wpos_cnt, q.wpos_cnt)
        q2.merge(q)
        assert np.array_equal(q2.eng_cnt, 2 * q.eng_cnt)
