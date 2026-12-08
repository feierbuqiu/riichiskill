"""雀魂座位级打法计数内核（Numba）。

这是天凤 DEC-1 内核（riichiskill.decision.kernel）的拷贝，只改了下面三处；其余每一行都与 DEC-1 相同，所以两边定义相同的列在同一批输入上输出相同
（tests/ms/decision/test_kernel_equal.py 逐列核对）。三处改动：

1. 新增输入 desig（每个小局一个 0/1）：1 表示这个小局里亲家的第一个 tsumo 是转换工具指定的牌（不是真实摸牌），此时亲家没有“摸牌之前的
   13 枚状态”（缓存里的 13 枚是 14 枚去掉序号最大的一张），首达时刻（t3…t0）里亲家的第 0 巡观测记为缺失；其他座位与其他小局不变。
   亲家第一次打牌之前的 14 枚是真实的发牌，所以决策格、立直机会等不受影响。
2. 和了的点数：旧格式（雀魂 B 通道）里每个小局的点数变动都挂在第一个 hora 事件上，第二个 hora（双响）的点数变动为 0，每个对局最后一个小局的点数变动为 0。
   本内核对这几种情形这样处理：
     * 本 hora 的点数变动不全为 0：与 DEC-1 同式（所有非和了者付出之和 − 300×本场；双响只有第一个和了者带本场）；
     * 本 hora 的点数变动全为 0、但是双响的第二个 hora 且第一个 hora 的点数变动不全为 0：点数 = 第一个 hora 的点数变动向量里本和了者的项
       （第二个和了者不带本场与供托，这一项就是牌型点数）；
     * 其余（全为 0）：和了点数推不出来，这次和了不计入点数合计，也不计入有效次数。
   天凤和雀魂 A 通道每次和了的点数变动都不全为 0，所以这两种数据上的结果与 DEC-1 完全相同。
3. 新增 5 列：agari_val_n、houju_val_n、agari_riichi_val_n、agari_open_val_n（点数合计实际累计的次数）和 n_oya_desig。

输入（一批连续的半庄，下标都是这一批自己的下标）与输出：同 DEC-1，另加 desig int8 (nk,)。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.replay import consts as RC
from riichiskill.tiles import to34

from . import schema as S

_T34 = np.array([to34(t) for t in range(37)], np.int64)
_ITEM_OYA = S.ITEM_OYA.copy()
_ITEM_S = S.ITEM_S.copy()
_ITEM_R1 = S.ITEM_R1.copy()
_T_BLOCK = S.X_T_BLOCK.copy()

EV_TSUMO = RC.EV_TSUMO
EV_DAHAI = RC.EV_DAHAI
EV_CHI = RC.EV_CHI
EV_PON = RC.EV_PON
EV_DAIMINKAN = RC.EV_DAIMINKAN
EV_ANKAN = RC.EV_ANKAN
EV_KAKAN = RC.EV_KAKAN
EV_REACH = RC.EV_REACH
EV_REACH_ACCEPTED = RC.EV_REACH_ACCEPTED
EV_DORA = RC.EV_DORA
EV_HORA = RC.EV_HORA
EV_RYUKYOKU = RC.EV_RYUKYOKU
RES_EXHAUSTIVE = RC.RES_EXHAUSTIVE

ITEM_KYOKU = 0
ITEM_AGARI = 1
ITEM_HOUJU = 2
ITEM_RIICHI = 3
ITEM_FUURO = 4


@njit(cache=True, nogil=True, inline="always")
def _bump(o, item, is_oya, south, rk):
    """六个主要项目的局况拆分：亲家列、南场列、当时名次列各加 1（总数列由调用者自己加）。"""
    if is_oya:
        o[_ITEM_OYA[item]] += 1
    if south:
        o[_ITEM_S[item]] += 1
    o[_ITEM_R1[item] + rk] += 1


@njit(cache=True, nogil=True)
def seat_stats_chunk(ev, meld, kh, dense, start, mk, dr, gk_lo, gk_hi, desig, out):
    ng = gk_lo.shape[0]
    h34 = np.zeros((4, 34), np.int32)
    pub = np.zeros(34, np.int32)
    river = np.zeros((4, 34), np.int32)
    safe = np.zeros((4, 34), np.int32)
    ndisc = np.zeros(4, np.int32)
    nopen = np.zeros(4, np.int32)
    reach = np.zeros(4, np.int32)
    sh13 = np.zeros(4, np.int32)
    sh14 = np.zeros(4, np.int32)
    has14 = np.zeros(4, np.int32)
    dec_pend = np.zeros(4, np.int32)
    dec_ctx = np.zeros(4, np.int32)
    n_dec = np.zeros(4, np.int32)
    last_cell = np.zeros(4, np.int32)
    tfirst = np.zeros((4, 4), np.int32)
    f_fuuro = np.zeros(4, np.int32)
    f_houju = np.zeros(4, np.int32)
    f_tsumoed = np.zeros(4, np.int32)
    f_vsr = np.zeros(4, np.int32)
    f_decl = np.zeros(4, np.int32)
    sc = np.zeros(4, np.int64)
    rk = np.zeros(4, np.int32)

    for g in range(ng):
        for k in range(gk_lo[g], gk_hi[g]):
            hdr = kh[k]
            bad = hdr[RC.KH_ERR] != 0
            for s in range(4):
                if start[k, s] == 0xFFFF:
                    bad = True
            if bad:
                for s in range(4):
                    out[g, s, S.X_N_SKIP] += 1
                continue
            e0 = hdr[RC.KH_EV_LO]
            e1 = hdr[RC.KH_EV_HI]
            mp = hdr[RC.KH_MELD_LO]
            oya = hdr[RC.KH_OYA]
            south = hdr[RC.KH_BAKAZE] >= 1
            honba = hdr[RC.KH_HONBA]
            result = hdr[RC.KH_RESULT]
            dsg = desig[k] != 0
            for a in range(4):
                sc[a] = hdr[RC.KH_SCORE0 + a]
            for a in range(4):
                r = 0
                for q in range(4):
                    if q != a and (sc[q] > sc[a] or (sc[q] == sc[a] and q < a)):
                        r += 1
                rk[a] = r
            # ------------------------------------------------------------ 状态复位
            for a in range(4):
                for t in range(34):
                    h34[a, t] = 0
                    river[a, t] = 0
                    safe[a, t] = 0
                ndisc[a] = 0
                nopen[a] = 0
                reach[a] = 0
                has14[a] = 0
                sh14[a] = 0
                dec_pend[a] = 0
                dec_ctx[a] = 0
                n_dec[a] = 0
                last_cell[a] = -1
                f_fuuro[a] = 0
                f_houju[a] = 0
                f_tsumoed[a] = 0
                f_vsr[a] = 0
                f_decl[a] = 0
                for j in range(13):
                    h34[a, _T34[hdr[RC.KH_TEHAI0 + 13 * a + j]]] += 1
                s0 = (np.int64(start[k, a]) & 15) - 1
                sh13[a] = s0
                for kq in range(4):
                    # MS-3 改动 1：亲家第一摸是指定的牌时，亲家的第 0 巡观测缺失
                    tfirst[a, kq] = 0 if (s0 <= kq and not (dsg and a == oya)) else -1
            for t in range(34):
                pub[t] = 0
            pub[_T34[hdr[RC.KH_DORA]]] += 1
            wall = 70
            rin_pend = False
            nh = 0
            for a in range(4):
                o = out[g, a]
                o[S.X_N_KYOKU] += 1
                _bump(o, ITEM_KYOKU, oya == a, south, rk[a])
                if dsg and a == oya:
                    o[S.X_N_OYA_DESIG] += 1

            # ------------------------------------------------------------ 事件循环
            for i in range(e0, e1):
                t = np.int64(ev[i, 0])
                a = np.int64(ev[i, 1])
                if t == EV_TSUMO:
                    kk = _T34[ev[i, 2]]
                    h34[a, kk] += 1
                    if rin_pend:
                        rin_pend = False
                    else:
                        wall -= 1
                    s14 = (np.int64(dense[i, a]) & 15) - 1
                    sh14[a] = s14
                    has14[a] = 1
                    dec_pend[a] = 0
                    if reach[a] == 0 and nopen[a] == 0 and s14 == 0 and sc[a] >= 1000 and wall >= 4:
                        dec_pend[a] = 1
                        c = 0
                        for q in range(4):
                            if q != a and reach[q] >= 1:
                                c = 1
                        dec_ctx[a] = c
                elif t == EV_DAHAI:
                    kk = _T34[ev[i, 2]]
                    w = np.int64(dense[i, a])
                    after = (w & 15) - 1
                    before = sh14[a] if has14[a] == 1 else -9
                    locked = reach[a] >= 1
                    ctx = 0
                    for q in range(4):
                        if q != a and reach[q] == 2:
                            ctx = 1
                    st = 1 if nopen[a] > 0 else 0
                    o = out[g, a]
                    last_cell[a] = -1
                    if (not locked) and before >= 0:
                        shb = before if before < 2 else 2
                        base = S.X_DG0 + ((ctx * 2 + st) * 3 + shb) * 7
                        o[base] += 1
                        d = after - before
                        if d == 0:
                            o[base + 1] += 1
                        elif d == 1:
                            o[base + 2] += 1
                        elif d >= 2:
                            o[base + 3] += 1
                        else:
                            o[S.X_DG_NEG] += 1
                        if ctx == 1:
                            ns = 0
                            nse = 0
                            for q in range(4):
                                if q != a and reach[q] == 2:
                                    if river[q, kk] == 0:
                                        ns = 1
                                        if safe[q, kk] == 0:
                                            nse = 1
                            o[base + 4] += ns
                            o[base + 5] += nse
                        last_cell[a] = base
                    # 立直机会的结算
                    is_decl = reach[a] == 1
                    if dec_pend[a] == 1:
                        did = 1 if is_decl else 0
                        n_dec[a] += 1
                        o[S.X_RDEC_N] += 1
                        o[S.X_RDEC_DO] += did
                        if n_dec[a] == 1:
                            o[S.X_RDEC1_N] += 1
                            o[S.X_RDEC1_DO] += did
                        if dec_ctx[a] == 0:
                            o[S.X_RDEC_C0_N] += 1
                            o[S.X_RDEC_C0_DO] += did
                        else:
                            o[S.X_RDEC_C1_N] += 1
                            o[S.X_RDEC_C1_DO] += did
                        dec_pend[a] = 0
                    elif is_decl:
                        o[S.X_RDEC_MISS] += 1
                    # 状态更新
                    h34[a, kk] -= 1
                    pub[kk] += 1
                    river[a, kk] = 1
                    for q in range(4):
                        if q != a and reach[q] == 2:
                            safe[q, kk] = 1
                    ndisc[a] += 1
                    turn = ndisc[a]
                    sh13[a] = after
                    has14[a] = 0
                    if turn == 6 or turn == 9 or turn == 12:
                        ti = 0 if turn == 6 else (1 if turn == 9 else 2)
                        b = S.X_SH6_N + ti * 6
                        o[b] += 1
                        o[b + 1] += after
                        if after <= 0:
                            o[b + 2] += 1
                        if after <= 1:
                            o[b + 3] += 1
                        o[b + 4] += (w >> 4) & 127
                        if nopen[a] > 0:
                            o[b + 5] += 1
                    for kq in range(4):
                        if after <= kq and tfirst[a, kq] < 0:
                            tfirst[a, kq] = turn
                    if is_decl:
                        others = 0
                        for q in range(4):
                            if q != a and reach[q] >= 1:
                                others = 1
                        if others == 1:
                            o[S.X_RCH_CHASE] += 1
                        else:
                            o[S.X_RCH_FIRST] += 1
                        o[S.X_RCH_TURN_SUM] += turn
                        if after == 0:
                            o[S.X_RCH_WAIT_N] += 1
                            o[S.X_RCH_WAIT_SUM] += (w >> 4) & 127
                            m = mk[i, a]
                            cnt = 0
                            for tt in range(34):
                                if (m >> tt) & 1:
                                    c = 4 - pub[tt] - h34[a, tt]
                                    if c > 0:
                                        cnt += c
                            o[S.X_RCH_WAIT_SELF_SUM] += cnt
                        o[S.X_RCH_DORA_SUM] += dr[i, a]
                        if ((w >> 12) & 1) == 1 or ((w >> 13) & 1) == 1:
                            o[S.X_RCH_FURITEN] += 1
                elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
                    o = out[g, a]
                    w = np.int64(dense[i, a])
                    nc = 3 if t == EV_DAIMINKAN else 2
                    for j in range(nc):
                        c = _T34[meld[mp, 4 + j]]
                        h34[a, c] -= 1
                        pub[c] += 1
                    mp += 1
                    nopen[a] += 1
                    before13 = sh13[a]
                    sh_after = (w & 15) - 1
                    o[S.X_CALL_N] += 1
                    if t == EV_CHI:
                        o[S.X_CALL_CHI] += 1
                    elif t == EV_PON:
                        o[S.X_CALL_PON] += 1
                    else:
                        o[S.X_CALL_DKAN] += 1
                    if f_fuuro[a] == 0:
                        f_fuuro[a] = 1
                        o[S.X_FUURO_KYOKU] += 1
                        _bump(o, ITEM_FUURO, oya == a, south, rk[a])
                        o[S.X_CALL_FIRST_TURN_SUM] += ndisc[a] + 1
                    if before13 <= 0:
                        o[S.X_CALL_SH0] += 1
                    elif before13 == 1:
                        o[S.X_CALL_SH1] += 1
                    elif before13 == 2:
                        o[S.X_CALL_SH2] += 1
                    else:
                        o[S.X_CALL_SH3P] += 1
                    for q in range(4):
                        if q != a and reach[q] == 2:
                            o[S.X_CALL_VSR] += 1
                            break
                    o[S.X_CALL_DORA_SUM] += dr[i, a]
                    dec_pend[a] = 0
                    last_cell[a] = -1
                    if t != EV_DAIMINKAN:
                        d = sh_after - before13
                        o[S.X_CALLCP_N] += 1
                        if d < 0:
                            o[S.X_CALLCP_ADV] += 1
                        elif d == 0:
                            o[S.X_CALLCP_FLAT] += 1
                        else:
                            o[S.X_CALLCP_BACK] += 1
                        has14[a] = 1
                        sh14[a] = sh_after
                    else:
                        has14[a] = 0
                        sh13[a] = sh_after
                        wall -= 1
                        rin_pend = True
                        for kq in range(4):
                            if sh_after <= kq and tfirst[a, kq] < 0:
                                tfirst[a, kq] = ndisc[a]
                elif t == EV_ANKAN:
                    for j in range(4):
                        c = _T34[meld[mp, 4 + j]]
                        h34[a, c] -= 1
                        pub[c] += 1
                    mp += 1
                    wall -= 1
                    rin_pend = True
                    out[g, a, S.X_ANKAN_N] += 1
                    dec_pend[a] = 0
                    last_cell[a] = -1
                    has14[a] = 0
                    sa = (np.int64(dense[i, a]) & 15) - 1
                    sh13[a] = sa
                    for kq in range(4):
                        if sa <= kq and tfirst[a, kq] < 0:
                            tfirst[a, kq] = ndisc[a]
                elif t == EV_KAKAN:
                    kk = _T34[ev[i, 2]]
                    h34[a, kk] -= 1
                    pub[kk] += 1
                    mp += 1
                    wall -= 1
                    rin_pend = True
                    out[g, a, S.X_KAKAN_N] += 1
                    dec_pend[a] = 0
                    last_cell[a] = -1
                    has14[a] = 0
                    sa = (np.int64(dense[i, a]) & 15) - 1
                    sh13[a] = sa
                    for kq in range(4):
                        if sa <= kq and tfirst[a, kq] < 0:
                            tfirst[a, kq] = ndisc[a]
                elif t == EV_REACH:
                    reach[a] = 1
                    f_decl[a] = 1
                    out[g, a, S.X_RIICHI_DECL] += 1
                elif t == EV_REACH_ACCEPTED:
                    reach[a] = 2
                    o = out[g, a]
                    o[S.X_RIICHI_OK] += 1
                    _bump(o, ITEM_RIICHI, oya == a, south, rk[a])
                    for q in range(4):
                        if q != a:
                            f_vsr[q] = 1
                elif t == EV_DORA:
                    pub[_T34[ev[i, 2]]] += 1
                elif t == EV_HORA:
                    lo_ = np.int64(ev[i, 3])
                    base_h = RC.KH_H1 if nh == 0 else RC.KH_H2
                    # MS-3 改动 2：和了点数。z_h = 本 hora 的点数变动全为 0；z_1 = 第一个 hora 的点数变动全为 0
                    z_h = True
                    z_1 = True
                    for q in range(4):
                        if hdr[base_h + RC.H_DELTA + q] != 0:
                            z_h = False
                        if hdr[RC.KH_H1 + RC.H_DELTA + q] != 0:
                            z_1 = False
                    valid = True
                    val = np.int64(0)
                    if not z_h:
                        # 牌型点数 = 所有非和了者付出之和 − 本场支付（包牌时放铳者与包牌者各付一半，所以对所有非和了者求和）
                        sm = np.int64(0)
                        for q in range(4):
                            if q != a:
                                sm -= hdr[base_h + RC.H_DELTA + q]
                        if lo_ != a:
                            val = sm
                            if nh == 0:
                                val -= 300 * honba
                        else:
                            val = sm - 300 * honba
                    elif nh >= 1 and not z_1:
                        val = np.int64(hdr[RC.KH_H1 + RC.H_DELTA + a])
                    else:
                        valid = False
                    ow = out[g, a]
                    ow[S.X_AGARI] += 1
                    _bump(ow, ITEM_AGARI, oya == a, south, rk[a])
                    if valid:
                        ow[S.X_AGARI_VAL_SUM] += val
                        ow[S.X_AGARI_VAL_N] += 1
                    ow[S.X_AGARI_TURN_SUM] += ndisc[a] + 1
                    if lo_ == a:
                        ow[S.X_AGARI_TSUMO] += 1
                    else:
                        ow[S.X_AGARI_RON] += 1
                    if reach[a] == 2:
                        ow[S.X_AGARI_RIICHI] += 1
                        if valid:
                            ow[S.X_AGARI_RIICHI_VAL_SUM] += val
                            ow[S.X_AGARI_RIICHI_VAL_N] += 1
                        if lo_ == a:
                            ow[S.X_AGARI_RIICHI_TSUMO] += 1
                    elif nopen[a] > 0:
                        ow[S.X_AGARI_OPEN] += 1
                        if valid:
                            ow[S.X_AGARI_OPEN_VAL_SUM] += val
                            ow[S.X_AGARI_OPEN_VAL_N] += 1
                    else:
                        ow[S.X_AGARI_DAMA] += 1
                    if lo_ == a:
                        for q in range(4):
                            if q != a and f_tsumoed[q] == 0:
                                f_tsumoed[q] = 1
                                out[g, q, S.X_TSUMOED] += 1
                    else:
                        ol = out[g, lo_]
                        ol[S.X_HOUJU_HORA] += 1
                        if valid:
                            ol[S.X_HOUJU_VAL_SUM] += val
                            ol[S.X_HOUJU_VAL_N] += 1
                        if reach[a] == 2:
                            ol[S.X_HOUJU_TO_RIICHI] += 1
                        elif nopen[a] > 0:
                            ol[S.X_HOUJU_TO_OPEN] += 1
                        else:
                            ol[S.X_HOUJU_TO_DAMA] += 1
                        if f_houju[lo_] == 0:
                            f_houju[lo_] = 1
                            ol[S.X_HOUJU] += 1
                            _bump(ol, ITEM_HOUJU, oya == lo_, south, rk[lo_])
                            if reach[lo_] == 2:
                                ol[S.X_HOUJU_IN_RIICHI] += 1
                            if nopen[lo_] > 0:
                                ol[S.X_FUURO_HOUJU] += 1
                            vsr = False
                            for q in range(4):
                                if q != lo_ and reach[q] == 2:
                                    vsr = True
                            if vsr:
                                ol[S.X_HOUJU_VSR] += 1
                                if f_decl[lo_] == 0:
                                    ol[S.X_HOUJU_VSR_NR] += 1
                            if last_cell[lo_] >= 0:
                                ol[last_cell[lo_] + 6] += 1
                    nh += 1
                elif t == EV_RYUKYOKU:
                    if result == RES_EXHAUSTIVE:
                        for s in range(4):
                            w = np.int64(dense[i, s])
                            out[g, s, S.X_RY_N] += 1
                            if ((w & 15) - 1) == 0 and ((w >> 11) & 1) == 0:
                                out[g, s, S.X_RY_TENPAI] += 1

            # ------------------------------------------------------------ 小局收尾
            # 四家立直等中途流局：宣言牌引发流局的座位只有 reach、没有 reach_accepted，但下一小局的起始点数显示它付了 1000 点
            # （小局头 KH_ABORT_PEND 的位 4–7，位 8 表示下一小局存在）。目录库按 REACH step=2 计立直成立，这里与它一致。
            ap = hdr[RC.KH_ABORT_PEND]
            for a in range(4):
                if reach[a] == 1 and ((ap >> 8) & 1) == 1 and ((ap >> (4 + a)) & 1) == 1:
                    o = out[g, a]
                    o[S.X_RIICHI_OK] += 1
                    _bump(o, ITEM_RIICHI, oya == a, south, rk[a])
            for a in range(4):
                o = out[g, a]
                for kq in range(4):
                    if tfirst[a, kq] >= 0:
                        bi = _T_BLOCK[3 - kq]
                        o[bi] += 1
                        o[bi + 1] += tfirst[a, kq]
                        if kq >= 1 and tfirst[a, kq - 1] >= 0:
                            o[bi + 2] += tfirst[a, kq]
                if f_vsr[a] == 1:
                    o[S.X_VSR_KYOKU] += 1
                    if f_decl[a] == 0:
                        o[S.X_VSR_KYOKU_NR] += 1
