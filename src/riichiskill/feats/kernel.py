"""派生特征的增量内核（Numba）。

一个小局内，按事件顺序维护每家的 34 种牌枚数、副露数、全视野未见枚数、宝牌枚数、牌河牌种集合、立直状态和振听登记，
只在手牌变化处重算向听数与有效进张的牌种标记：

* 摸牌：摸牌者手牌多一枚，只算一次向听数（14 枚状态）；牌种标记沿用；未见枚数少一枚，
  四家的有效进张枚数各减去“标记里含这个牌种”的 1。
* 打牌：打牌者回到 13 枚状态。手牌与上一次 13 枚状态完全相同（摸切）就沿用向听数和标记，否则重算标记
  （一次向听数加 34 次试摸的向听数）；其余三家不变。
* 吃、碰：吃牌者进入 14 枚状态，只算向听数；大明杠、暗杠、加杠：回到 13 枚状态，重算标记。
* 杠宝牌指示牌：未见枚数少一枚（同摸牌）；四家的宝牌枚数按新宝牌的持有枚数增加。
* 立直宣言、立直成立、和了、流局：特征不变，只更新立直状态。

振听：河振听（自己的舍牌含听牌面）每个事件后现算；放过和了机会（同巡振听、立直后见逃）在别家舍牌（或加杠）
之后的下一个事件到来时登记——那个事件不是和了，就说明没有人荣和——所以只用到已经发生的事件。
同巡振听在自己下一次舍牌时解除；立直后见逃到小局结束。

输出：dense[i, s]（16 位字，位布局见 consts.py）；开局状态 start[s]；旁表记录（牌种标记或宝牌枚数变化时一条）。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.hand.core import _effective_into, _shanten
from riichiskill.replay import consts as RC
from riichiskill.tiles import dora_of_indicator, to34

from . import consts as FC

_T34 = np.array([to34(t) for t in range(37)], np.int64)
_DORA_NEXT = np.array([dora_of_indicator(i) for i in range(34)], np.int64)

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

ST_OK = FC.ST_OK
ST_BAD_EVENT = FC.ST_BAD_EVENT
ST_BAD_MELD = FC.ST_BAD_MELD
ST_HAND_COUNT = FC.ST_HAND_COUNT
ST_UNSEEN_NEG = FC.ST_UNSEEN_NEG
ST_TOO_LONG = FC.ST_TOO_LONG
ST_DORA_RANGE = FC.ST_DORA_RANGE
ST_SKIPPED_ERR = FC.ST_SKIPPED_ERR
ST_EFF_RANGE = FC.ST_EFF_RANGE
EFF_MAX = FC.EFF_MASK
INVALID = FC.INVALID_WORD
REC_REL_MAX = FC.REC_REL_MAX
REC_DORA_MAX = FC.REC_DORA_MAX


@njit(cache=True, nogil=True)
def _pack_flags(flags):
    m = np.int64(0)
    for t in range(34):
        if flags[t] != 0:
            m |= np.int64(1) << t
    return m


@njit(cache=True, nogil=True)
def _eff_of(mask, n34):
    s = np.int64(0)
    for t in range(34):
        if (mask >> t) & 1:
            s += n34[t]
    return s


@njit(cache=True, nogil=True)
def _settle13(a, h34, nm, last13, last13_nm, last13_sh, mask, sh, eff, n34, work, flags, scratch,
              suit_tab, hon_tab, stats):
    """座位 a 回到 13 枚状态：与上一次 13 枚状态的手牌相同就沿用，否则重算向听数与牌种标记。"""
    same = last13_nm[a] == nm[a]
    if same:
        for t in range(34):
            if last13[a, t] != h34[a, t]:
                same = False
                break
    if same:
        sh[a] = last13_sh[a]
        stats[FC.SX_MASK_REUSE] += 1
        return
    for t in range(34):
        work[t] = h34[a, t]
        last13[a, t] = h34[a, t]
    s0 = _effective_into(work, np.int64(nm[a]), suit_tab, hon_tab, scratch, flags)
    m = _pack_flags(flags)
    mask[a] = m
    sh[a] = s0
    eff[a] = _eff_of(m, n34)
    last13_nm[a] = nm[a]
    last13_sh[a] = s0
    stats[FC.SX_MASK_CALC] += 1


@njit(cache=True, nogil=True)
def _word(sh, eff, st14, mask, river, tpass, rpass):
    tenp13 = st14 == 0 and sh == 0
    w = (sh + 1) | (eff << FC.EFF_SHIFT) | (st14 << FC.ST14_BIT)
    if tenp13:
        if (mask & river) != 0:
            w |= 1 << FC.FUR_RV_BIT
        if tpass != 0 or rpass != 0:
            w |= 1 << FC.FUR_PS_BIT
        if mask == 0:
            w |= 1 << FC.NOWAIT_BIT
    return w


@njit(cache=True, nogil=True)
def kyoku_features(ev, meld, e0, e1, m0, m1, hand13, ind37, suit_tab, hon_tab, dense, start_row, rec, rpos, stats):
    """处理一个小局。

    ev / meld：数组（可以是一批对局的拼接），事件区间 [e0, e1)，副露行区间 [m0, m1)（同一套下标）。
    hand13：(4, 13) 配牌（type37）；ind37：开局宝牌指示牌。
    dense：(.., 4) uint16，事件 e 的字写在 dense[e]（与 ev 同下标）；start_row：(4,) uint16。
    rec：旁表记录缓冲（int64），从 rpos 开始写。返回 (状态码, 新 rpos)；状态码非零时 dense / start_row 内容无效。
    """
    h34 = np.zeros((4, 34), np.uint8)
    own34 = np.zeros((4, 34), np.int64)
    nred = np.zeros(4, np.int64)
    nm = np.zeros(4, np.int64)
    hsum = np.zeros(4, np.int64)
    n34 = np.full(34, 4, np.int64)
    mask = np.zeros(4, np.int64)
    sh = np.zeros(4, np.int64)
    eff = np.zeros(4, np.int64)
    st14 = np.zeros(4, np.int64)
    last13 = np.zeros((4, 34), np.uint8)
    last13_nm = np.full(4, -1, np.int64)
    last13_sh = np.zeros(4, np.int64)
    river = np.zeros(4, np.int64)
    reach = np.zeros(4, np.int64)
    tpass = np.zeros(4, np.int64)
    rpass = np.zeros(4, np.int64)
    dmult = np.zeros(34, np.int64)
    dcnt = np.zeros(4, np.int64)
    rmask = np.zeros(4, np.int64)
    rdora = np.full(4, -1, np.int64)
    work = np.zeros(34, np.uint8)
    flags = np.zeros(34, np.uint8)
    scratch = np.zeros((2, 10), np.int16)

    nev = e1 - e0
    if nev + 1 > REC_REL_MAX:
        return ST_TOO_LONG, rpos
    # ------------------------------------------------ 开局状态
    for s in range(4):
        for j in range(13):
            t = np.int64(hand13[s, j])
            if t > 36:
                return ST_BAD_EVENT, rpos
            k = _T34[t]
            h34[s, k] += 1
            own34[s, k] += 1
            if t >= 34:
                nred[s] += 1
        hsum[s] = 13
        for k in range(34):
            n34[k] -= h34[s, k]
    for k in range(34):
        if n34[k] < 0:
            return ST_UNSEEN_NEG, rpos
    ind = np.int64(ind37)
    if ind > 36:
        return ST_BAD_EVENT, rpos
    ki = _T34[ind]
    n34[ki] -= 1
    if n34[ki] < 0:
        return ST_UNSEEN_NEG, rpos
    dmult[_DORA_NEXT[ki]] += 1
    for s in range(4):
        d = nred[s]
        for k in range(34):
            d += own34[s, k] * dmult[k]
        dcnt[s] = d
        if d > REC_DORA_MAX:
            return ST_DORA_RANGE, rpos
    for s in range(4):
        _settle13(s, h34, nm, last13, last13_nm, last13_sh, mask, sh, eff, n34, work, flags, scratch,
                  suit_tab, hon_tab, stats)
        if eff[s] > EFF_MAX or eff[s] < 0:
            return ST_EFF_RANGE, rpos
        start_row[s] = _word(sh[s], eff[s], 0, mask[s], 0, 0, 0)
        rec[rpos] = mask[s] | (np.int64(s) << FC.REC_SEAT_SHIFT) | (dcnt[s] << FC.REC_DORA_SHIFT)
        rpos += 1
        rmask[s] = mask[s]
        rdora[s] = dcnt[s]

    # ------------------------------------------------ 事件循环
    m_ptr = m0
    pend_k = -1
    pend_seat = -1
    for i in range(nev):
        e = e0 + i
        t = np.int64(ev[e, 0])
        a = np.int64(ev[e, 1])
        tile = np.int64(ev[e, 2])
        # 上一个事件是别家的舍牌（或加杠）而这个事件不是和了：能和的听牌者放过了和了机会
        if pend_k >= 0:
            if t != EV_HORA:
                for y in range(4):
                    if y != pend_seat and st14[y] == 0 and sh[y] == 0 and ((mask[y] >> pend_k) & 1) == 1:
                        if reach[y] >= 1:
                            rpass[y] = 1
                            stats[FC.SX_PASS_RIICHI] += 1
                        else:
                            tpass[y] = 1
                            stats[FC.SX_PASS_TEMP] += 1
            pend_k = -1
        if t == EV_TSUMO:
            if a > 3 or tile > 36:
                return ST_BAD_EVENT, rpos
            k = _T34[tile]
            n34[k] -= 1
            if n34[k] < 0:
                return ST_UNSEEN_NEG, rpos
            for s in range(4):
                if (mask[s] >> k) & 1:
                    eff[s] -= 1
            if h34[a, k] >= 4:
                return ST_HAND_COUNT, rpos
            h34[a, k] += 1
            hsum[a] += 1
            own34[a, k] += 1
            red = 1 if tile >= 34 else 0
            nred[a] += red
            dcnt[a] += dmult[k] + red
            if hsum[a] != 14 - 3 * nm[a]:
                return ST_HAND_COUNT, rpos
            st14[a] = 1
            sh[a] = _shanten(h34[a], np.int64(nm[a]), suit_tab, hon_tab, scratch)
            stats[FC.SX_SHANTEN_CALC] += 1
        elif t == EV_DAHAI:
            if a > 3 or tile > 36:
                return ST_BAD_EVENT, rpos
            k = _T34[tile]
            if h34[a, k] == 0:
                return ST_HAND_COUNT, rpos
            h34[a, k] -= 1
            hsum[a] -= 1
            own34[a, k] -= 1
            red = 1 if tile >= 34 else 0
            nred[a] -= red
            dcnt[a] -= dmult[k] + red
            river[a] |= np.int64(1) << k
            tpass[a] = 0
            st14[a] = 0
            if hsum[a] != 13 - 3 * nm[a]:
                return ST_HAND_COUNT, rpos
            _settle13(a, h34, nm, last13, last13_nm, last13_sh, mask, sh, eff, n34, work, flags, scratch,
                      suit_tab, hon_tab, stats)
            pend_k = k
            pend_seat = a
        elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
            if a > 3 or tile > 36 or m_ptr >= m1:
                return ST_BAD_MELD, rpos
            if np.int64(meld[m_ptr, 0]) != t or np.int64(meld[m_ptr, 1]) != a or np.int64(meld[m_ptr, 3]) != tile:
                return ST_BAD_MELD, rpos
            nc = 3 if t == EV_DAIMINKAN else 2
            for j in range(nc):
                c = np.int64(meld[m_ptr, 4 + j])
                if c > 36:
                    return ST_BAD_MELD, rpos
                kc = _T34[c]
                if h34[a, kc] == 0:
                    return ST_HAND_COUNT, rpos
                h34[a, kc] -= 1
            hsum[a] -= nc
            m_ptr += 1
            kp = _T34[tile]
            own34[a, kp] += 1
            red = 1 if tile >= 34 else 0
            nred[a] += red
            dcnt[a] += dmult[kp] + red
            nm[a] += 1
            if t == EV_DAIMINKAN:
                st14[a] = 0
                if hsum[a] != 13 - 3 * nm[a]:
                    return ST_HAND_COUNT, rpos
                _settle13(a, h34, nm, last13, last13_nm, last13_sh, mask, sh, eff, n34, work, flags, scratch,
                          suit_tab, hon_tab, stats)
            else:
                st14[a] = 1
                if hsum[a] != 14 - 3 * nm[a]:
                    return ST_HAND_COUNT, rpos
                sh[a] = _shanten(h34[a], np.int64(nm[a]), suit_tab, hon_tab, scratch)
                stats[FC.SX_SHANTEN_CALC] += 1
        elif t == EV_ANKAN:
            if a > 3 or m_ptr >= m1:
                return ST_BAD_MELD, rpos
            if np.int64(meld[m_ptr, 0]) != t or np.int64(meld[m_ptr, 1]) != a:
                return ST_BAD_MELD, rpos
            for j in range(4):
                c = np.int64(meld[m_ptr, 4 + j])
                if c > 36:
                    return ST_BAD_MELD, rpos
                kc = _T34[c]
                if h34[a, kc] == 0:
                    return ST_HAND_COUNT, rpos
                h34[a, kc] -= 1
            hsum[a] -= 4
            m_ptr += 1
            nm[a] += 1
            st14[a] = 0
            if hsum[a] != 13 - 3 * nm[a]:
                return ST_HAND_COUNT, rpos
            _settle13(a, h34, nm, last13, last13_nm, last13_sh, mask, sh, eff, n34, work, flags, scratch,
                      suit_tab, hon_tab, stats)
        elif t == EV_KAKAN:
            if a > 3 or tile > 36 or m_ptr >= m1:
                return ST_BAD_MELD, rpos
            if np.int64(meld[m_ptr, 0]) != t or np.int64(meld[m_ptr, 1]) != a:
                return ST_BAD_MELD, rpos
            kk = _T34[tile]
            if h34[a, kk] == 0:
                return ST_HAND_COUNT, rpos
            h34[a, kk] -= 1
            hsum[a] -= 1
            m_ptr += 1
            st14[a] = 0
            if hsum[a] != 13 - 3 * nm[a]:
                return ST_HAND_COUNT, rpos
            _settle13(a, h34, nm, last13, last13_nm, last13_sh, mask, sh, eff, n34, work, flags, scratch,
                      suit_tab, hon_tab, stats)
            pend_k = kk
            pend_seat = a
        elif t == EV_REACH:
            if a > 3:
                return ST_BAD_EVENT, rpos
            reach[a] = 1
        elif t == EV_REACH_ACCEPTED:
            if a > 3:
                return ST_BAD_EVENT, rpos
            reach[a] = 2
        elif t == EV_DORA:
            if tile > 36:
                return ST_BAD_EVENT, rpos
            k = _T34[tile]
            n34[k] -= 1
            if n34[k] < 0:
                return ST_UNSEEN_NEG, rpos
            for s in range(4):
                if (mask[s] >> k) & 1:
                    eff[s] -= 1
            d = _DORA_NEXT[k]
            for s in range(4):
                dcnt[s] += own34[s, d]
            dmult[d] += 1
        elif t == EV_HORA or t == EV_RYUKYOKU:
            pass
        else:
            return ST_BAD_EVENT, rpos
        # ------------------------------------------------ 输出
        for s in range(4):
            if eff[s] > EFF_MAX or eff[s] < 0:
                return ST_EFF_RANGE, rpos
            dense[e, s] = _word(sh[s], eff[s], st14[s], mask[s], river[s], tpass[s], rpass[s])
            if mask[s] != rmask[s] or dcnt[s] != rdora[s]:
                if dcnt[s] > REC_DORA_MAX:
                    return ST_DORA_RANGE, rpos
                rec[rpos] = mask[s] | (np.int64(s) << FC.REC_SEAT_SHIFT) | (np.int64(i + 1) << FC.REC_REL_SHIFT) \
                    | (dcnt[s] << FC.REC_DORA_SHIFT)
                rpos += 1
                rmask[s] = mask[s]
                rdora[s] = dcnt[s]
    return ST_OK, rpos


@njit(cache=True, nogil=True)
def build_chunk(ev, meld, k_e0, k_e1, k_m0, k_m1, k_hand, k_ind, k_err, suit_tab, hon_tab, dense, start, rec, cnt,
                stats):
    """处理一批连续的小局。ev / meld / dense 的下标是这一批自己的下标，k_e0 … k_m1 是各小局在其中的区间；
    k_hand (nk, 4, 13)，k_ind (nk,)，k_err (nk,) 缓存里的错误码（非零就整局跳过）。
    start (nk, 4) uint16；rec 是旁表记录缓冲（int64）；cnt (nk,) 每个小局的记录数。返回写入的记录总数。"""
    nk = k_e0.shape[0]
    rpos = 0
    for q in range(nk):
        e0 = k_e0[q]
        e1 = k_e1[q]
        rstart = rpos
        if k_err[q] != 0:
            status = ST_SKIPPED_ERR
        else:
            status, rpos = kyoku_features(ev, meld, e0, e1, k_m0[q], k_m1[q], k_hand[q], k_ind[q], suit_tab,
                                          hon_tab, dense, start[q], rec, rpos, stats)
        if status != ST_OK:
            for e in range(e0, e1):
                for s in range(4):
                    dense[e, s] = INVALID
            for s in range(4):
                start[q, s] = INVALID
            rpos = rstart
            for s in range(4):
                rec[rpos] = np.int64(s) << FC.REC_SEAT_SHIFT
                rpos += 1
            if status == ST_SKIPPED_ERR:
                stats[FC.SX_KYOKU_ERRSKIP] += 1
            else:
                stats[FC.SX_KYOKU_BAD] += 1
                stats[FC.SX_LASTERR] = status          # 最近一次内核校验失败的状态码
        else:
            stats[FC.SX_KYOKU_OK] += 1
        stats[FC.SX_EVENTS] += e1 - e0
        cnt[q] = rpos - rstart
    stats[FC.SX_RECORDS] += rpos
    return rpos
