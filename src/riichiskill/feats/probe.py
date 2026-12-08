"""荒牌流局时“和了牌的四枚全在自己手里”的探查（DATA-4 核对 (d) 的补充）。

问题：听牌面的牌种自己已经持有四枚（第五枚不存在），算不算听牌？按数据回答：对荒牌流局（含流局满贯）小局的每个座位，
用事件流还原终局手牌，把这类手牌挑出来，和目录库 ryuukyoku.tenpai0..3（流局时亮出的手牌）逐座位对照。

终局手牌用三个量表示：
  h34   未副露部分每种牌的枚数（type34）；
  own34 自己持有的枚数 = 未副露部分 + 副露里的（吃、碰、杠，含被叫来的那一枚），
  nm    副露组数。

向听数库（riichiskill.hand）的约定：和牌型里每种牌至多 4 枚，且只数未副露部分——摸进的牌种在未副露部分已有 4 枚的不可能摸到；
副露里的牌不计入这个 4 枚上限。于是出现两类“四枚全在自己手里”的手牌：

  A 类  未副露部分有某个牌种 4 枚，手牌的牌形要第 5 枚才能和（例如 1111m 加 234p 567p 789s：111m 一组、余下 1m 单骑，
        等的是第五枚 1m）。向听数库给 1 向听（第 5 枚不存在，按向听数的定义不算听牌）。
        这里用“允许第 5 枚”的一般形判定（四组加一对，牌种枚数可以是 5）单独找出来：
          PB_A2  向听数库给 ≥ 1 向听，但允许第 5 枚就能和；
          PB_A1  向听数库给 0（听牌），另外还有一个要第 5 枚才能和的牌种。
  B 类  听牌面（向听数库口径）里的牌种，自己持有（未副露部分 + 副露）已有 4 枚：副露里 3 枚加未副露 1 枚（碰后单骑），
        或四枚都在杠里。向听数库因为不数副露里的牌，仍把它当听牌面，实际不可能和：
          PB_BALL   听牌面的每个牌种自己都持有 4 枚；
          PB_BSOME  听牌面里只有一部分牌种自己持有 4 枚。

统计按 (类别位, 听牌（向听数库）, 手牌类别, 目录库听牌标记) 计数。手牌类别 0 门清未立直 1 立直 2 副露过；
目录库标记 0 未听牌 1 听牌 2 没有对应的流局记录。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.hand.core import _shanten
from riichiskill.replay import consts as RC
from riichiskill.tiles import to34

_T34 = np.array([to34(t) for t in range(37)], np.int64)

EV_TSUMO = RC.EV_TSUMO
EV_DAHAI = RC.EV_DAHAI
EV_CHI = RC.EV_CHI
EV_PON = RC.EV_PON
EV_DAIMINKAN = RC.EV_DAIMINKAN
EV_ANKAN = RC.EV_ANKAN
EV_KAKAN = RC.EV_KAKAN
EV_REACH = RC.EV_REACH

PB_A2 = 1
PB_A1 = 2
PB_BALL = 4
PB_BSOME = 8
N_FLAGS = 16

# 终局手牌还原的状态码
RP_OK = 0
RP_BAD_EVENT = 1
RP_BAD_MELD = 2
RP_HAND = 3

# stats 下标
PS_KYOKU = 0            # 检查的小局数
PS_KYOKU_BAD = 1        # 事件流还原失败的小局数
PS_SEATS = 2            # 检查的座位数
PS_SEATS_14 = 3         # 终局不是 13 枚状态的座位数
PS_SHANTEN_MISMATCH = 4  # 还原手牌的向听数与特征文件最后一行不一致的座位数
PS_LEN = 8

EX_N = 6                # 每个类别组合保存的例子数
EX_W = 6 + 34 + 34


@njit(cache=True, nogil=True)
def _apply_event(ev, meld, e, m_ptr, m1, h34, own34, nm, hsum, cls):
    """把事件 e 作用到四家的手牌上。cls[s]：0 门清未立直、1 立直、2 副露过（副露过的不会立直）。返回 (状态码, 新的副露行指针)。"""
    t = np.int64(ev[e, 0])
    a = np.int64(ev[e, 1])
    tile = np.int64(ev[e, 2])
    if t == EV_TSUMO:
        if a > 3 or tile > 36:
            return RP_BAD_EVENT, m_ptr
        k = _T34[tile]
        if h34[a, k] >= 4:
            return RP_HAND, m_ptr
        h34[a, k] += 1
        own34[a, k] += 1
        hsum[a] += 1
    elif t == EV_DAHAI:
        if a > 3 or tile > 36:
            return RP_BAD_EVENT, m_ptr
        k = _T34[tile]
        if h34[a, k] == 0:
            return RP_HAND, m_ptr
        h34[a, k] -= 1
        own34[a, k] -= 1
        hsum[a] -= 1
    elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
        if a > 3 or tile > 36 or m_ptr >= m1:
            return RP_BAD_MELD, m_ptr
        if np.int64(meld[m_ptr, 0]) != t or np.int64(meld[m_ptr, 1]) != a or np.int64(meld[m_ptr, 3]) != tile:
            return RP_BAD_MELD, m_ptr
        nc = 3 if t == EV_DAIMINKAN else 2
        for j in range(nc):
            c = np.int64(meld[m_ptr, 4 + j])
            if c > 36:
                return RP_BAD_MELD, m_ptr
            kc = _T34[c]
            if h34[a, kc] == 0:
                return RP_HAND, m_ptr
            h34[a, kc] -= 1
        hsum[a] -= nc
        m_ptr += 1
        own34[a, _T34[tile]] += 1
        nm[a] += 1
        cls[a] = 2
    elif t == EV_ANKAN:
        if a > 3 or m_ptr >= m1:
            return RP_BAD_MELD, m_ptr
        if np.int64(meld[m_ptr, 0]) != t or np.int64(meld[m_ptr, 1]) != a:
            return RP_BAD_MELD, m_ptr
        for j in range(4):
            c = np.int64(meld[m_ptr, 4 + j])
            if c > 36:
                return RP_BAD_MELD, m_ptr
            kc = _T34[c]
            if h34[a, kc] == 0:
                return RP_HAND, m_ptr
            h34[a, kc] -= 1
        hsum[a] -= 4
        m_ptr += 1
        nm[a] += 1
    elif t == EV_KAKAN:
        if a > 3 or tile > 36 or m_ptr >= m1:
            return RP_BAD_MELD, m_ptr
        if np.int64(meld[m_ptr, 0]) != t or np.int64(meld[m_ptr, 1]) != a:
            return RP_BAD_MELD, m_ptr
        kk = _T34[tile]
        if h34[a, kk] == 0:
            return RP_HAND, m_ptr
        h34[a, kk] -= 1
        hsum[a] -= 1
        m_ptr += 1
    elif t == EV_REACH:
        if a > 3:
            return RP_BAD_EVENT, m_ptr
        if cls[a] == 0:
            cls[a] = 1
    return RP_OK, m_ptr


@njit(cache=True, nogil=True)
def _init_hands(hand13, h34, own34, nm, hsum, cls):
    for s in range(4):
        nm[s] = 0
        hsum[s] = 13
        cls[s] = 0
        for k in range(34):
            h34[s, k] = 0
            own34[s, k] = 0
        for j in range(13):
            t = np.int64(hand13[s, j])
            if t > 36:
                return RP_BAD_EVENT
            k = _T34[t]
            h34[s, k] += 1
            own34[s, k] += 1
    return RP_OK


@njit(cache=True, nogil=True)
def _replay_hands(ev, meld, e0, e1, m0, m1, hand13, h34, own34, nm, hsum, cls):
    """按事件流还原终局手牌。返回状态码。"""
    st = _init_hands(hand13, h34, own34, nm, hsum, cls)
    if st != RP_OK:
        return st
    m_ptr = m0
    for e in range(e0, e1):
        st, m_ptr = _apply_event(ev, meld, e, m_ptr, m1, h34, own34, nm, hsum, cls)
        if st != RP_OK:
            return st
    return RP_OK


SNAP_COLS = 6          # out_meta 的列：小局（块内序号）、事件（块内下标）、座位、副露数、未副露枚数、手牌类别


@njit(cache=True, nogil=True)
def snapshot_chunk(ev, meld, k_e0, k_e1, k_m0, k_m1, k_hand, k_snap, out_h, out_meta):
    """对批内的小局，在指定的事件处（处理完该事件之后）记录四家的未副露手牌。

    k_snap (nk, NS) int64：每个小局要取快照的事件偏移（小局内第几个事件，0 起），−1 表示不取；偏移要互不相同。
    out_h (rows, 34) uint8、out_meta (rows, SNAP_COLS) int64 是输出缓冲。返回 (写入行数, 状态)：缓冲不够时状态为 −1，
    某个小局的事件流还原失败时状态为 −2（该小局的快照丢弃，继续下一个）。
    """
    nk = k_e0.shape[0]
    ns = k_snap.shape[1]
    h34 = np.zeros((4, 34), np.int64)
    own34 = np.zeros((4, 34), np.int64)
    nm = np.zeros(4, np.int64)
    hsum = np.zeros(4, np.int64)
    cls = np.zeros(4, np.int64)
    nrow = 0
    status = 0
    for q in range(nk):
        want = False
        for j in range(ns):
            if k_snap[q, j] >= 0:
                want = True
        if not want:
            continue
        if _init_hands(k_hand[q], h34, own34, nm, hsum, cls) != RP_OK:
            status = -2
            continue
        m_ptr = k_m0[q]
        row0 = nrow
        ok = True
        for i in range(k_e1[q] - k_e0[q]):
            e = k_e0[q] + i
            st, m_ptr = _apply_event(ev, meld, e, m_ptr, k_m1[q], h34, own34, nm, hsum, cls)
            if st != RP_OK:
                ok = False
                break
            hit = False
            for j in range(ns):
                if k_snap[q, j] == i:
                    hit = True
            if hit:
                if nrow + 4 > out_h.shape[0]:
                    return nrow, -1
                for s in range(4):
                    for k in range(34):
                        out_h[nrow, k] = h34[s, k]
                    out_meta[nrow, 0] = q
                    out_meta[nrow, 1] = e
                    out_meta[nrow, 2] = s
                    out_meta[nrow, 3] = nm[s]
                    out_meta[nrow, 4] = hsum[s]
                    out_meta[nrow, 5] = cls[s]
                    nrow += 1
        if not ok:
            nrow = row0
            status = -2
    return nrow, status


@njit(cache=True, nogil=True)
def sets_ok(c, need):
    """c（长度 34，会被改写）能否恰好分成 need 个面子（刻子或顺子）。
    从最小的牌种起：枚数 ≥ 3 取刻子（三组同起点的顺子总能换成三个刻子，所以不丢解），否则只能取顺子。"""
    for i in range(34):
        while c[i] > 0:
            if need <= 0:
                return False
            if c[i] >= 3:
                c[i] -= 3
            else:
                if i >= 27 or (i % 9) > 6:
                    return False
                if c[i + 1] <= 0 or c[i + 2] <= 0:
                    return False
                c[i] -= 1
                c[i + 1] -= 1
                c[i + 2] -= 1
            need -= 1
    return need == 0


@njit(cache=True, nogil=True)
def complete_regular(c, nm, tmp):
    """14−3·nm 枚（牌种枚数不限 4）的未副露部分能否是“(4−nm) 个面子加一对”。tmp 是长度 34 的草稿数组。"""
    for p in range(34):
        if c[p] >= 2:
            for k in range(34):
                tmp[k] = c[k]
            tmp[p] -= 2
            if sets_ok(tmp, 4 - nm):
                return True
    return False


@njit(cache=True, nogil=True)
def classify_seat(h34, own34, nm, suit_tab, hon_tab, work, c2, tmp, scratch):
    """一个座位的终局手牌（13 − 3·nm 枚未副露）→ (类别位, 向听数库的向听数, 听牌面牌种数, 其中自己持有 4 枚的牌种数,
    第 5 枚才能和的牌种数)。"""
    for k in range(34):
        work[k] = h34[k]
    s0 = _shanten(work, np.int64(nm), suit_tab, hon_tab, scratch)
    nw = 0
    nheld = 0
    if s0 == 0:
        for x in range(34):
            if work[x] < 4:
                work[x] += 1
                s1 = _shanten(work, np.int64(nm), suit_tab, hon_tab, scratch)
                work[x] -= 1
                if s1 == -1:
                    nw += 1
                    if own34[x] >= 4:
                        nheld += 1
    na = 0
    for x in range(34):
        if h34[x] == 4:
            for k in range(34):
                c2[k] = h34[k]
            c2[x] = 5
            if complete_regular(c2, nm, tmp):
                na += 1
    flags = 0
    if s0 >= 1 and na >= 1:
        flags |= PB_A2
    if s0 == 0 and na >= 1:
        flags |= PB_A1
    if s0 == 0 and nw >= 1 and nheld == nw:
        flags |= PB_BALL
    elif s0 == 0 and nheld >= 1:
        flags |= PB_BSOME
    return flags, s0, nw, nheld, na


@njit(cache=True, nogil=True)
def probe_chunk(ev, meld, dense, k_e0, k_e1, k_m0, k_m1, k_hand, k_sel, k_cat, suit_tab, hon_tab, counts, ex, ex_n,
                stats):
    """处理一批连续的小局（下标是这一批自己的下标）。

    k_sel (nk,) 是否检查；k_cat (nk, 4) 目录库听牌标记（0/1，2 = 没有记录）；
    counts (N_FLAGS, 2, 3, 3) int64：[类别位][听牌][手牌类别][目录库标记]；
    ex (N_FLAGS, EX_N, EX_W) int64：每个类别组合的前几个例子 [小局序号, 座位, 目录库标记, 手牌类别, 向听数, 副露数, h34 ×34, own34 ×34]；
    ex_n (N_FLAGS,) 已存例子数；stats (PS_LEN,)。
    """
    nk = k_e0.shape[0]
    h34 = np.zeros((4, 34), np.int64)
    own34 = np.zeros((4, 34), np.int64)
    nm = np.zeros(4, np.int64)
    hsum = np.zeros(4, np.int64)
    cls = np.zeros(4, np.int64)
    work = np.zeros(34, np.uint8)
    hu8 = np.zeros(34, np.uint8)
    c2 = np.zeros(34, np.int64)
    tmp = np.zeros(34, np.int64)
    scratch = np.zeros((2, 10), np.int16)
    for q in range(nk):
        if not k_sel[q]:
            continue
        stats[PS_KYOKU] += 1
        st = _replay_hands(ev, meld, k_e0[q], k_e1[q], k_m0[q], k_m1[q], k_hand[q], h34, own34, nm, hsum, cls)
        if st != RP_OK:
            stats[PS_KYOKU_BAD] += 1
            continue
        last = k_e1[q] - 1
        for s in range(4):
            if hsum[s] != 13 - 3 * nm[s]:
                stats[PS_SEATS_14] += 1
                continue
            stats[PS_SEATS] += 1
            for k in range(34):
                hu8[k] = h34[s, k]
            flags, s0, nw, nheld, na = classify_seat(hu8, own34[s], nm[s], suit_tab, hon_tab, work, c2, tmp, scratch)
            w = np.int64(dense[last, s])
            if (w & 15) - 1 != s0:
                stats[PS_SHANTEN_MISMATCH] += 1
            tenp = 1 if s0 == 0 else 0
            cat = np.int64(k_cat[q, s])
            counts[flags, tenp, cls[s], cat] += 1
            if flags != 0 and ex_n[flags] < EX_N:
                r = ex_n[flags]
                ex[flags, r, 0] = q
                ex[flags, r, 1] = s
                ex[flags, r, 2] = cat
                ex[flags, r, 3] = cls[s]
                ex[flags, r, 4] = s0
                ex[flags, r, 5] = nm[s]
                for k in range(34):
                    ex[flags, r, 6 + k] = h34[s, k]
                    ex[flags, r, 40 + k] = own34[s, k]
                ex_n[flags] += 1
