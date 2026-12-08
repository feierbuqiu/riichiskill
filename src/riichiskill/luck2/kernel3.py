"""【kernel.py 的扩充版，VAL-3a 第 2 级起使用】在 luck/kernel.py 的全部输出之外，每个随机节点再输出节点发生之前的整个桌面：
四家手牌（暗手）、副露、牌河（各家打过的牌种的位掩码、最近 6 张）、立直宣言时的舍牌序号、全部宝牌指示牌、四家有效进张的牌种标记、未见牌 37 种的枚数。
原有输出与 kernel.py 逐位相同（tests/luck2 里逐项核对）。

以下是原文档（kernel.py）：
一个对局块上的 Numba 内核：抽出全部随机节点“翻牌前已知”的特征，以及每个候选类别的未见枚数。

输入是重放缓存里的事件、副露、小局头，和派生特征里每个事件之后（以及每个小局开局时）四家的向听数、有效进张枚数、宝牌枚数、振听、
听牌面标记。内核按事件顺序再维护一份很小的状态（未见牌 37 种、各家手牌与副露里的牌 34 种、点数、立直、副露数、舍牌数、
活牌山、杠数、宝牌倍数），在每个随机节点发生之前取出特征：

  摸牌节点（含岭上牌）  d_*  ：上下文 d_ctx（NCTX 个 int16，见下），12 个候选类别各自的未见枚数 d_cnt，实际摸到的类别 d_act
  指示牌节点            i_*  ：开局宝牌指示牌（配牌之后、翻开之前）和杠宝牌指示牌（开杠之后、翻开之前）；候选是 37 种牌，
                               i_n 是各自的未见枚数，i_inc[c, s] 是“若指示牌是 c，座位 s 的宝牌枚数增加几枚”
  小局级                k_*  ：配牌特征 k_deal（四副手牌各 DF 个）、和了时的未见牌 k_uran（立直和了才有）、立直成立的座位位掩码

候选类别（摸牌）：类别号 = imp×6 + dd×3 + hot
  imp  摸到之后摸牌者的向听数下降（该牌种在摸牌者的有效进张标记里；听牌者就是摸到和了牌）
  dd   这枚牌是宝牌（按已翻开的指示牌，或者是赤五）
  hot  这种牌是某家听牌者的听牌面：0 没有；1 有非立直的听牌者（不振听）；2 有立直者（不振听）
这几个量都只用摸牌之前已知的信息和候选牌本身；其余的一切（手牌的具体形状、牌河）不进类别。

时间线（定理与证明第五节）：里宝放在和了时。杠宝牌指示牌在重放缓存里放在开杠事件的紧后面，这里按杠的种类处理：
  暗杠：指示牌在开杠时立即翻开（日志里总是有），节点放在岭上牌之前，与重放缓存一致；
  大明杠、加杠：真实的翻牌在岭上牌摸完并打牌之后，日志里只有岭上牌没有和了时才有这个事件（岭上开花的小局没有）。
  若把节点放在岭上牌之前，节点存在与否、岭上牌节点里“宝牌”类别算不算这枚新宝牌、未见牌总数是否扣掉它，都带着岭上牌是否和了的信息，
  估值网络能学到它，修正项在这类节点上就不再零均值（2023–2024 年听牌副露者的岭上牌格子 z = +3.2、+3.7 就是这样来的）。
  所以这两种杠的指示牌节点推迟到岭上牌摸完之后：未见牌与手牌里的宝牌增量取岭上牌之后的状态，其余特征仍是岭上牌之前的状态。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.replay import consts as RC
from riichiskill.tiles import dora_of_indicator, to34

# ---------------------------------------------------------------- 上下文列（int16）
C_KIND = 0        # 0 摸牌，1 岭上牌，2 开局宝牌指示牌，3 杠宝牌指示牌
C_SEAT = 1        # 参照座位：摸牌者 / 杠的座位 / 开局时的亲家
C_RIDX = 2        # 局序 0..15（场风×4 + 局数 − 1）
C_HONBA = 3
C_KYOTAKU = 4     # 场上供托数（含本局已成立的立直）
C_OYA = 5
C_PTS = 6         # 6..9 当前点数 / 100
C_WALL = 10       # 活牌山剩余摸牌数（节点之前）
C_TURN = 11       # 摸牌者的舍牌数 + 1（开局指示牌记 0）
C_NKAN = 12
C_TOTAL = 13      # 未见牌总数
C_REACH = 14      # 14..17 立直状态 0 无 1 已宣言 2 已成立
C_NMELD = 18      # 18..21 副露数（杠算一个，含暗杠）
C_NOPEN = 22      # 22..25 非暗杠的副露数
C_SH = 26         # 26..29 向听数（13 枚状态）
C_EFF = 30        # 30..33 有效进张枚数
C_DORA = 34       # 34..37 手牌与副露里的宝牌枚数（节点之前）
C_FUR = 38        # 38..41 振听
C_NDISC = 42      # 42..45 舍牌数
C_NRCH = 46       # 本局已成立的立直总数
NCTX = 48

N_CLS = 12        # 摸牌候选类别数
DF = 8            # 每副配牌的特征数：向听数、有效进张枚数（不含指示牌）、赤五枚数、对子数、刻子数、字牌枚数、幺九数牌枚数、幺九牌种数
DEAL_NCOL = 4 * DF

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

_T34 = np.array([to34(t) for t in range(37)], np.int64)
_DORA_NEXT = np.array([dora_of_indicator(i) for i in range(34)], np.int64)
_IS_HONOR = np.zeros(34, np.int64)
_IS_HONOR[27:] = 1
_IS_TERM = np.zeros(34, np.int64)
for _s in range(3):
    _IS_TERM[_s * 9] = 1
    _IS_TERM[_s * 9 + 8] = 1
_YAOCHU = _IS_HONOR + _IS_TERM

KH_BAKAZE, KH_KYOKU, KH_HONBA, KH_KYOTAKU, KH_OYA = RC.KH_BAKAZE, RC.KH_KYOKU, RC.KH_HONBA, RC.KH_KYOTAKU, RC.KH_OYA
KH_SCORE0, KH_DORA, KH_TEHAI0 = RC.KH_SCORE0, RC.KH_DORA, RC.KH_TEHAI0
KH_EV_LO, KH_EV_HI, KH_MELD_LO, KH_MELD_HI = RC.KH_EV_LO, RC.KH_EV_HI, RC.KH_MELD_LO, RC.KH_MELD_HI
KH_H1, H_NURA = RC.KH_H1, RC.H_NURA


MAXD = 64          # 单家舍牌数上限（引擎的牌河容量是 48）


@njit(cache=True, nogil=True)
def _emit_state(idx, o_hand, o_meld, o_rflag, o_recent, o_riich, o_dora, o_mask,
                hand37, mslot, rflag, dh, ndisc, riich, dlist, maskv):
    """把节点发生之前的桌面写进第 idx 行。手牌：每家 13 个位置，按 type37 从小到大，空位 255；
    副露：每家 4 个位置，码 = 1 + 种类×34 + 牌种（种类 0 吃[牌种为最小的一张]、1 碰、2 大明杠、3 暗杠、4 加杠），空位 0；
    牌河：各家打过的 type34 的位掩码；最近 6 张：码 = 1 + 牌种 + 34×被鸣 + 68×摸切（最近的在前），空位 0；
    riich：宣言立直时该家已有的舍牌数（没有宣言记 255）；dora：指示牌的 type34，空位 255；mask：有效进张的牌种位掩码。"""
    for s in range(4):
        n = 0
        for t in range(37):
            c = hand37[s, t]
            for _ in range(c):
                if n < 13:
                    o_hand[idx, s, n] = t
                    n += 1
        for j in range(n, 13):
            o_hand[idx, s, j] = 255
        for j in range(4):
            o_meld[idx, s, j] = mslot[s, j]
        o_rflag[idx, s] = rflag[s]
        m = ndisc[s]
        for j in range(6):
            q = m - 1 - j
            if q >= 0:
                o_recent[idx, s, j] = 1 + dh[s, q]
            else:
                o_recent[idx, s, j] = 0
        o_riich[idx, s] = riich[s]
        o_mask[idx, s] = maskv[s]
    for j in range(5):
        o_dora[idx, j] = dlist[j]


@njit(cache=True, nogil=True)
def _hash16(idx, seed):
    x = (np.uint64(idx) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    return np.int64((x >> np.uint64(40)) & np.uint64(0xFFFF))


@njit(cache=True, nogil=True)
def _fill_ctx(ctx, kind, seat, ridx, honba, kyotaku, oya, pts, wall, turn, nkan, total, reach, nmeld, nopen,
              sh, eff, dora, fur, ndisc, nrch):
    ctx[C_KIND] = kind
    ctx[C_SEAT] = seat
    ctx[C_RIDX] = ridx
    ctx[C_HONBA] = honba
    ctx[C_KYOTAKU] = kyotaku
    ctx[C_OYA] = oya
    ctx[C_WALL] = wall
    ctx[C_TURN] = turn
    ctx[C_NKAN] = nkan
    ctx[C_TOTAL] = total
    ctx[C_NRCH] = nrch
    for s in range(4):
        ctx[C_PTS + s] = pts[s] // 100
        ctx[C_REACH + s] = reach[s]
        ctx[C_NMELD + s] = nmeld[s]
        ctx[C_NOPEN + s] = nopen[s]
        ctx[C_SH + s] = sh[s]
        ctx[C_EFF + s] = eff[s]
        ctx[C_DORA + s] = dora[s]
        ctx[C_FUR + s] = fur[s]
        ctx[C_NDISC + s] = ndisc[s]


@njit(cache=True, nogil=True)
def chunk_kernel3(ev, meld, kh, aka, sel,
                 f_sh, f_eff, f_fur, f_mask,
                 s_sh, s_eff, s_fur, s_mask,
                 sample_q, seed, e_base, track_hands, debug,
                 d_krow, d_ev, d_ctx, d_cnt, d_act, d_tile, d_leak, d_cntbad, d_n37,
                 i_krow, i_ev, i_ctx, i_n, i_inc, i_tile,
                 k_deal, k_uran, k_reachmask, k_ok,
                 d_n37p, d_hand, d_meld, d_rflag, d_recent, d_riich, d_dora, d_mask,
                 i_hand, i_meld, i_rflag, i_recent, i_riich, i_dora, i_mask):
    """处理一块连续的小局（kh 的每一行一个小局，事件与副露区间指向 ev / meld 的下标）。返回 (摸牌节点数, 指示牌节点数, 状态码)。
    sel[k] 为假的小局整个跳过。sample_q ≥ 65536 时全部摸牌节点都输出，否则按事件下标的哈希抽样（指示牌节点总是全部输出）。
    d_cntbad / d_n37 只在 track_hands / debug 为真时写入。k_ok[k] = 1 表示该小局已处理且内部一致。"""
    nk = kh.shape[0]
    nd = 0
    ni = 0
    status = 0
    n37 = np.zeros(37, np.int64)
    tot37 = np.zeros(37, np.int64)
    own34 = np.zeros((4, 34), np.int64)
    hand37 = np.zeros((4, 37), np.int64)
    pts = np.zeros(4, np.int64)
    reach = np.zeros(4, np.int64)
    nmeld = np.zeros(4, np.int64)
    nopen = np.zeros(4, np.int64)
    ndisc = np.zeros(4, np.int64)
    dmult = np.zeros(34, np.int64)
    shv = np.zeros(4, np.int64)
    effv = np.zeros(4, np.int64)
    dorav = np.zeros(4, np.int64)
    furv = np.zeros(4, np.int64)
    maskv = np.zeros(4, np.int64)
    dh = np.zeros((4, MAXD), np.int64)
    rflag = np.zeros(4, np.int64)
    riich = np.zeros(4, np.int64)
    mslot = np.zeros((4, 4), np.int64)
    nslot = np.zeros(4, np.int64)
    dlist = np.zeros(5, np.int64)
    ndl = 0
    for k in range(nk):
        if sel[k] == 0:
            continue
        # ------------------------------------------------ 小局开局
        for c in range(37):
            n37[c] = 0
            tot37[c] = 0
        for c in range(34):
            tot37[c] = 4
            dmult[c] = 0
        if aka[k] != 0:
            tot37[4] = 3
            tot37[13] = 3
            tot37[22] = 3
            tot37[34] = 1
            tot37[35] = 1
            tot37[36] = 1
        for c in range(37):
            n37[c] = tot37[c]
        for s in range(4):
            for c in range(34):
                own34[s, c] = 0
            for c in range(37):
                hand37[s, c] = 0
            reach[s] = 0
            nmeld[s] = 0
            nopen[s] = 0
            ndisc[s] = 0
            rflag[s] = 0
            riich[s] = 255
            nslot[s] = 0
            for j in range(4):
                mslot[s, j] = 0
            pts[s] = kh[k, KH_SCORE0 + s]
        bad = False
        for s in range(4):
            for j in range(13):
                t = np.int64(kh[k, KH_TEHAI0 + 13 * s + j])
                if t < 0 or t > 36:
                    bad = True
                    break
                own34[s, _T34[t]] += 1
                hand37[s, t] += 1
                n37[t] -= 1
            if bad:
                break
        if bad:
            continue
        for c in range(37):
            if n37[c] < 0:
                bad = True
        ind0 = np.int64(kh[k, KH_DORA])
        if bad or ind0 > 36 or n37[ind0] <= 0:
            continue
        ridx = np.int64(kh[k, KH_BAKAZE]) * 4 + np.int64(kh[k, KH_KYOKU]) - 1
        honba = np.int64(kh[k, KH_HONBA])
        kyotaku = np.int64(kh[k, KH_KYOTAKU])
        oya = np.int64(kh[k, KH_OYA])
        e0 = np.int64(kh[k, KH_EV_LO])
        e1 = np.int64(kh[k, KH_EV_HI])
        m_ptr = np.int64(kh[k, KH_MELD_LO])
        nrch = 0
        wall = 70
        ndl = 0
        for j in range(5):
            dlist[j] = 255
        nkan = 0
        pend_rin = False
        pend_open = False       # 最近一次开杠是大明杠 / 加杠：它的杠宝牌指示牌要等岭上牌摸完才翻开
        pdora_tile = -1         # 推迟到岭上牌之后再处理的杠宝牌指示牌（牌号、事件下标、杠的座位）
        pdora_e = -1
        pdora_a = 0
        nhora = 0
        nd0 = nd
        ni0 = ni
        total0 = 0
        for c in range(37):
            total0 += n37[c]
        if total0 != 84:
            continue
        # ------------------------------------------------ 配牌特征（不含指示牌）
        for s in range(4):
            shv[s] = s_sh[k, s]
        nred = np.zeros(4, np.int64)
        for s in range(4):
            nred[s] = hand37[s, 34] + hand37[s, 35] + hand37[s, 36]
        for s in range(4):
            # 有效进张枚数：标记里的牌种 × 四副手牌之外的剩余枚数（此时指示牌还没翻开，不扣）
            effs = 0
            m = np.int64(s_mask[k, s])
            for t in range(34):
                if (m >> t) & 1:
                    left = 4
                    for q in range(4):
                        left -= own34[q, t]
                    if left > 0:
                        effs += left
            npair = 0
            ntrip = 0
            nhon = 0
            nter = 0
            nyk = 0
            for t in range(34):
                c = own34[s, t]
                if c >= 2:
                    npair += 1
                if c >= 3:
                    ntrip += 1
                if _IS_HONOR[t] == 1:
                    nhon += c
                elif _IS_TERM[t] == 1:
                    nter += c
                if _YAOCHU[t] == 1 and c > 0:
                    nyk += 1
            base = s * DF
            k_deal[k, base + 0] = shv[s]
            k_deal[k, base + 1] = effs
            k_deal[k, base + 2] = nred[s]
            k_deal[k, base + 3] = npair
            k_deal[k, base + 4] = ntrip
            k_deal[k, base + 5] = nhon
            k_deal[k, base + 6] = nter
            k_deal[k, base + 7] = nyk
        # ------------------------------------------------ 开局宝牌指示牌节点
        for s in range(4):
            dorav[s] = nred[s]
            effv[s] = k_deal[k, s * DF + 1]
            furv[s] = 1 if s_fur[k, s] else 0
        _fill_ctx(i_ctx[ni], 2, oya, ridx, honba, kyotaku, oya, pts, 70, 0, 0, total0, reach, nmeld, nopen,
                  shv, effv, dorav, furv, ndisc, 0)
        i_krow[ni] = k
        i_ev[ni] = -1
        i_tile[ni] = ind0
        for c in range(37):
            i_n[ni, c] = n37[c]
            if n37[c] > 0:
                dn = _DORA_NEXT[_T34[c]]
                for s in range(4):
                    i_inc[ni, c, s] = own34[s, dn]
            else:
                for s in range(4):
                    i_inc[ni, c, s] = 0
        for s in range(4):
            maskv[s] = np.int64(s_mask[k, s])
        _emit_state(ni, i_hand, i_meld, i_rflag, i_recent, i_riich, i_dora, i_mask,
                    hand37, mslot, rflag, dh, ndisc, riich, dlist, maskv)
        ni += 1
        n37[ind0] -= 1
        dmult[_DORA_NEXT[_T34[ind0]]] += 1
        dlist[0] = _T34[ind0]
        ndl = 1
        # ------------------------------------------------ 事件循环
        ok = True
        for e in range(e0, e1):
            t = np.int64(ev[e, 0])
            a = np.int64(ev[e, 1])
            tile = np.int64(ev[e, 2])
            if t == EV_TSUMO or t == EV_DORA:
                # 翻牌前一刻四家的特征：上一个事件之后（小局的第一个事件取开局状态）
                if e == e0:
                    for s in range(4):
                        shv[s] = s_sh[k, s]
                        furv[s] = 1 if s_fur[k, s] else 0
                        maskv[s] = np.int64(s_mask[k, s])
                        effv[s] = s_eff[k, s]
                else:
                    for s in range(4):
                        shv[s] = f_sh[e - 1, s]
                        furv[s] = 1 if f_fur[e - 1, s] else 0
                        maskv[s] = np.int64(f_mask[e - 1, s])
                        effv[s] = f_eff[e - 1, s]
                for s in range(4):
                    dsum = nred[s]
                    for q in range(34):
                        dsum += own34[s, q] * dmult[q]
                    dorav[s] = dsum
            if t == EV_TSUMO:
                if a > 3 or tile > 36 or n37[tile] <= 0:
                    ok = False
                    break
                total = 0
                for c in range(37):
                    total += n37[c]
                emit = sample_q >= 65536 or _hash16(e + e_base, seed) < sample_q
                if emit and nd >= d_krow.shape[0]:
                    status = 1
                    emit = False
                if emit:
                    kind = 1 if pend_rin else 0
                    _fill_ctx(d_ctx[nd], kind, a, ridx, honba, kyotaku, oya, pts, wall, ndisc[a] + 1, nkan, total,
                              reach, nmeld, nopen, shv, effv, dorav, furv, ndisc, nrch)
                    d_krow[nd] = k
                    d_ev[nd] = e
                    d_tile[nd] = tile
                    _emit_state(nd, d_hand, d_meld, d_rflag, d_recent, d_riich, d_dora, d_mask,
                                hand37, mslot, rflag, dh, ndisc, riich, dlist, maskv)
                    for c in range(19):
                        d_n37p[nd, c] = 0
                    for c in range(37):
                        d_n37p[nd, c // 2] |= (n37[c] & 15) << (4 * (c & 1))
                    # 候选类别的未见枚数
                    for q in range(N_CLS):
                        d_cnt[nd, q] = 0
                    ma = maskv[a]
                    act = -1
                    for c in range(37):
                        nc = n37[c]
                        if nc <= 0 and c != tile:
                            continue
                        t34 = _T34[c]
                        imp = (ma >> t34) & 1
                        red = 1 if c >= 34 else 0
                        dd = 1 if (dmult[t34] + red) > 0 else 0
                        hot = 0
                        for y in range(4):
                            if y != a and shv[y] == 0 and furv[y] == 0 and ((maskv[y] >> t34) & 1) == 1:
                                lvl = 2 if reach[y] >= 1 else 1
                                if lvl > hot:
                                    hot = lvl
                        cls = imp * 6 + dd * 3 + hot
                        if nc > 0:
                            d_cnt[nd, cls] += nc
                        if c == tile:
                            act = cls
                    d_act[nd] = act
                    # 下一次摸牌的“偷看”特征（只给植入错误的对照用）：下一次摸牌的牌是否在该座位的有效进张标记里
                    lk = 0
                    lrel = 0
                    for e2 in range(e + 1, e1):
                        if ev[e2, 0] == EV_TSUMO:
                            y2 = np.int64(ev[e2, 1])
                            t2 = np.int64(ev[e2, 2])
                            if y2 <= 3 and t2 <= 36:
                                lk = 1 if ((maskv[y2] >> _T34[t2]) & 1) == 1 else 0
                                lrel = (y2 - a) % 4
                            break
                    d_leak[nd, 0] = lk
                    d_leak[nd, 1] = lrel
                    if track_hands:
                        # 植入错误：把他家手牌当成未见牌
                        for q in range(N_CLS):
                            d_cntbad[nd, q] = 0
                        for c in range(37):
                            nc = n37[c]
                            for y in range(4):
                                if y != a:
                                    nc += hand37[y, c]
                            if nc <= 0:
                                continue
                            t34 = _T34[c]
                            imp = (ma >> t34) & 1
                            red = 1 if c >= 34 else 0
                            dd = 1 if (dmult[t34] + red) > 0 else 0
                            hot = 0
                            for y in range(4):
                                if y != a and shv[y] == 0 and furv[y] == 0 and ((maskv[y] >> t34) & 1) == 1:
                                    lvl = 2 if reach[y] >= 1 else 1
                                    if lvl > hot:
                                        hot = lvl
                            d_cntbad[nd, imp * 6 + dd * 3 + hot] += nc
                    if debug:
                        for c in range(37):
                            d_n37[nd, c] = n37[c]
                    nd += 1
                n37[tile] -= 1
                own34[a, _T34[tile]] += 1
                hand37[a, tile] += 1
                if tile >= 34:
                    nred[a] += 1
                if pend_rin:
                    pend_rin = False
                else:
                    wall -= 1
                if pdora_tile >= 0:
                    # 大明杠 / 加杠的杠宝牌指示牌：岭上牌摸完之后才翻开（日志里它只在岭上牌没有和了时才存在）。
                    # 节点用的特征仍是岭上牌之前的状态（shv 等），未见牌与手牌里的宝牌增量取岭上牌之后的状态。
                    if n37[pdora_tile] <= 0:
                        ok = False
                        break
                    total = 0
                    for c in range(37):
                        total += n37[c]
                    _fill_ctx(i_ctx[ni], 3, pdora_a, ridx, honba, kyotaku, oya, pts, wall, ndisc[pdora_a] + 1, nkan, total,
                              reach, nmeld, nopen, shv, effv, dorav, furv, ndisc, nrch)
                    i_krow[ni] = k
                    i_ev[ni] = pdora_e
                    i_tile[ni] = pdora_tile
                    for c in range(37):
                        i_n[ni, c] = n37[c]
                        if n37[c] > 0:
                            dn = _DORA_NEXT[_T34[c]]
                            for s in range(4):
                                i_inc[ni, c, s] = own34[s, dn]
                        else:
                            for s in range(4):
                                i_inc[ni, c, s] = 0
                    _emit_state(ni, i_hand, i_meld, i_rflag, i_recent, i_riich, i_dora, i_mask,
                                hand37, mslot, rflag, dh, ndisc, riich, dlist, maskv)
                    ni += 1
                    n37[pdora_tile] -= 1
                    dmult[_DORA_NEXT[_T34[pdora_tile]]] += 1
                    if ndl < 5:
                        dlist[ndl] = _T34[pdora_tile]
                        ndl += 1
                    pdora_tile = -1
            elif t == EV_DAHAI:
                if a > 3 or tile > 36:
                    ok = False
                    break
                own34[a, _T34[tile]] -= 1
                hand37[a, tile] -= 1
                if tile >= 34:
                    nred[a] -= 1
                if ndisc[a] < MAXD:
                    dh[a, ndisc[a]] = _T34[tile] + 68 * np.int64(ev[e, 3])
                rflag[a] |= np.int64(1) << _T34[tile]
                ndisc[a] += 1
            elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
                if a > 3 or tile > 36 or m_ptr >= kh[k, KH_MELD_HI]:
                    ok = False
                    break
                nc = 3 if t == EV_DAIMINKAN else 2
                for j in range(nc):
                    cj = np.int64(meld[m_ptr, 4 + j])
                    if cj > 36:
                        ok = False
                        break
                    hand37[a, cj] -= 1
                if not ok:
                    break
                tg = np.int64(ev[e, 3])
                if tg <= 3 and ndisc[tg] > 0 and ndisc[tg] <= MAXD:
                    dh[tg, ndisc[tg] - 1] += 34
                if nslot[a] < 4:
                    if t == EV_CHI:
                        k0 = _T34[np.int64(meld[m_ptr, 4])]
                        k1 = _T34[np.int64(meld[m_ptr, 5])]
                        kc = _T34[tile]
                        mslot[a, nslot[a]] = 1 + min(k0, min(k1, kc))
                    elif t == EV_PON:
                        mslot[a, nslot[a]] = 1 + 34 + _T34[tile]
                    else:
                        mslot[a, nslot[a]] = 1 + 68 + _T34[tile]
                    nslot[a] += 1
                m_ptr += 1
                own34[a, _T34[tile]] += 1
                if tile >= 34:
                    nred[a] += 1
                nmeld[a] += 1
                nopen[a] += 1
                if t == EV_DAIMINKAN:
                    nkan += 1
                    wall -= 1
                    pend_rin = True
                    pend_open = True
            elif t == EV_ANKAN:
                if a > 3 or m_ptr >= kh[k, KH_MELD_HI]:
                    ok = False
                    break
                for j in range(4):
                    cj = np.int64(meld[m_ptr, 4 + j])
                    if cj > 36:
                        ok = False
                        break
                    hand37[a, cj] -= 1
                if not ok:
                    break
                if nslot[a] < 4:
                    mslot[a, nslot[a]] = 1 + 102 + _T34[np.int64(meld[m_ptr, 4])]
                    nslot[a] += 1
                m_ptr += 1
                nmeld[a] += 1
                nkan += 1
                wall -= 1
                pend_rin = True
                pend_open = False
            elif t == EV_KAKAN:
                if a > 3 or tile > 36 or m_ptr >= kh[k, KH_MELD_HI]:
                    ok = False
                    break
                hand37[a, tile] -= 1
                for j in range(nslot[a]):
                    if mslot[a, j] == 1 + 34 + _T34[tile]:
                        mslot[a, j] = 1 + 136 + _T34[tile]
                        break
                m_ptr += 1
                nkan += 1
                wall -= 1
                pend_rin = True
                pend_open = True
            elif t == EV_REACH:
                if a > 3:
                    ok = False
                    break
                reach[a] = 1
                riich[a] = ndisc[a]
            elif t == EV_REACH_ACCEPTED:
                if a > 3:
                    ok = False
                    break
                reach[a] = 2
                pts[a] -= 1000
                kyotaku += 1
                nrch += 1
            elif t == EV_DORA:
                if tile > 36 or n37[tile] <= 0 or pdora_tile >= 0:
                    ok = False
                    break
                if pend_rin and pend_open:
                    # 大明杠 / 加杠：真实的翻牌在岭上牌与打牌之后，日志里只有岭上牌没有和了时才有这个事件。
                    # 若把节点放在岭上牌之前，节点存不存在、岭上牌节点的宝牌类别算不算这枚新宝牌，都由岭上牌是否和了决定（未来信息），
                    # 所以推迟到岭上牌摸完之后再处理（见 EV_TSUMO 分支）。暗杠的指示牌在开杠时立即翻开，不受影响。
                    pdora_tile = tile
                    pdora_e = e
                    pdora_a = a
                    continue
                total = 0
                for c in range(37):
                    total += n37[c]
                _fill_ctx(i_ctx[ni], 3, a, ridx, honba, kyotaku, oya, pts, wall, ndisc[a] + 1, nkan, total,
                          reach, nmeld, nopen, shv, effv, dorav, furv, ndisc, nrch)
                i_krow[ni] = k
                i_ev[ni] = e
                i_tile[ni] = tile
                for c in range(37):
                    i_n[ni, c] = n37[c]
                    if n37[c] > 0:
                        dn = _DORA_NEXT[_T34[c]]
                        for s in range(4):
                            i_inc[ni, c, s] = own34[s, dn]
                    else:
                        for s in range(4):
                            i_inc[ni, c, s] = 0
                _emit_state(ni, i_hand, i_meld, i_rflag, i_recent, i_riich, i_dora, i_mask,
                            hand37, mslot, rflag, dh, ndisc, riich, dlist, maskv)
                ni += 1
                n37[tile] -= 1
                dmult[_DORA_NEXT[_T34[tile]]] += 1
                if ndl < 5:
                    dlist[ndl] = _T34[tile]
                    ndl += 1
            elif t == EV_HORA:
                if nhora == 0:
                    for c in range(37):
                        k_uran[k, c] = n37[c]
                nhora += 1
        if pdora_tile >= 0:          # 推迟的指示牌之后没有岭上牌（日志不一致）：这个小局不用
            ok = False
        if not ok:
            k_ok[k] = 0
            nd = nd0
            ni = ni0
            continue
        mk = 0
        for s in range(4):
            if reach[s] == 2:
                mk |= 1 << s
        k_reachmask[k] = mk
        k_ok[k] = 1
    return nd, ni, status
