"""验收用的逐小局扫描（Numba）：只读特征文件和重放缓存里的事件，核对和了者、立直者的特征，并统计分布。

不使用增量内核的任何内部状态：向听数、有效进张枚数、振听标记直接取自 dense.bin 的字，牌种标记与宝牌枚数按旁表逐行还原。

扫描一个小局区间 [k_lo, k_hi)，输出：

* hora_rec   每个和了事件一行（列见 HR_*）：和了者在和了之前那一行的字与牌种标记、和了牌（前一个非和了事件的牌）、
             含和了牌的宝牌枚数、立直状态、是否有副露；
* reach_rec  每次立直宣言一行（列见 RR_*）：宣言时的向听数、宣言打牌之后的向听数、之后每一行的向听数核对、牌种标记变化；
* cnt        计数（C_*）；
* h_*        分布直方图：
    h_turn  (25, 2, 10)       打牌之后的向听数：巡目（本家第几次打牌，24 以上并入 24）× 是否有副露 × 向听数+1
    h_wait  (2, 2, 4, 128)    听牌（打牌之后、向听数 0）的听牌枚数：已立直 × 有副露 × 振听（bit0 河振听、bit1 见逃）× 枚数
    h_eff   (10, 2, 128)      打牌之后的有效进张枚数：向听数+1 × 有副露 × 枚数
    h_dora  (2, 16)           打牌之后手牌与副露里的宝牌枚数（15 以上并入 15）：有副露 × 枚数
    h_draw  (25, 2, 10)       摸牌之后（14 枚状态）的向听数：巡目（本家已打牌数+1）× 是否有副露 × 向听数+1
    h_start (10, 128)         开局状态（配牌入手）的向听数+1 × 有效进张枚数
"""
from __future__ import annotations

import numpy as np
from numba import njit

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

# hora_rec 的列
HR_KYOKU = 0      # 整年小局序号
HR_EV = 1         # 整年事件下标（和了事件）
HR_SEAT = 2       # 和了者
HR_TARGET = 3     # 事件的 extra：放铳者（自摸时等于和了者）
HR_WORD = 4       # 和了者在和了事件之前那一行的字
HR_MASK = 5       # 同一行的牌种标记
HR_PTYPE = 6      # 前一个非和了事件的类型（没有为 0）
HR_PSEAT = 7      # 其座位
HR_PTILE = 8      # 其牌（type37，没有为 255）
HR_DORA = 9       # 和了者的宝牌枚数：自摸取那一行的值；荣和再加上和了牌的宝牌价值
HR_REACH = 10     # 和了者的立直状态 0 / 1 / 2
HR_SEQ = 11       # 在本小局的和了事件里的序号（双响时 0、1）
HR_OPEN = 12      # 和了者是否有过吃、碰、大明杠
HR_NCOL = 13

# reach_rec 的列
RR_KYOKU = 0
RR_SEAT = 1
RR_EV = 2             # 立直宣言事件的整年下标
RR_SH_AT_REACH = 3    # 宣言事件之后（14 枚状态）的向听数
RR_DECL_EV = 4        # 宣言之后第一次打牌（宣言牌）的事件下标，没有为 −1
RR_SH_DECL = 5        # 宣言牌打出之后的向听数（没有宣言牌为 99）
RR_ACCEPTED = 6       # 立直成立
RR_ROWS13 = 7         # 宣言牌之后的 13 枚状态行数（含宣言牌那一行）
RR_VIOL13 = 8         # 其中向听数不是 0 的行数
RR_ROWS14 = 9         # 宣言牌之后的 14 枚状态行数
RR_VIOL14 = 10        # 其中向听数大于 0 的行数
RR_CHG_ANKAN = 11     # 牌种标记变化发生在本人暗杠事件上的次数
RR_CHG_OTHER = 12     # 牌种标记在其他事件上变化的次数
RR_N_ANKAN = 13       # 立直之后本人暗杠的次数
RR_FIRST_VIOL_EV = 14
RR_FIRST_VIOL_WORD = 15
RR_FIRST_CHG_EV = 16
RR_NCOL = 17

# 计数 cnt
C_KYOKU_VALID = 0
C_KYOKU_INVALID = 1
C_EVENTS = 2
C_HORA = 3
C_REACH = 4
C_HORA_OVERFLOW = 5
C_REACH_OVERFLOW = 6
C_DISCARDS = 7
C_DRAWS = 8
C_ROWS = 9              # 座位×事件行数（有效小局）
C_ROWS_ST14 = 10        # 其中 14 枚状态
C_ROWS_TENPAI13 = 11    # 其中 13 枚状态且向听数 0（听牌）
C_ROWS_FR = 12          # 听牌行里河振听标记
C_ROWS_FP = 13          # 听牌行里见逃（同巡或立直后）标记
C_ROWS_FRFP = 14        # 两个都有
C_ROWS_NOWAIT = 15      # 标记为空位
C_ROWS_EFF0 = 16        # 听牌行里听牌枚数为 0（听牌面的牌种已全部见到）
C_LEN = 20

# kflags 的位
KF_RIICHI = 1      # 该座位在本小局宣言过立直
KF_OPEN = 2        # 吃、碰或大明杠过
KF_ANKAN = 4       # 暗杠过

TURN_MAX = 24
EFF_LEN = 128
DORA_MAX = 15


@njit(cache=True, nogil=True)
def _apply(side, p, p1, rel, cm, cd):
    """把旁表里 rel 不超过给定值的记录依次生效到 cm（牌种标记）与 cd（宝牌枚数）。返回新的位置。"""
    while p < p1 and ((side[p] >> FC.REC_REL_SHIFT) & FC.REC_REL_MAX) <= rel:
        v = side[p]
        s = (v >> FC.REC_SEAT_SHIFT) & 3
        cm[s] = v & FC.REC_MASK34
        cd[s] = (v >> FC.REC_DORA_SHIFT) & FC.REC_DORA_MAX
        p += 1
    return p


@njit(cache=True, nogil=True)
def scan_kyoku_range(ev, dense, start, side, side_index, kyoku_ev, k_lo, k_hi, k_ind,
                     hora_rec, hn, reach_rec, rn, cnt, h_turn, h_wait, h_eff, h_dora, h_draw, h_start, kflags):
    """扫描整年小局序号 [k_lo, k_hi)；k_ind[k − k_lo] 是该小局开局宝牌指示牌（type37）。
    kflags (k_hi − k_lo, 4) uint8：每个小局每个座位的位标记（KF_*），被跳过的小局为 0。
    hora_rec / reach_rec 从第 hn / rn 行开始追加，返回新的 (hn, rn)。被跳过（字为 0xFFFF）的小局只计数。"""
    cm = np.zeros(4, np.int64)
    cd = np.zeros(4, np.int64)
    rch = np.zeros(4, np.int64)
    ndisc = np.zeros(4, np.int64)
    nopen = np.zeros(4, np.int64)
    nank = np.zeros(4, np.int64)
    rr_row = np.zeros(4, np.int64)
    decl_done = np.zeros(4, np.int64)
    decl_mask = np.zeros(4, np.int64)
    dmult = np.zeros(34, np.int64)
    for k in range(k_lo, k_hi):
        e0 = kyoku_ev[k]
        e1 = kyoku_ev[k + 1]
        n = e1 - e0
        if np.int64(start[k, 0]) == FC.INVALID_WORD:
            cnt[C_KYOKU_INVALID] += 1
            continue
        cnt[C_KYOKU_VALID] += 1
        cnt[C_EVENTS] += n
        for s in range(4):
            cm[s] = 0
            cd[s] = 0
            rch[s] = 0
            ndisc[s] = 0
            nopen[s] = 0
            nank[s] = 0
            rr_row[s] = -1
            decl_done[s] = 0
            decl_mask[s] = 0
        for j in range(34):
            dmult[j] = 0
        ind = np.int64(k_ind[k - k_lo])
        dmult[_DORA_NEXT[_T34[ind]]] += 1
        p = side_index[k]
        p1 = side_index[k + 1]
        p = _apply(side, p, p1, 0, cm, cd)
        for s in range(4):
            w = np.int64(start[k, s])
            h_start[w & 15, (w >> FC.EFF_SHIFT) & FC.EFF_MASK] += 1
        pe_type = np.int64(0)
        pe_seat = np.int64(-1)
        pe_tile = np.int64(255)
        nh = 0
        for i in range(n):
            e = e0 + i
            t = np.int64(ev[e, 0])
            a = np.int64(ev[e, 1])
            tile = np.int64(ev[e, 2])
            extra = np.int64(ev[e, 3])
            # ---------------- 事件之前的状态（行 i）：和了记录
            if t == EV_HORA and a < 4:
                cnt[C_HORA] += 1
                if hn < hora_rec.shape[0]:
                    if i == 0:
                        wprev = np.int64(start[k, a])
                    else:
                        wprev = np.int64(dense[e - 1, a])
                    hora_rec[hn, HR_KYOKU] = k
                    hora_rec[hn, HR_EV] = e
                    hora_rec[hn, HR_SEAT] = a
                    hora_rec[hn, HR_TARGET] = extra
                    hora_rec[hn, HR_WORD] = wprev
                    hora_rec[hn, HR_MASK] = cm[a]
                    hora_rec[hn, HR_PTYPE] = pe_type
                    hora_rec[hn, HR_PSEAT] = pe_seat
                    hora_rec[hn, HR_PTILE] = pe_tile
                    dv = cd[a]
                    if extra != a and pe_tile <= 36 and (pe_type == EV_DAHAI or pe_type == EV_KAKAN or
                                                        pe_type == EV_ANKAN):
                        dv += dmult[_T34[pe_tile]]
                        if pe_tile >= 34:
                            dv += 1
                    hora_rec[hn, HR_DORA] = dv
                    hora_rec[hn, HR_REACH] = rch[a]
                    hora_rec[hn, HR_SEQ] = nh
                    hora_rec[hn, HR_OPEN] = 1 if nopen[a] > 0 else 0
                    hn += 1
                else:
                    cnt[C_HORA_OVERFLOW] += 1
                nh += 1
            # ---------------- 事件对追踪量的影响
            if t == EV_DAHAI:
                ndisc[a] += 1
            elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
                nopen[a] += 1
            elif t == EV_ANKAN:
                nank[a] += 1
            elif t == EV_DORA:
                if tile <= 36:
                    dmult[_DORA_NEXT[_T34[tile]]] += 1
            elif t == EV_REACH:
                rch[a] = 1
                cnt[C_REACH] += 1
                if rn < reach_rec.shape[0]:
                    rr_row[a] = rn
                    for c in range(RR_NCOL):
                        reach_rec[rn, c] = 0
                    reach_rec[rn, RR_KYOKU] = k
                    reach_rec[rn, RR_SEAT] = a
                    reach_rec[rn, RR_EV] = e
                    reach_rec[rn, RR_SH_AT_REACH] = (np.int64(dense[e, a]) & 15) - 1
                    reach_rec[rn, RR_DECL_EV] = -1
                    reach_rec[rn, RR_SH_DECL] = 99
                    reach_rec[rn, RR_FIRST_VIOL_EV] = -1
                    reach_rec[rn, RR_FIRST_CHG_EV] = -1
                    rn += 1
                else:
                    rr_row[a] = -1
                    cnt[C_REACH_OVERFLOW] += 1
            elif t == EV_REACH_ACCEPTED:
                rch[a] = 2
                if rr_row[a] >= 0:
                    reach_rec[rr_row[a], RR_ACCEPTED] = 1
            # ---------------- 事件之后的状态（行 i+1）
            p = _apply(side, p, p1, i + 1, cm, cd)
            if t == EV_DAHAI:
                w = np.int64(dense[e, a])
                tt = ndisc[a]
                if tt > TURN_MAX:
                    tt = TURN_MAX
                op = 1 if nopen[a] > 0 else 0
                sh1 = w & 15
                eff = (w >> FC.EFF_SHIFT) & FC.EFF_MASK
                h_turn[tt, op, sh1] += 1
                h_eff[sh1, op, eff] += 1
                dd = cd[a]
                if dd > DORA_MAX:
                    dd = DORA_MAX
                h_dora[op, dd] += 1
                if sh1 == 1:
                    fur = ((w >> FC.FUR_RV_BIT) & 1) | (((w >> FC.FUR_PS_BIT) & 1) << 1)
                    h_wait[1 if rch[a] >= 1 else 0, op, fur, eff] += 1
                cnt[C_DISCARDS] += 1
                if rch[a] == 1 and decl_done[a] == 0 and rr_row[a] >= 0:
                    decl_done[a] = 1
                    decl_mask[a] = cm[a]
                    reach_rec[rr_row[a], RR_DECL_EV] = e
                    reach_rec[rr_row[a], RR_SH_DECL] = sh1 - 1
            elif t == EV_TSUMO and a < 4:
                w = np.int64(dense[e, a])
                tt = ndisc[a] + 1
                if tt > TURN_MAX:
                    tt = TURN_MAX
                op = 1 if nopen[a] > 0 else 0
                h_draw[tt, op, w & 15] += 1
                cnt[C_DRAWS] += 1
            # ---------------- 全部座位×事件行的标记频数
            for s in range(4):
                w = np.int64(dense[e, s])
                cnt[C_ROWS] += 1
                if ((w >> FC.ST14_BIT) & 1) == 1:
                    cnt[C_ROWS_ST14] += 1
                elif (w & 15) == 1:
                    cnt[C_ROWS_TENPAI13] += 1
                    fr_ = (w >> FC.FUR_RV_BIT) & 1
                    fp_ = (w >> FC.FUR_PS_BIT) & 1
                    cnt[C_ROWS_FR] += fr_
                    cnt[C_ROWS_FP] += fp_
                    cnt[C_ROWS_FRFP] += fr_ & fp_
                    cnt[C_ROWS_NOWAIT] += (w >> FC.NOWAIT_BIT) & 1
                    if ((w >> FC.EFF_SHIFT) & FC.EFF_MASK) == 0:
                        cnt[C_ROWS_EFF0] += 1
            # ---------------- 立直者之后每一行的核对
            for s in range(4):
                if decl_done[s] == 0 or rr_row[s] < 0:
                    continue
                r = rr_row[s]
                w = np.int64(dense[e, s])
                shs = (w & 15) - 1
                if ((w >> FC.ST14_BIT) & 1) == 1:
                    reach_rec[r, RR_ROWS14] += 1
                    if shs > 0:
                        reach_rec[r, RR_VIOL14] += 1
                        if reach_rec[r, RR_FIRST_VIOL_EV] < 0:
                            reach_rec[r, RR_FIRST_VIOL_EV] = e
                            reach_rec[r, RR_FIRST_VIOL_WORD] = w
                else:
                    reach_rec[r, RR_ROWS13] += 1
                    if shs != 0:
                        reach_rec[r, RR_VIOL13] += 1
                        if reach_rec[r, RR_FIRST_VIOL_EV] < 0:
                            reach_rec[r, RR_FIRST_VIOL_EV] = e
                            reach_rec[r, RR_FIRST_VIOL_WORD] = w
                    if cm[s] != decl_mask[s]:
                        if t == EV_ANKAN and a == s:
                            reach_rec[r, RR_CHG_ANKAN] += 1
                        else:
                            reach_rec[r, RR_CHG_OTHER] += 1
                        if reach_rec[r, RR_FIRST_CHG_EV] < 0:
                            reach_rec[r, RR_FIRST_CHG_EV] = e
                        decl_mask[s] = cm[s]
                if t == EV_ANKAN and a == s:
                    reach_rec[r, RR_N_ANKAN] += 1
            if t != EV_HORA:
                pe_type = t
                pe_seat = a
                pe_tile = tile
        for s in range(4):
            f = 0
            if rch[s] >= 1:
                f |= KF_RIICHI
            if nopen[s] > 0:
                f |= KF_OPEN
            if nank[s] > 0:
                f |= KF_ANKAN
            kflags[k - k_lo, s] = f
    return hn, rn


def scan_range(year: int, k_lo: int, k_hi: int, feats_root: str | None = None, replay_root: str | None = None) -> dict:
    """对一个年份的小局 [k_lo, k_hi) 做扫描（读取特征文件与重放缓存）。返回各记录与直方图。"""
    from riichiskill.replay.cache import YearCache

    from .build import YearSource
    from .reader import YearFeats

    yc = YearCache(year, replay_root)
    yf = YearFeats(year, feats_root, cache=yc)
    nk = int(k_hi - k_lo)
    src = YearSource(year, replay_root)
    kc = src.kyoku_cols(k_lo, k_hi)
    hora = np.zeros((2 * nk + 8, HR_NCOL), np.int64)
    reach = np.zeros((4 * nk + 8, RR_NCOL), np.int64)
    cnt = np.zeros(C_LEN, np.int64)
    h_turn = np.zeros((TURN_MAX + 1, 2, 10), np.int64)
    h_wait = np.zeros((2, 2, 4, EFF_LEN), np.int64)
    h_eff = np.zeros((10, 2, EFF_LEN), np.int64)
    h_dora = np.zeros((2, DORA_MAX + 1), np.int64)
    h_draw = np.zeros((TURN_MAX + 1, 2, 10), np.int64)
    h_start = np.zeros((10, EFF_LEN), np.int64)
    kflags = np.zeros((nk, 4), np.uint8)
    hn, rn = scan_kyoku_range(np.asarray(yc.events), np.asarray(yf.dense), np.asarray(yf.start), np.asarray(yf.side),
                              np.asarray(yf.side_index), np.asarray(yf.kyoku_ev), int(k_lo), int(k_hi), kc["ind"],
                              hora, 0, reach, 0, cnt, h_turn, h_wait, h_eff, h_dora, h_draw, h_start, kflags)
    return dict(hora=hora[:hn].copy(), reach=reach[:rn].copy(), cnt=cnt, h_turn=h_turn, h_wait=h_wait, h_eff=h_eff,
                h_dora=h_dora, h_draw=h_draw, h_start=h_start, kflags=kflags)
