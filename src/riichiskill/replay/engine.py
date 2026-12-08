"""重放状态机（Numba）。

一个小局的事件按紧凑数组一个个应用，维护实现细则第三章第 2 小节的全部状态，并逐事件核对：
  1. 逐牌种守恒：四家手牌 + 副露 + 牌河（未被鸣走的）+ 已翻指示牌 + 未见牌 = 总枚数；
  2. 未见牌总数 = 活牌山剩余 + 14 − 已翻指示牌数（刚开杠、岭上牌未摸的窗口里右边加 1：
     那一枚已经从活牌山尾部挪进王牌，岭上牌还没从王牌里拿走）；
  3. 打出的牌在手里；摸到的牌未见枚数大于 0；手牌枚数与副露数相符；被鸣的牌是上一张舍牌；轮次顺序；
  4. 小局之间：起始点数 − 1000×立直成立 + 点数变动 = 下一局起始点数；供托同理。
随机节点（开局宝牌指示牌、摸牌、岭上牌、杠宝牌指示牌、里宝牌指示牌）在状态改变之前输出，
概率 p[c] = n[c] / 未见牌总数。杠宝牌指示牌的事件由解析器放在开杠事件的紧后面。

数组约定（调用者分配，见 api.make_workspace）：
  Z int16[15,37]  S int32[S_LEN]  RIV int16[4,RIV_MAX,3]  MEL int16[4,MEL_MAX,6]
  cfg int64[CFG_LEN]  ACC float64[3,N_CELL,37]  NC int64[8]  SINK int16[cap,ND_COLS]
  TRACE int32[n+1,SNAP_LEN]  ERR int64[2]
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .consts import (
    CFG_ACC, CFG_CHECK, CFG_KYOKU, CFG_PEEK, CFG_SINK, CFG_SINK_CAP, CFG_SINK_N, CFG_STOP, CFG_TRACE,
    ERR_AFTER_RESULT, ERR_ANKAN_SHAPE, ERR_BAD_TILE, ERR_CALL_CONSUMED, ERR_CALL_SHAPE,
    ERR_CALL_TARGET, ERR_CONSERVE_TILE, ERR_CONSERVE_WALL, ERR_DISCARD_NOT_IN_HAND,
    ERR_DORA_ORDER, ERR_DORA_UNSEEN, ERR_DRAW_UNSEEN_ZERO, ERR_DRAW_WALL_EMPTY, ERR_HAND_SIZE,
    ERR_HORA_STATE, ERR_KAKAN_NO_PON, ERR_KYOKU_HEADER, ERR_KYOTAKU_CHAIN, ERR_MELD_ROW,
    ERR_NDORA_OVER, ERR_NO_RESULT, ERR_ORDER, ERR_REACH_STATE, ERR_RESULT_CONTEXT,
    ERR_RIVER_OVERFLOW, ERR_SCORE_CHAIN, ERR_TSUMOGIRI, ERR_URA_COUNT, ERR_URA_MISMATCH,
    EV_ANKAN, EV_CHI, EV_DAHAI, EV_DAIMINKAN, EV_DORA, EV_HORA, EV_KAKAN, EV_PON, EV_REACH,
    EV_REACH_ACCEPTED, EV_RYUKYOKU, EV_TSUMO, H_ACTOR, H_DELTA, H_NURA, H_TARGET, H_URA,
    KH_ABORT_PEND, KH_DORA, KH_DSUM0, KH_ERR, KH_ERR_EV, KH_EV_HI, KH_EV_LO, KH_FLAGS, KH_H1, KH_H2,
    KH_KYOTAKU, KH_KYOTAKU_END, KH_MELD_HI, KH_MELD_LO, KH_NKAN, KH_NREACH, KH_OYA, KH_RESULT,
    KH_RY_DELTA0, KH_SCORE0, KH_SEND0, KH_TEHAI0, MEL_COLS, MEL_MAX, ND_KYOKU, ND_N0, NK_DRAW,
    NK_KAN_DORA, NK_OPEN_DORA, NK_RINSHAN, NK_URA, N_NRC, N_PST, N_SEG, PH_ACT, PH_DRAW,
    PH_END, PH_RINSHAN, RES_DOUBLE_RON, RES_EXHAUSTIVE, RES_KYUUSHU, RES_NAGASHI, RES_RON,
    RES_SANCHAHOU, RES_SUUCHA, RES_SUUFON, RES_SUUKAIKAN, RES_TSUMO, RIV_MAX, S_ANYCALL, S_CUR,
    S_DOUBLE, S_DRAWN, S_EXPECT, S_FLAGS, S_IPPATSU, S_KANSEAT, S_KYOTAKU, S_LASTD_IDX,
    S_LASTD_SEAT, S_LASTD_TILE, S_LASTKAN_TYPE, S_LEN, S_NDISC, S_NDORA, S_NHORA, S_NKAN,
    S_NMELD, S_NOPEN, S_NREACHACC, S_PENDING, S_PHASE, S_REACH, S_REACHACC, S_RESULT, S_RINDRAW,
    S_RIICHIWIN, S_RLEN, S_SCORE, S_TOTDISC, S_URA_DONE, S_URA_REF, S_WALL, Z_HAND, Z_IND, Z_MELD, Z_N,
    Z_RIVER, Z_ROWS, Z_TOT,
)

_YAOCHUU = np.zeros(37, dtype=np.int8)
for _i in (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33):
    _YAOCHUU[_i] = 1


@njit(cache=True)
def _t34(t):
    if t >= 34:
        return 4 + 9 * (t - 34)
    return t


@njit(cache=True)
def _emit(kind, seat, tile, nvec, total, ev_idx, sub, S, cfg, ACC, NC, SINK):
    """输出一个随机节点：累计校准量和/或写进节点表。必须在状态改变之前调用。"""
    turn = 0
    seg = 0
    pst = 0
    nr = 0
    if seat >= 0 and seat < 4 and (kind == NK_DRAW or kind == NK_RINSHAN or kind == NK_KAN_DORA):
        turn = S[S_NDISC + seat] + 1
        if turn <= 3:
            seg = 0
        elif turn <= 6:
            seg = 1
        elif turn <= 9:
            seg = 2
        elif turn <= 12:
            seg = 3
        else:
            seg = 4
        if S[S_REACH + seat] >= 1:
            pst = 1
        elif S[S_NOPEN + seat] > 0:
            pst = 2
        for q in range(4):
            if q != seat and S[S_REACH + q] >= 1:
                nr += 1
        if nr > 2:
            nr = 2
    if cfg[CFG_ACC] != 0 and tile < 37:
        cell = ((kind * N_SEG + seg) * N_PST + pst) * N_NRC + nr
        inv = 1.0 / total
        ACC[0, cell, tile] += 1.0
        for c in range(37):
            p = nvec[c] * inv
            ACC[1, cell, c] += p
            ACC[2, cell, c] += p * (1.0 - p)
        NC[kind] += 1
    if cfg[CFG_SINK] != 0:
        k = cfg[CFG_SINK_N]
        if k < cfg[CFG_SINK_CAP]:
            SINK[k, 0] = kind
            SINK[k, 1] = seat
            SINK[k, 2] = tile
            SINK[k, 3] = total
            SINK[k, 4] = turn
            SINK[k, 5] = pst
            SINK[k, 6] = nr
            SINK[k, 7] = ev_idx
            SINK[k, 8] = sub
            SINK[k, ND_KYOKU] = cfg[CFG_KYOKU]
            for c in range(37):
                SINK[k, ND_N0 + c] = nvec[c]
        cfg[CFG_SINK_N] = k + 1


@njit(cache=True)
def _sum37(v):
    s = 0
    for c in range(37):
        s += v[c]
    return s


@njit(cache=True)
def _hand_sum(Z, a):
    s = 0
    for c in range(37):
        s += Z[Z_HAND + a, c]
    return s


@njit(cache=True)
def _conserve(Z, S, level):
    """核对两条守恒等式。level 1 只核对标量那条，2 两条都核对。"""
    if level >= 2:
        for c in range(37):
            s = 0
            for r in range(13):
                s += Z[r, c]
            s += Z[Z_N, c]
            if s != Z[Z_TOT, c]:
                return ERR_CONSERVE_TILE
    sn = 0
    for c in range(37):
        sn += Z[Z_N, c]
    if sn != S[S_WALL] + 14 - S[S_NDORA] + S[S_PENDING]:
        return ERR_CONSERVE_WALL
    return 0


@njit(cache=True)
def snapshot(Z, S, RIV, MEL, out):
    """把全部状态压成一个 int32 向量（测试与截断不变检验用）。"""
    k = 0
    for r in range(Z_ROWS - 1):
        for c in range(37):
            out[k] = Z[r, c]
            k += 1
    for i in range(S_LEN):
        out[k] = S[i]
        k += 1
    for a in range(4):
        for j in range(RIV_MAX):
            if j < S[S_RLEN + a]:
                out[k] = 1 + RIV[a, j, 0] + 64 * RIV[a, j, 2] + 128 * RIV[a, j, 1]
            else:
                out[k] = 0
            k += 1
    for a in range(4):
        for m in range(MEL_MAX):
            for c in range(MEL_COLS):
                out[k] = MEL[a, m, c]
                k += 1


@njit(cache=True)
def init_kyoku(hdr, aka, Z, S, RIV, MEL, cfg, ACC, NC, SINK):
    """小局开始：配牌入手，输出开局宝牌指示牌节点，翻开指示牌。返回错误码。"""
    for r in range(Z_ROWS):
        for c in range(37):
            Z[r, c] = 0
    for i in range(S_LEN):
        S[i] = 0
    for a in range(4):
        for j in range(RIV_MAX):
            RIV[a, j, 0] = 0
            RIV[a, j, 1] = 0
            RIV[a, j, 2] = 0
        for m in range(MEL_MAX):
            for c in range(MEL_COLS):
                MEL[a, m, c] = -1
    for c in range(37):
        if c < 34:
            if aka != 0 and (c == 4 or c == 13 or c == 22):
                Z[Z_TOT, c] = 3
            else:
                Z[Z_TOT, c] = 4
        else:
            Z[Z_TOT, c] = 1 if aka != 0 else 0
    for a in range(4):
        for j in range(13):
            t = hdr[KH_TEHAI0 + a * 13 + j]
            if t < 0 or t > 36:
                return ERR_BAD_TILE
            Z[Z_HAND + a, t] += 1
    for c in range(37):
        n = Z[Z_TOT, c]
        for a in range(4):
            n -= Z[Z_HAND + a, c]
        if n < 0:
            return ERR_KYOKU_HEADER
        Z[Z_N, c] = n
    d = hdr[KH_DORA]
    if d < 0 or d > 36:
        return ERR_BAD_TILE
    if Z[Z_N, d] <= 0:
        return ERR_KYOKU_HEADER
    S[S_WALL] = 70
    S[S_PHASE] = PH_DRAW
    S[S_EXPECT] = hdr[KH_OYA]
    S[S_LASTD_SEAT] = -1
    S[S_KANSEAT] = -1
    S[S_CUR] = -1
    S[S_URA_REF] = -1
    S[S_KYOTAKU] = hdr[KH_KYOTAKU]
    for a in range(4):
        S[S_SCORE + a] = hdr[KH_SCORE0 + a]
        S[S_DRAWN + a] = -1
    # 开局宝牌指示牌节点：配牌之后、翻开之前，未见牌共 84 枚
    total = _sum37(Z[Z_N])
    if total != 84:
        return ERR_KYOKU_HEADER
    _emit(NK_OPEN_DORA, -1, d, Z[Z_N], total, -1, 0, S, cfg, ACC, NC, SINK)
    Z[Z_N, d] -= 1
    Z[Z_IND, d] += 1
    S[S_NDORA] = 1
    return 0


@njit(cache=True)
def _classify_ryukyoku(hdr, Z, S, RIV):
    """荒牌平局与各种中途流局的分类。返回结果种类，-1 表示与状态矛盾。"""
    ph = S[S_PHASE]
    nr = S[S_NREACHACC]
    if ph == PH_ACT:
        # 摸牌后没有打牌：九种九牌（核对第一巡、手里确有九种幺九牌）
        cur = S[S_CUR]
        n = 0
        for c in range(37):
            if _YAOCHUU[c] == 1 and Z[Z_HAND + cur, c] > 0:
                n += 1
        if n >= 9 and S[S_NDISC + cur] == 0 and S[S_NMELD + cur] == 0:
            return RES_KYUUSHU
        return -1
    if ph == PH_DRAW:
        if S[S_WALL] == 0 and S[S_PENDING] == 0:
            mx = 0
            for a in range(4):
                if hdr[KH_RY_DELTA0 + a] > mx:
                    mx = hdr[KH_RY_DELTA0 + a]
            if mx >= 4000:
                return RES_NAGASHI
            return RES_EXHAUSTIVE
        nst = 0
        for a in range(4):
            if S[S_REACH + a] >= 1:
                nst += 1
        if nst == 4:
            return RES_SUUCHA
        if S[S_NKAN] >= 4:
            return RES_SUUKAIKAN
        if S[S_TOTDISC] == 4 and S[S_ANYCALL] == 0:
            t0 = RIV[0, 0, 0]
            same = t0 >= 27 and t0 <= 30
            for a in range(1, 4):
                if RIV[a, 0, 0] != t0:
                    same = False
            if same:
                return RES_SUUFON
        return RES_SANCHAHOU
    if ph == PH_RINSHAN:
        if S[S_NKAN] >= 4:
            return RES_SUUKAIKAN
    return -1


@njit(cache=True)
def replay_kyoku(ev, hdr, meld, aka, Z, S, RIV, MEL, cfg, ACC, NC, SINK, TRACE, ERR):
    """重放一个小局。ev/meld 是批量数组，hdr 是该小局的头（可写，结果写回）。
    返回错误码；ERR[0] = 出错事件的小局内下标（-1 表示出在开局或收尾），ERR[1] = 补充信息。
    cfg[CFG_STOP] >= 0 时只处理该小局内下标小于它的事件，不做收尾核对。"""
    ERR[0] = -1
    ERR[1] = 0
    hdr[KH_ABORT_PEND] = 0
    lo = int(hdr[KH_EV_LO])
    hi = int(hdr[KH_EV_HI])
    stop = int(cfg[CFG_STOP])
    stopped = False
    if stop >= 0 and lo + stop < hi:
        hi = lo + stop
        stopped = True
    level = int(cfg[CFG_CHECK])
    err = init_kyoku(hdr, aka, Z, S, RIV, MEL, cfg, ACC, NC, SINK)
    if err != 0:
        return err
    if cfg[CFG_TRACE] != 0:
        snapshot(Z, S, RIV, MEL, TRACE[0])
    if level >= 1:
        err = _conserve(Z, S, level)
        if err != 0:
            return err
    m_ptr = int(hdr[KH_MELD_LO])
    for i in range(lo, hi):
        rel = i - lo
        ERR[0] = rel
        t = int(ev[i, 0])
        a = int(ev[i, 1])
        tile = int(ev[i, 2])
        x = int(ev[i, 3])
        ph = S[S_PHASE]
        if ph == PH_END and t != EV_HORA:
            return ERR_AFTER_RESULT
        if t == EV_TSUMO:
            if a > 3 or tile > 36:
                return ERR_BAD_TILE
            rin = S[S_PENDING] == 1
            if rin:
                if ph != PH_RINSHAN or a != S[S_KANSEAT]:
                    return ERR_ORDER
            else:
                if ph != PH_DRAW or a != S[S_EXPECT]:
                    return ERR_ORDER
                if S[S_WALL] <= 0:
                    return ERR_DRAW_WALL_EMPTY
            if Z[Z_N, tile] <= 0:
                return ERR_DRAW_UNSEEN_ZERO
            total = _sum37(Z[Z_N])
            _emit(NK_RINSHAN if rin else NK_DRAW, a, tile, Z[Z_N], total, rel, 0, S, cfg, ACC, NC, SINK)
            Z[Z_N, tile] -= 1
            Z[Z_HAND + a, tile] += 1
            if rin:
                S[S_PENDING] = 0
                S[S_RINDRAW] = 1
            else:
                S[S_WALL] -= 1
                S[S_RINDRAW] = 0
            S[S_DRAWN + a] = tile
            S[S_PHASE] = PH_ACT
            S[S_CUR] = a
            S[S_LASTD_SEAT] = -1
            if _hand_sum(Z, a) != 14 - 3 * S[S_NMELD + a]:
                return ERR_HAND_SIZE
        elif t == EV_DAHAI:
            if a > 3 or tile > 36:
                return ERR_BAD_TILE
            if ph != PH_ACT or a != S[S_CUR]:
                return ERR_ORDER
            if Z[Z_HAND + a, tile] <= 0:
                return ERR_DISCARD_NOT_IN_HAND
            if x == 1 and S[S_DRAWN + a] != tile:
                return ERR_TSUMOGIRI
            rl = S[S_RLEN + a]
            if rl >= RIV_MAX:
                return ERR_RIVER_OVERFLOW
            Z[Z_HAND + a, tile] -= 1
            Z[Z_RIVER + a, tile] += 1
            RIV[a, rl, 0] = tile
            RIV[a, rl, 1] = x
            RIV[a, rl, 2] = 0
            S[S_RLEN + a] = rl + 1
            S[S_NDISC + a] += 1
            S[S_TOTDISC] += 1
            S[S_IPPATSU + a] = 0
            S[S_DRAWN + a] = -1
            S[S_RINDRAW] = 0
            S[S_LASTD_SEAT] = a
            S[S_LASTD_TILE] = tile
            S[S_LASTD_IDX] = rl
            S[S_PHASE] = PH_DRAW
            S[S_EXPECT] = (a + 1) % 4
            if _hand_sum(Z, a) != 13 - 3 * S[S_NMELD + a]:
                return ERR_HAND_SIZE
        elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
            if a > 3 or tile > 36:
                return ERR_BAD_TILE
            if m_ptr >= hdr[KH_MELD_HI]:
                return ERR_MELD_ROW
            mr = meld[m_ptr]
            m_ptr += 1
            if int(mr[0]) != t or int(mr[1]) != a or int(mr[3]) != tile or int(mr[2]) != x:
                return ERR_MELD_ROW
            if ph != PH_DRAW or S[S_LASTD_SEAT] != x or x == a or S[S_LASTD_TILE] != tile:
                return ERR_CALL_TARGET
            if t == EV_CHI and x != (a + 3) % 4:
                return ERR_CALL_TARGET
            idx = S[S_LASTD_IDX]
            if RIV[x, idx, 2] != 0:
                return ERR_CALL_TARGET
            nc = 3 if t == EV_DAIMINKAN else 2
            t0 = _t34(tile)
            if t == EV_CHI:
                c0 = int(mr[4])
                c1 = int(mr[5])
                if c0 > 36 or c1 > 36 or int(mr[6]) != 255:
                    return ERR_CALL_SHAPE
                v0 = _t34(c0)
                v1 = _t34(c1)
                lo3 = min(t0, min(v0, v1))
                hi3 = max(t0, max(v0, v1))
                mid = t0 + v0 + v1 - lo3 - hi3
                if lo3 >= 27 or hi3 - lo3 != 2 or mid != lo3 + 1 or (lo3 // 9) != (hi3 // 9):
                    return ERR_CALL_SHAPE
            else:
                for j in range(nc):
                    cj = int(mr[4 + j])
                    if cj > 36 or _t34(cj) != t0:
                        return ERR_CALL_SHAPE
                if int(mr[4 + nc]) != 255:
                    return ERR_CALL_SHAPE
            for j in range(nc):
                cj = int(mr[4 + j])
                if Z[Z_HAND + a, cj] <= 0:
                    return ERR_CALL_CONSUMED
                Z[Z_HAND + a, cj] -= 1
                Z[Z_MELD + a, cj] += 1
            Z[Z_RIVER + x, tile] -= 1
            Z[Z_MELD + a, tile] += 1
            RIV[x, idx, 2] = 1
            nm = S[S_NMELD + a]
            if nm >= MEL_MAX:
                return ERR_CALL_SHAPE
            MEL[a, nm, 0] = t
            MEL[a, nm, 1] = x
            MEL[a, nm, 2] = tile
            MEL[a, nm, 3] = int(mr[4])
            MEL[a, nm, 4] = int(mr[5])
            MEL[a, nm, 5] = int(mr[6]) if nc == 3 else -1
            S[S_NMELD + a] = nm + 1
            S[S_NOPEN + a] += 1
            S[S_ANYCALL] = 1
            S[S_LASTD_SEAT] = -1
            S[S_DRAWN + a] = -1
            for q in range(4):
                S[S_IPPATSU + q] = 0
            if t == EV_DAIMINKAN:
                if S[S_WALL] <= 0:
                    return ERR_DRAW_WALL_EMPTY
                S[S_NKAN] += 1
                S[S_WALL] -= 1
                S[S_PENDING] = 1
                S[S_KANSEAT] = a
                S[S_LASTKAN_TYPE] = t
                S[S_PHASE] = PH_RINSHAN
                if _hand_sum(Z, a) != 13 - 3 * S[S_NMELD + a]:
                    return ERR_HAND_SIZE
            else:
                S[S_PHASE] = PH_ACT
                S[S_CUR] = a
                if _hand_sum(Z, a) != 14 - 3 * S[S_NMELD + a]:
                    return ERR_HAND_SIZE
        elif t == EV_ANKAN:
            if a > 3 or tile > 36:
                return ERR_BAD_TILE
            if m_ptr >= hdr[KH_MELD_HI]:
                return ERR_MELD_ROW
            mr = meld[m_ptr]
            m_ptr += 1
            if int(mr[0]) != t or int(mr[1]) != a:
                return ERR_MELD_ROW
            if ph != PH_ACT or a != S[S_CUR]:
                return ERR_ORDER
            t0 = 0
            if int(mr[4]) <= 36:
                t0 = _t34(int(mr[4]))
            for j in range(4):
                cj = int(mr[4 + j])
                if cj > 36 or _t34(cj) != t0:
                    return ERR_ANKAN_SHAPE
            for j in range(4):
                cj = int(mr[4 + j])
                if Z[Z_HAND + a, cj] <= 0:
                    return ERR_CALL_CONSUMED
                Z[Z_HAND + a, cj] -= 1
                Z[Z_MELD + a, cj] += 1
            nm = S[S_NMELD + a]
            if nm >= MEL_MAX:
                return ERR_CALL_SHAPE
            MEL[a, nm, 0] = t
            MEL[a, nm, 1] = a
            for j in range(4):
                MEL[a, nm, 2 + j] = int(mr[4 + j])
            S[S_NMELD + a] = nm + 1
            S[S_ANYCALL] = 1
            S[S_DRAWN + a] = -1
            if S[S_WALL] <= 0:
                return ERR_DRAW_WALL_EMPTY
            S[S_NKAN] += 1
            S[S_WALL] -= 1
            S[S_PENDING] = 1
            S[S_KANSEAT] = a
            S[S_LASTKAN_TYPE] = t
            S[S_PHASE] = PH_RINSHAN
            for q in range(4):
                S[S_IPPATSU + q] = 0
            if _hand_sum(Z, a) != 13 - 3 * S[S_NMELD + a]:
                return ERR_HAND_SIZE
        elif t == EV_KAKAN:
            if a > 3 or tile > 36:
                return ERR_BAD_TILE
            if m_ptr >= hdr[KH_MELD_HI]:
                return ERR_MELD_ROW
            mr = meld[m_ptr]
            m_ptr += 1
            if int(mr[0]) != t or int(mr[1]) != a or int(mr[3]) != tile:
                return ERR_MELD_ROW
            if ph != PH_ACT or a != S[S_CUR]:
                return ERR_ORDER
            mi = -1
            for m in range(S[S_NMELD + a]):
                if MEL[a, m, 0] == EV_PON and _t34(MEL[a, m, 2]) == _t34(tile):
                    mi = m
            if mi < 0:
                return ERR_KAKAN_NO_PON
            # 原碰的三枚必须与 consumed 是同一组牌（多重集合相等）
            for j in range(3):
                cj = int(mr[4 + j])
                found = False
                for u in range(3):
                    if MEL[a, mi, 2 + u] == cj:
                        MEL[a, mi, 2 + u] = -2 - cj
                        found = True
                        break
                if not found:
                    return ERR_KAKAN_NO_PON
            for u in range(3):
                MEL[a, mi, 2 + u] = -2 - MEL[a, mi, 2 + u]
            if Z[Z_HAND + a, tile] <= 0:
                return ERR_CALL_CONSUMED
            Z[Z_HAND + a, tile] -= 1
            Z[Z_MELD + a, tile] += 1
            MEL[a, mi, 0] = t
            MEL[a, mi, 5] = tile
            S[S_ANYCALL] = 1
            S[S_DRAWN + a] = -1
            if S[S_WALL] <= 0:
                return ERR_DRAW_WALL_EMPTY
            S[S_NKAN] += 1
            S[S_WALL] -= 1
            S[S_PENDING] = 1
            S[S_KANSEAT] = a
            S[S_LASTKAN_TYPE] = t
            S[S_PHASE] = PH_RINSHAN
            for q in range(4):
                S[S_IPPATSU + q] = 0
            if _hand_sum(Z, a) != 13 - 3 * S[S_NMELD + a]:
                return ERR_HAND_SIZE
        elif t == EV_REACH:
            if a > 3:
                return ERR_BAD_TILE
            if ph != PH_ACT or a != S[S_CUR]:
                return ERR_ORDER
            if S[S_REACH + a] != 0 or S[S_NOPEN + a] != 0:
                return ERR_REACH_STATE
            S[S_REACH + a] = 1
            if S[S_NDISC + a] == 0 and S[S_ANYCALL] == 0:
                S[S_DOUBLE + a] = 1
        elif t == EV_REACH_ACCEPTED:
            if a > 3:
                return ERR_BAD_TILE
            if S[S_REACH + a] != 1:
                return ERR_REACH_STATE
            S[S_REACH + a] = 2
            S[S_REACHACC + a] = 1
            S[S_SCORE + a] -= 1000
            S[S_KYOTAKU] += 1
            S[S_IPPATSU + a] = 1
            S[S_NREACHACC] += 1
        elif t == EV_DORA:
            if tile > 36:
                return ERR_BAD_TILE
            if S[S_PENDING] != 1 or ph != PH_RINSHAN or a != S[S_KANSEAT]:
                return ERR_DORA_ORDER
            if S[S_NDORA] >= 5:
                return ERR_NDORA_OVER
            if Z[Z_N, tile] <= 0:
                return ERR_DORA_UNSEEN
            total = _sum37(Z[Z_N])
            _emit(NK_KAN_DORA, a, tile, Z[Z_N], total, rel, 0, S, cfg, ACC, NC, SINK)
            Z[Z_N, tile] -= 1
            Z[Z_IND, tile] += 1
            S[S_NDORA] += 1
        elif t == EV_HORA:
            nh = S[S_NHORA]
            if a > 3 or x > 3:
                return ERR_BAD_TILE
            if nh >= 2 or (nh == 1 and ph != PH_END):
                return ERR_HORA_STATE
            base = KH_H1 if nh == 0 else KH_H2
            if int(hdr[base + H_ACTOR]) != a or int(hdr[base + H_TARGET]) != x:
                return ERR_HORA_STATE
            if nh == 1:
                # 双响：两家都是荣和，放铳者相同，各自手牌 13 − 3×副露
                if x == a or int(hdr[KH_H1 + H_TARGET]) != x or int(hdr[KH_H1 + H_ACTOR]) == x:
                    return ERR_HORA_STATE
                if _hand_sum(Z, a) != 13 - 3 * S[S_NMELD + a]:
                    return ERR_HAND_SIZE
            elif x != a:
                if ph == PH_DRAW and S[S_LASTD_SEAT] == x:
                    pass
                elif ph == PH_RINSHAN and S[S_PENDING] == 1 and S[S_KANSEAT] == x:
                    S[S_FLAGS] |= 1
                else:
                    return ERR_HORA_STATE
                if _hand_sum(Z, a) != 13 - 3 * S[S_NMELD + a]:
                    return ERR_HAND_SIZE
            else:
                if ph != PH_ACT or S[S_CUR] != a:
                    return ERR_HORA_STATE
                if _hand_sum(Z, a) != 14 - 3 * S[S_NMELD + a]:
                    return ERR_HAND_SIZE
                if S[S_RINDRAW] == 1:
                    S[S_FLAGS] |= 2
            if S[S_WALL] == 0 and (S[S_FLAGS] & 3) == 0:
                S[S_FLAGS] |= 4
            # 里宝：列表非空时，数目必须等于已翻宝牌指示牌数；双响两个 hora 的列表必须一致，
            # 且列表只在第一个 hora 处输出节点。立直成立与里宝是否出现的对应在小局收尾时核对。
            nura = int(hdr[base + H_NURA])
            if S[S_REACH + a] == 2:
                S[S_RIICHIWIN] = 1
            if nh == 1:
                if nura != int(hdr[KH_H1 + H_NURA]):
                    return ERR_URA_MISMATCH
                for j in range(nura):
                    if hdr[KH_H1 + H_URA + j] != hdr[base + H_URA + j]:
                        return ERR_URA_MISMATCH
            elif nura > 0:
                if nura != S[S_NDORA]:
                    return ERR_URA_COUNT
                ntmp = Z[Z_N].copy()
                for j in range(nura):
                    u = int(hdr[base + H_URA + j])
                    if u > 36 or ntmp[u] <= 0:
                        return ERR_URA_COUNT
                    total = _sum37(ntmp)
                    _emit(NK_URA, a, u, ntmp, total, rel, j, S, cfg, ACC, NC, SINK)
                    ntmp[u] -= 1
                S[S_URA_DONE] = 1
            S[S_NHORA] = nh + 1
            S[S_PHASE] = PH_END
        elif t == EV_RYUKYOKU:
            # 中途流局时，宣言立直的那张舍牌引发流局的座位只有 reach、没有 reach_accepted。
            # 天凤数据里这样的座位是否付了 1000 点并不统一，由下一小局的起始点数决定（见 replay_game）。
            res = _classify_ryukyoku(hdr, Z, S, RIV)
            if res < 0:
                return ERR_RESULT_CONTEXT
            S[S_RESULT] = res
            S[S_PHASE] = PH_END
        else:
            return ERR_ORDER
        if level >= 1:
            err = _conserve(Z, S, level)
            if err != 0:
                return err
        if cfg[CFG_TRACE] != 0:
            snapshot(Z, S, RIV, MEL, TRACE[rel + 1])
    if stopped:
        # 在截断处窥视下一个事件是不是随机节点（牌值被屏蔽），输出节点记录
        if cfg[CFG_PEEK] != 0:
            t = int(ev[hi, 0])
            a = int(ev[hi, 1])
            if t == EV_TSUMO and a <= 3:
                rin = S[S_PENDING] == 1
                total = _sum37(Z[Z_N])
                _emit(NK_RINSHAN if rin else NK_DRAW, a, 255, Z[Z_N], total, hi - lo, 0, S, cfg, ACC, NC, SINK)
            elif t == EV_DORA and S[S_PENDING] == 1:
                total = _sum37(Z[Z_N])
                _emit(NK_KAN_DORA, S[S_KANSEAT], 255, Z[Z_N], total, hi - lo, 0, S, cfg, ACC, NC, SINK)
        return 0
    ERR[0] = -1
    if S[S_PHASE] != PH_END:
        return ERR_NO_RESULT
    if m_ptr != hdr[KH_MELD_HI]:
        return ERR_MELD_ROW
    nhora = S[S_NHORA]
    if (S[S_URA_DONE] == 1) != (S[S_RIICHIWIN] == 1):
        return ERR_URA_COUNT
    if nhora == 1:
        hdr[KH_RESULT] = RES_RON if hdr[KH_H1 + H_ACTOR] != hdr[KH_H1 + H_TARGET] else RES_TSUMO
    elif nhora == 2:
        hdr[KH_RESULT] = RES_DOUBLE_RON
    else:
        hdr[KH_RESULT] = S[S_RESULT]
    for a in range(4):
        if nhora > 0:
            d = hdr[KH_H1 + H_DELTA + a]
            if nhora == 2:
                d += hdr[KH_H2 + H_DELTA + a]
        else:
            d = hdr[KH_RY_DELTA0 + a]
        hdr[KH_DSUM0 + a] = d
        hdr[KH_SEND0 + a] = S[S_SCORE + a] + d
    pend = 0
    if nhora == 0:
        for a in range(4):
            if S[S_REACH + a] == 1:
                pend |= 1 << a
    hdr[KH_ABORT_PEND] = pend
    hdr[KH_NKAN] = S[S_NKAN]
    hdr[KH_NREACH] = S[S_NREACHACC]
    hdr[KH_KYOTAKU_END] = 0 if nhora > 0 else S[S_KYOTAKU]
    hdr[KH_FLAGS] = S[S_FLAGS]
    return 0


@njit(cache=True)
def replay_game(out_ev, out_meld, out_kh, k_lo, k_hi, aka, Z, S, RIV, MEL, cfg, ACC, NC, SINK,
                TRACE, ERR, gidx, ERRLOG, ERRCNT):
    """重放一个对局的全部小局，并核对小局之间的点数与供托衔接。
    返回第一个错误码；每个小局的第一个错误记进 ERRLOG（行：对局序、小局序、事件下标、错误码、补充），
    ERRCNT[错误码] 累计，ERRCNT 的最后一格是 ERRLOG 已写的行数。"""
    first = 0
    slot = ERRCNT.shape[0] - 1
    for k in range(k_lo, k_hi):
        hdr = out_kh[k]
        cfg[CFG_KYOKU] = k - k_lo
        err = replay_kyoku(out_ev, hdr, out_meld, aka, Z, S, RIV, MEL, cfg, ACC, NC, SINK, TRACE, ERR)
        evi = ERR[0]
        det = ERR[1]
        if err == 0 and cfg[CFG_STOP] < 0 and k + 1 < k_hi:
            nxt = out_kh[k + 1]
            pend = hdr[KH_ABORT_PEND] & 15
            npaid = 0
            paid = 0
            for a in range(4):
                sc = hdr[KH_SEND0 + a]
                ns = nxt[KH_SCORE0 + a]
                if sc != ns:
                    # 中途流局时，宣言立直却没有 reach_accepted 的座位：下一小局可以少 1000 点（供托 +1）
                    if ((pend >> a) & 1) == 1 and sc - 1000 == ns:
                        npaid += 1
                        paid |= 1 << a
                    else:
                        err = ERR_SCORE_CHAIN
                        det = a
                        break
            if err == 0 and hdr[KH_KYOTAKU_END] + npaid != nxt[KH_KYOTAKU]:
                err = ERR_KYOTAKU_CHAIN
                det = hdr[KH_KYOTAKU_END]
            if err == 0 and pend != 0:
                hdr[KH_ABORT_PEND] = pend | (paid << 4) | 256
            if err != 0:
                evi = -1
        hdr[KH_ERR] = err
        hdr[KH_ERR_EV] = evi
        if err != 0:
            ERRCNT[err] += 1
            n = ERRCNT[slot]
            if n < ERRLOG.shape[0]:
                ERRLOG[n, 0] = gidx
                ERRLOG[n, 1] = k - k_lo
                ERRLOG[n, 2] = evi
                ERRLOG[n, 3] = err
                ERRLOG[n, 4] = det
                ERRCNT[slot] = n + 1
            if first == 0:
                first = err
    return first
