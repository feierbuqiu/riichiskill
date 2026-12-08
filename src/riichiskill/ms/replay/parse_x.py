"""雀魂对局的解析（Numba）：CORE-1 解析器 riichiskill.replay.parse.parse_game 的扩展版（CORE-1 的文件一个字没改，这里只调用它的 _parse_line / _finish_kyoku）。

在标准格式（格式 A）上与 parse_game 的输出逐字节相同，另外处理两件事。

1. 三家和了。雀魂三家都算和了（不流局），而小局头只给 hora 留了两个位置。三个和了家只保留两个为 hora 事件，另一家的 hora 事件不写进事件数组，
   它的点数变动并入第二个 hora 的点数变动（点数衔接核对照常做），小局头的 KH_PARSE_FLAGS 置位 4，对局的 aux[1] 计一个小局。
   tr_variant = 0：保留第一、第二家（第三家的点数变动并入第二个 hora）；
   tr_variant = 1：保留第一、第三家（第二个 hora 事件的 actor 改成第三家，让引擎也核对到第三家的手牌张数）；
   tr_variant = 2（正式处理用）：默认保留第一、第二家；只有“第一、第二家的立直都没有成立、第三家的立直成立了”时保留第一、第三家。
   原因：引擎要求“有里宝指示牌列表”与“保留下来的和了家里有立直成立的人”同时成立或同时不成立（错误码 ura_count）；
   第三家是三家里唯一立直成立的人时，保留第一、第二家会把立直家舍掉，让引擎在小局收尾时报错码 27。
2. 第二种流格式（格式 B）。庄家的配牌是 14 张（已排序），没有庄家的第一个 tsumo；hora 没有 deltas 与 ura_markers，ryukyoku 没有 deltas，
   kakan 没有 consumed，没有 dora 事件，start_game 没有 aka_flag。转换的做法（逐小局，原文本不动，在拷贝上改）：
     * 庄家 14 张里序号最大的一张（赤五记作对应的五，并列取后一张）拿出来，当作庄家的第一个 tsumo（与标准格式里 2019 年 8 月到 2023 年 5 月 23 日
       转换工具的做法一致：那段时间标准格式的庄家第一摸也是排序后的最后一张）。这张牌不是真实的摸牌，校准时单独成格。
     * hora / ryukyoku 的点数变动（deltas）：用下一小局的起始点数反推 d = 下一局点数 − 本局起始点数 + 1000 × 本局立直成立次数（hora 全放第一个 hora；
       ryukyoku 里宣言立直却没有 reach_accepted 的座位记 0，由引擎按下一局点数判断是否已付 1000）。最后一个小局没有下一局，记 0。
       所以格式 B 的点数衔接核对是恒成立的（没有 deltas，没法核对）；供托衔接、牌数、顺序等核对照常。
     * ura_markers：引擎在“立直家和了”时要求有里宝列表。格式 B 没有这个数据，对立直家和了的小局放一枚占位的里宝指示牌（第一个还有未见枚数的牌种），
       让引擎的收尾核对通过；这个占位节点是假的，格式 B 的所有校准表都不含里宝节点。
     * ankan 与 kakan 的名字在格式 B 里是对调的（抽查：B 的 kakan 事件都发生在没有碰、手里有四张的时候，B 的 ankan 事件都发生在已碰、手里剩一张的时候；
       标准格式里正好相反）。B 的 ankan（带四张 consumed）是真正的加杠：加上去的牌取四张里扣掉原碰三枚剩下的那张，原碰的三枚作 consumed；
       B 的 kakan（只有 pai）是真正的暗杠：consumed 取该座位手里这个牌种的全部枚数（暗杠必须手里有四张，含赤五），所以解析时要逐座位记手牌。
     * chi / pon / daiminkan 的 target 在格式 B 里恒等于 actor 自己（抽查 2021–2024 年的玉之间对局：全部如此，而被鸣的牌恰是上一张舍牌）；
       换成本小局里上一张舍牌的座位。
     * 格式 B 里抢杠的 hora，target 是上一张舍牌的座位（过期的值），不是开杠的座位；紧跟在开杠事件（加杠或暗杠）之后的 hora，target 换成开杠者的座位。
       其余 hora 的 target 在格式 B 里是对的（荣和是放铳者，自摸是自己）。
     * 格式 B 没有 dora 事件，开杠后翻开的杠宝牌指示牌引擎看不到（仍记在未见牌里）；杠宝牌指示牌节点、杠后的未见牌账因此与标准格式不同。
aux[0]：这个对局的流格式（0 标准，1 格式 B，-1 没读到开局）。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.replay.consts import (
    ERR_NO_END_GAME, ERR_PARSE_OVERFLOW, ERR_PARSE_STRUCT, ERR_PARSE_SYNTAX, ERR_TOO_MANY_HORA,
    EV_ANKAN, EV_CHI, EV_DAHAI, EV_DAIMINKAN, EV_DORA, EV_HORA, EV_KAKAN, EV_PON, EV_REACH,
    EV_REACH_ACCEPTED, EV_RYUKYOKU, EV_TSUMO, H_ACTOR, H_DELTA, H_NURA, H_TARGET, H_URA, KH_BAKAZE, KH_DORA,
    KH_EV_HI, KH_EV_LO, KH_H1, KH_H2, KH_HONBA, KH_KYOKU, KH_KYOTAKU, KH_MELD_HI, KH_NHORA, KH_NRYUKYOKU, KH_OYA,
    KH_PARSE_FLAGS, KH_RY_DELTA0, KH_SCORE0, KH_TEHAI0, NKH,
)
from riichiskill.replay.batch import (
    GC_BYTES, GC_ENGINE_ERR, GC_EVENTS, GC_GAMES, GC_KYOKU, GC_MELDS, GC_OK, GC_PARSE_ERR, GS_AKA, GS_E_HI, GS_E_LO,
    GS_K_HI, GS_K_LO, GS_KFIRST, GS_M_HI, GS_M_LO, GS_STATUS,
)
from riichiskill.replay.engine import replay_game
from riichiskill.replay.parse import (
    F_ACTOR, F_AKA, F_BAKAZE, F_CONS, F_DELTA, F_DORA, F_HONBA, F_KFIRST, F_KYOKU, F_KYOTAKU, F_NCONS, F_NDELTA,
    F_NSCORE, F_NTEHAI, F_NURA, F_OYA, F_PAI, F_SCORE, F_TARGET, F_TEHAI, F_TSUMOGIRI, F_TYPE, F_URA, T_END_GAME,
    T_END_KYOKU, T_START_GAME, T_START_KYOKU, _finish_kyoku, _parse_line, _tile_code, _ws,
)

SCR_LEN = 8192                       # 一行的最大字节数（开局行约 300 字节）
AUX_LEN = 8
TW_SHAPE = (2, 4, 16)

_KEY_TEHAIS = np.array(list(b'"tehais"'), dtype=np.uint8)


@njit(cache=True)
def _find(buf, p, q, pat):
    n = pat.shape[0]
    i = p
    while i + n <= q:
        if buf[i] == pat[0]:
            j = 1
            while j < n and buf[i + j] == pat[j]:
                j += 1
            if j == n:
                return i
        i += 1
    return -1


@njit(cache=True)
def _base_idx(c):
    """牌码 -> 牌种序号（赤五记作对应的五）。"""
    if c == 34:
        return 4
    if c == 35:
        return 13
    if c == 36:
        return 22
    return c


@njit(cache=True)
def _dealer14(ln, n, tw, info):
    """ln[0:n] 是一行 start_kyoku 文本的拷贝。四家的手牌数组里恰有一个是 14 张（其余 13 张）时，把该数组里序号最大的一张
    （并列取靠后的一张）连同相邻的一个逗号改成空格（原地改 ln），info[0] = 庄家座位，info[1] = 这张牌的牌码，返回座位；否则返回 -1。"""
    i = _find(ln, 0, n, _KEY_TEHAIS)
    if i < 0:
        return -1
    i = _ws(ln, i + 8, n)
    if i >= n or ln[i] != 58:
        return -1
    i = _ws(ln, i + 1, n)
    if i >= n or ln[i] != 91:
        return -1
    i += 1
    ts = tw[0]
    te = tw[1]
    cn = np.zeros(4, np.int64)
    for seat in range(4):
        i = _ws(ln, i, n)
        if i < n and ln[i] == 44:
            i = _ws(ln, i + 1, n)
        if i >= n or ln[i] != 91:
            return -1
        i += 1
        while True:
            i = _ws(ln, i, n)
            if i >= n:
                return -1
            if ln[i] == 93:
                i += 1
                break
            if ln[i] == 44:
                i += 1
                continue
            if ln[i] != 34:
                return -1
            s = i + 1
            e = s
            while e < n and ln[e] != 34 and e - s < 4:
                e += 1
            if e >= n or ln[e] != 34:
                return -1
            if cn[seat] >= 16:
                return -1
            ts[seat, cn[seat]] = i
            te[seat, cn[seat]] = e
            cn[seat] += 1
            i = e + 1
    seat14 = -1
    for seat in range(4):
        if cn[seat] == 14:
            if seat14 >= 0:
                return -1
            seat14 = seat
        elif cn[seat] != 13:
            return -1
    if seat14 < 0:
        return -1
    best = -1
    bi = -1
    for j in range(14):
        c = _tile_code(ln, ts[seat14, j] + 1, te[seat14, j])
        if c > 36:
            return -1
        b = _base_idx(c)
        if b >= bi:
            bi = b
            best = j
    c_best = _tile_code(ln, ts[seat14, best] + 1, te[seat14, best])
    s0 = ts[seat14, best]
    e0 = te[seat14, best]
    if best > 0:
        j = s0 - 1
        while j >= 0 and ln[j] != 44:
            j -= 1
        if j < 0:
            return -1
        s0 = j
    else:
        j = e0 + 1
        while j < n and ln[j] != 44:
            j += 1
        if j >= n:
            return -1
        e0 = j
    for j in range(s0, e0 + 1):
        ln[j] = 32
    info[0] = seat14
    info[1] = c_best
    return seat14


@njit(cache=True)
def detect_format(arr, scr, tw, info):
    """一个对局的文本（uint8 数组）：第一个含 "tehais" 的行里有 14 张的手牌数组就是格式 B（返回 1），否则 0。"""
    n = arr.shape[0]
    i = _find(arr, 0, n, _KEY_TEHAIS)
    if i < 0:
        return 0
    p = i
    while p > 0 and arr[p - 1] != 10:
        p -= 1
    q = i
    while q < n and arr[q] != 10:
        q += 1
    if q - p > scr.shape[0]:
        return 0
    for j in range(q - p):
        scr[j] = arr[p + j]
    if _dealer14(scr, q - p, tw, info) >= 0:
        return 1
    return 0


@njit(cache=True)
def _t34p(c):
    if c == 34:
        return 4
    if c == 35:
        return 13
    if c == 36:
        return 22
    return c


@njit(cache=True)
def _fix_deltas_b(out_ev, out_kh, k0, k1):
    """格式 B：用下一小局的起始点数反推 hora / ryukyoku 的点数变动（见模块说明）。"""
    nacc = np.zeros(4, np.int64)
    nrch = np.zeros(4, np.int64)
    for kk in range(k0, k1):
        row = out_kh[kk]
        if kk + 1 >= k1:
            continue
        nx = out_kh[kk + 1]
        for a in range(4):
            nacc[a] = 0
            nrch[a] = 0
        for i in range(row[KH_EV_LO], row[KH_EV_HI]):
            te = out_ev[i, 0]
            a = out_ev[i, 1]
            if a < 4:
                if te == EV_REACH_ACCEPTED:
                    nacc[a] += 1
                elif te == EV_REACH:
                    nrch[a] += 1
        if row[KH_NHORA] > 0:
            for a in range(4):
                row[KH_H1 + H_DELTA + a] = nx[KH_SCORE0 + a] - row[KH_SCORE0 + a] + 1000 * nacc[a]
        elif row[KH_NRYUKYOKU] > 0:
            for a in range(4):
                if nrch[a] > nacc[a]:
                    row[KH_RY_DELTA0 + a] = 0
                else:
                    row[KH_RY_DELTA0 + a] = nx[KH_SCORE0 + a] - row[KH_SCORE0 + a] + 1000 * nacc[a]


@njit(cache=True)
def parse_game_x(buf, lo, hi, out_ev, out_meld, out_kh, cnt, raw_ev, raw_meld, F, pat, scr, tw, aux, tr_variant):
    """解析 buf[lo:hi] 里的一个对局，追加到 out_*（cnt = [n_ev, n_meld, n_kyoku, aka, kyoku_first]）。返回错误码；
    出错时 cnt 的前三项调用者负责回滚。aux[0] = 流格式，aux[1] = 三家和了的小局数。"""
    p = lo
    in_game = False
    in_kyoku = False
    done = False
    n_raw = 0
    n_rawm = 0
    k = 0
    mode = -1
    k_start = cnt[2]
    nh_lines = 0
    lastd = -1
    hand = np.zeros((4, 37), np.int64)
    cons4 = np.zeros(4, np.int64)
    cntN = np.zeros(37, np.int64)
    racc = np.zeros(4, np.int64)
    info = np.zeros(2, np.int64)
    aux[0] = -1
    aux[1] = 0
    while p < hi:
        q = p
        while q < hi and buf[q] != 10:
            q += 1
        if _ws(buf, p, q) >= q:
            p = q + 1
            continue
        err = _parse_line(buf, p, q, F)
        seat14 = -1
        if err != 0 and q - p <= scr.shape[0]:
            for i in range(q - p):
                scr[i] = buf[p + i]
            seat14 = _dealer14(scr, q - p, tw, info)
            if seat14 >= 0:
                err = _parse_line(scr, 0, q - p, F)
        p = q + 1
        if err != 0:
            return err
        t = F[F_TYPE]
        if t == 0:
            return ERR_PARSE_SYNTAX
        if seat14 >= 0 and t != T_START_KYOKU:
            return ERR_PARSE_SYNTAX
        if t == T_START_GAME:
            if in_game:
                return ERR_PARSE_STRUCT
            in_game = True
            cnt[3] = F[F_AKA]
            cnt[4] = F[F_KFIRST]
            continue
        if not in_game or done:
            return ERR_PARSE_STRUCT
        if t == T_START_KYOKU:
            if in_kyoku:
                return ERR_PARSE_STRUCT
            k = cnt[2]
            if k >= out_kh.shape[0]:
                return ERR_PARSE_OVERFLOW
            if F[F_NSCORE] != 4 or F[F_NTEHAI] != 52:
                return ERR_PARSE_SYNTAX
            m = 1 if seat14 >= 0 else 0
            if mode == -1:
                mode = m
                aux[0] = m
            elif mode != m:
                return ERR_PARSE_STRUCT
            if m == 1 and seat14 != F[F_OYA]:
                return ERR_PARSE_STRUCT
            for c in range(NKH):
                out_kh[k, c] = 0
            row = out_kh[k]
            row[KH_BAKAZE] = F[F_BAKAZE]
            row[KH_KYOKU] = F[F_KYOKU]
            row[KH_HONBA] = F[F_HONBA]
            row[KH_KYOTAKU] = F[F_KYOTAKU]
            row[KH_OYA] = F[F_OYA]
            for c in range(4):
                row[KH_SCORE0 + c] = F[F_SCORE + c]
            row[KH_DORA] = F[F_DORA]
            for c in range(52):
                row[KH_TEHAI0 + c] = F[F_TEHAI + c]
            for base in (KH_H1, KH_H2):
                for c in range(5):
                    row[base + H_URA + c] = 255
            in_kyoku = True
            n_raw = 0
            n_rawm = 0
            nh_lines = 0
            lastd = -1
            for a in range(4):
                racc[a] = 0
            if m == 1:
                # 庄家 14 张里拿出的那张当作庄家的第一个 tsumo；未见牌的账（只用来挑占位的里宝指示牌）
                if n_raw >= raw_ev.shape[0]:
                    return ERR_PARSE_OVERFLOW
                raw_ev[0, 0] = EV_TSUMO
                raw_ev[0, 1] = F[F_OYA]
                raw_ev[0, 2] = info[1]
                raw_ev[0, 3] = 0
                n_raw = 1
                aka = cnt[3]
                for c in range(37):
                    if c < 34:
                        cntN[c] = 3 if (aka != 0 and (c == 4 or c == 13 or c == 22)) else 4
                    else:
                        cntN[c] = 1 if aka != 0 else 0
                for j in range(52):
                    c = F[F_TEHAI + j]
                    if c >= 0 and c <= 36:
                        cntN[c] -= 1
                c = info[1]
                if c <= 36:
                    cntN[c] -= 1
                c = F[F_DORA]
                if c >= 0 and c <= 36:
                    cntN[c] -= 1
                for a2 in range(4):
                    for c in range(37):
                        hand[a2, c] = 0
                for j in range(52):
                    c = F[F_TEHAI + j]
                    if c >= 0 and c <= 36:
                        hand[j // 13, c] += 1
                c = info[1]
                if c <= 36:
                    hand[seat14, c] += 1
            continue
        if not in_kyoku:
            if t == T_END_GAME:
                done = True
                continue
            return ERR_PARSE_STRUCT
        row = out_kh[k]
        if t == T_END_KYOKU:
            if mode == 1 and row[KH_NHORA] > 0:
                anyr = False
                for hh in range(row[KH_NHORA]):
                    base = KH_H1 if hh == 0 else KH_H2
                    ha = row[base + H_ACTOR]
                    if ha >= 0 and ha < 4 and racc[ha] != 0:
                        anyr = True
                if anyr:
                    u = 255
                    for c in range(37):
                        if cntN[c] > 0:
                            u = c
                            break
                    for hh in range(row[KH_NHORA]):
                        base = KH_H1 if hh == 0 else KH_H2
                        row[base + H_NURA] = 1
                        row[base + H_URA] = u
            err = _finish_kyoku(raw_ev, n_raw, raw_meld, n_rawm, row, out_ev, out_meld, cnt, pat)
            if err != 0:
                return err
            cnt[2] = k + 1
            in_kyoku = False
            continue
        if t == T_END_GAME:
            return ERR_PARSE_STRUCT
        if n_raw >= raw_ev.shape[0]:
            return ERR_PARSE_OVERFLOW
        a = F[F_ACTOR]
        if t == EV_TSUMO:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_PAI]
            raw_ev[n_raw, 3] = 0
            if mode == 1:
                c = F[F_PAI]
                if c >= 0 and c <= 36:
                    cntN[c] -= 1
                    if a >= 0 and a < 4:
                        hand[a, c] += 1
        elif t == EV_DAHAI:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_PAI]
            raw_ev[n_raw, 3] = F[F_TSUMOGIRI]
            lastd = a
            if mode == 1 and a >= 0 and a < 4 and F[F_PAI] <= 36:
                hand[a, F[F_PAI]] -= 1
        elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
            if n_rawm >= raw_meld.shape[0]:
                return ERR_PARSE_OVERFLOW
            nc = F[F_NCONS]
            tg = F[F_TARGET]
            if mode == 1 and tg == a and lastd >= 0:
                tg = lastd
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_PAI]
            raw_ev[n_raw, 3] = tg
            raw_meld[n_rawm, 0] = t
            raw_meld[n_rawm, 1] = a
            raw_meld[n_rawm, 2] = tg
            raw_meld[n_rawm, 3] = F[F_PAI]
            for c in range(4):
                raw_meld[n_rawm, 4 + c] = F[F_CONS + c] if c < nc else 255
            n_rawm += 1
            if mode == 1 and a >= 0 and a < 4:
                for c in range(nc):
                    if F[F_CONS + c] <= 36:
                        hand[a, F[F_CONS + c]] -= 1
        elif t == EV_ANKAN or t == EV_KAKAN:
            if n_rawm >= raw_meld.shape[0]:
                return ERR_PARSE_OVERFLOW
            nc = F[F_NCONS]
            if mode == 1:
                # 格式 B：ankan 与 kakan 的名字对调。B 的 ankan 是真正的加杠，B 的 kakan 是真正的暗杠
                if t == EV_ANKAN:
                    pj = -1
                    if nc == 4 and F[F_CONS] <= 36:
                        for j in range(n_rawm - 1, -1, -1):
                            if raw_meld[j, 0] == EV_PON and raw_meld[j, 1] == a and raw_meld[j, 3] <= 36 \
                                    and _t34p(raw_meld[j, 3]) == _t34p(F[F_CONS]):
                                pj = j
                                break
                    added = 255
                    q0 = 255
                    q1 = 255
                    q2 = 255
                    if pj >= 0:
                        q0 = raw_meld[pj, 3]
                        q1 = raw_meld[pj, 4]
                        q2 = raw_meld[pj, 5]
                        u0 = False
                        u1 = False
                        u2 = False
                        nleft = 0
                        for c in range(4):
                            tc = F[F_CONS + c]
                            if (not u0) and tc == q0:
                                u0 = True
                            elif (not u1) and tc == q1:
                                u1 = True
                            elif (not u2) and tc == q2:
                                u2 = True
                            else:
                                added = tc
                                nleft += 1
                        if nleft != 1:
                            added = 255
                    raw_ev[n_raw, 0] = EV_KAKAN
                    raw_ev[n_raw, 1] = a
                    raw_ev[n_raw, 2] = added
                    raw_ev[n_raw, 3] = 0
                    raw_meld[n_rawm, 0] = EV_KAKAN
                    raw_meld[n_rawm, 1] = a
                    raw_meld[n_rawm, 2] = a
                    raw_meld[n_rawm, 3] = added
                    raw_meld[n_rawm, 4] = q0
                    raw_meld[n_rawm, 5] = q1
                    raw_meld[n_rawm, 6] = q2
                    raw_meld[n_rawm, 7] = 255
                    if added <= 36 and a >= 0 and a < 4:
                        hand[a, added] -= 1
                else:
                    for c in range(4):
                        cons4[c] = 255
                    b = _t34p(F[F_PAI]) if F[F_PAI] <= 36 else 255
                    if b <= 33 and a >= 0 and a < 4:
                        kk = 0
                        for u in range(hand[a, b]):
                            if kk < 4:
                                cons4[kk] = b
                                kk += 1
                        if b == 4 or b == 13 or b == 22:
                            ai = 34 if b == 4 else (35 if b == 13 else 36)
                            for u in range(hand[a, ai]):
                                if kk < 4:
                                    cons4[kk] = ai
                                    kk += 1
                        for c in range(4):
                            if cons4[c] <= 36:
                                hand[a, cons4[c]] -= 1
                    raw_ev[n_raw, 0] = EV_ANKAN
                    raw_ev[n_raw, 1] = a
                    raw_ev[n_raw, 2] = cons4[0]
                    raw_ev[n_raw, 3] = 0
                    raw_meld[n_rawm, 0] = EV_ANKAN
                    raw_meld[n_rawm, 1] = a
                    raw_meld[n_rawm, 2] = a
                    raw_meld[n_rawm, 3] = 255
                    for c in range(4):
                        raw_meld[n_rawm, 4 + c] = cons4[c]
                n_rawm += 1
            else:
                raw_ev[n_raw, 0] = t
                raw_ev[n_raw, 1] = a
                raw_ev[n_raw, 2] = F[F_CONS] if t == EV_ANKAN else F[F_PAI]
                raw_ev[n_raw, 3] = 0
                raw_meld[n_rawm, 0] = t
                raw_meld[n_rawm, 1] = a
                raw_meld[n_rawm, 2] = a
                raw_meld[n_rawm, 3] = F[F_PAI] if t == EV_KAKAN else 255
                for c in range(4):
                    raw_meld[n_rawm, 4 + c] = F[F_CONS + c] if c < nc else 255
                n_rawm += 1
        elif t == EV_REACH or t == EV_REACH_ACCEPTED:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = 255
            raw_ev[n_raw, 3] = 0
            if t == EV_REACH_ACCEPTED and a >= 0 and a < 4:
                racc[a] = 1
        elif t == EV_DORA:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = 255
            raw_ev[n_raw, 2] = F[F_DORA]
            raw_ev[n_raw, 3] = 0
        elif t == EV_HORA:
            nd = F[F_NDELTA]
            if mode == 1:
                if nd != 0 and nd != 4:
                    return ERR_PARSE_SYNTAX
            elif nd != 4:
                return ERR_PARSE_SYNTAX
            if nh_lines >= 3:
                return ERR_TOO_MANY_HORA
            if nh_lines == 2:
                # 三家和了：第三个 hora 的点数变动并入第二个 hora，第三个 hora 不进事件数组
                swap3 = tr_variant == 1
                if tr_variant == 2:
                    w1 = row[KH_H1 + H_ACTOR]
                    w2 = row[KH_H2 + H_ACTOR]
                    if w1 >= 0 and w1 < 4 and w2 >= 0 and w2 < 4 and a >= 0 and a < 4:
                        if racc[w1] == 0 and racc[w2] == 0 and racc[a] != 0:
                            swap3 = True
                if swap3:
                    j = n_raw - 1
                    while j >= 0 and raw_ev[j, 0] != EV_HORA:
                        j -= 1
                    if j < 0:
                        return ERR_PARSE_STRUCT
                    raw_ev[j, 1] = a
                    row[KH_H2 + H_ACTOR] = a
                if nd == 4:
                    for c in range(4):
                        row[KH_H2 + H_DELTA + c] += F[F_DELTA + c]
                row[KH_PARSE_FLAGS] |= 4
                nh_lines = 3
                aux[1] += 1
                continue
            htg = F[F_TARGET]
            if mode == 1:
                j = n_raw - 1
                while j >= 0 and raw_ev[j, 0] == EV_HORA:
                    j -= 1
                if j >= 0 and (raw_ev[j, 0] == EV_KAKAN or raw_ev[j, 0] == EV_ANKAN):
                    htg = raw_ev[j, 1]
            base = KH_H1 if nh_lines == 0 else KH_H2
            row[base + H_ACTOR] = a
            row[base + H_TARGET] = htg
            for c in range(4):
                row[base + H_DELTA + c] = F[F_DELTA + c] if nd == 4 else 0
            row[base + H_NURA] = F[F_NURA]
            for c in range(5):
                row[base + H_URA + c] = F[F_URA + c] if c < F[F_NURA] else 255
            nh_lines += 1
            row[KH_NHORA] = nh_lines
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = 255
            raw_ev[n_raw, 3] = htg
        elif t == EV_RYUKYOKU:
            nd = F[F_NDELTA]
            if mode == 1:
                if nd != 0 and nd != 4:
                    return ERR_PARSE_SYNTAX
            elif nd != 4:
                return ERR_PARSE_SYNTAX
            for c in range(4):
                row[KH_RY_DELTA0 + c] = F[F_DELTA + c] if nd == 4 else 0
            row[KH_NRYUKYOKU] += 1
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = 255
            raw_ev[n_raw, 2] = 255
            raw_ev[n_raw, 3] = 0
        else:
            return ERR_PARSE_STRUCT
        n_raw += 1
    if in_kyoku:
        return ERR_PARSE_STRUCT
    if not in_game or not done:
        return ERR_NO_END_GAME
    if mode == 1:
        _fix_deltas_b(out_ev, out_kh, k_start, cnt[2])
    return 0


@njit(cache=True)
def process_batch_x(buf, offs, ngames, out_ev, out_meld, out_kh, cnt, raw_ev, raw_meld, F, pat,
                    Z, S, RIV, MEL, cfg, ACC, NC, SINK, TRACE, ERR, ERRLOG, ERRCNT, gstat, GC,
                    scr, tw, aux, gaux, tr_variant):
    """riichiskill.replay.batch.process_batch 的对应版本（只把 parse_game 换成 parse_game_x）。
    gaux[g, 0] = 流格式，gaux[g, 1] = 三家和了的小局数。"""
    slot = ERRCNT.shape[0] - 1
    for g in range(ngames):
        e0 = cnt[0]
        m0 = cnt[1]
        k0 = cnt[2]
        err = parse_game_x(buf, offs[g], offs[g + 1], out_ev, out_meld, out_kh, cnt, raw_ev, raw_meld, F, pat,
                           scr, tw, aux, tr_variant)
        gaux[g, 0] = aux[0]
        gaux[g, 1] = aux[1]
        GC[GC_GAMES] += 1
        GC[GC_BYTES] += offs[g + 1] - offs[g]
        if err != 0:
            cnt[0] = e0
            cnt[1] = m0
            cnt[2] = k0
            gstat[g, GS_STATUS] = err
            gstat[g, GS_K_LO] = k0
            gstat[g, GS_K_HI] = k0
            gstat[g, GS_E_LO] = e0
            gstat[g, GS_E_HI] = e0
            gstat[g, GS_M_LO] = m0
            gstat[g, GS_M_HI] = m0
            ERRCNT[err] += 1
            n = ERRCNT[slot]
            if n < ERRLOG.shape[0]:
                ERRLOG[n, 0] = g
                ERRLOG[n, 1] = -1
                ERRLOG[n, 2] = -1
                ERRLOG[n, 3] = err
                ERRLOG[n, 4] = 0
                ERRCNT[slot] = n + 1
            GC[GC_PARSE_ERR] += 1
            continue
        k1 = cnt[2]
        aka = cnt[3]
        st = replay_game(out_ev, out_meld, out_kh, k0, k1, aka, Z, S, RIV, MEL, cfg, ACC, NC, SINK,
                         TRACE, ERR, g, ERRLOG, ERRCNT)
        gstat[g, GS_STATUS] = st
        gstat[g, GS_K_LO] = k0
        gstat[g, GS_K_HI] = k1
        gstat[g, GS_E_LO] = e0
        gstat[g, GS_E_HI] = cnt[0]
        gstat[g, GS_M_LO] = m0
        gstat[g, GS_M_HI] = cnt[1]
        gstat[g, GS_AKA] = aka
        gstat[g, GS_KFIRST] = cnt[4]
        if st == 0:
            GC[GC_OK] += 1
        else:
            GC[GC_ENGINE_ERR] += 1
        GC[GC_EVENTS] += cnt[0] - e0
        GC[GC_KYOKU] += k1 - k0
        GC[GC_MELDS] += cnt[1] - m0


def new_aux():
    """解析扩展版用的小数组：(scr, tw, aux, info)。"""
    return (np.zeros(SCR_LEN, np.uint8), np.zeros(TW_SHAPE, np.int64), np.zeros(AUX_LEN, np.int64), np.zeros(2, np.int64))
