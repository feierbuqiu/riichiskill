"""和了时的桌面还原（Numba）：对每个有和了的小局，重放事件，取出每个和了者的手牌、副露、场况标志与已翻开的宝牌指示牌。

雀魂的数据里没有番符表、没有终局手牌，只有每个 hora 的点数变动与里宝指示牌，所以里宝的番数要由重放还原出和了者的牌、
再用固定的番符模型（mahjong 库）去算。这里只做“还原”这一步；输入是重放缓存的事件、副露明细和小局头（riichiskill.replay.consts 的编码）。

输出（每个被处理的小局一项，每项最多两个和了者）：
  o_n (m,)         和了者个数（1 或 2；三家和了的缓存只保留两个）
  o_seat/o_target (m,2)   和了者座位、放铳者座位（自摸时相同）
  o_hand (m,2,37)  和了时的门内牌（含和了牌）的 type37 计数
  o_win (m,2)      和了牌 type37
  o_meld (m,2,4,5) 副露：[种类（1 吃 2 碰 3 大明杠 4 暗杠 5 加杠）, 牌 0..3（type37，没有为 255）]；o_nmeld (m,2)
  o_flags (m,2)    位：1 立直成立 2 一发 4 两立直 8 自摸 16 岭上开花 32 抢杠 64 海底 128 河底 256 天和 512 地和 1024 人和
  o_nacc (m,)      第一个和了之前成立的立直宣言数（本局新增的供托棒）
  o_dora (m,5)、o_nd (m,)  和了时已翻开的宝牌指示牌（type37）与个数
  o_ok (m,)        门内牌张数与副露数相符（14 − 3×副露数）、没有负的计数
一发的判定：立直成立之后、自己的下一次舍牌之前没有任何人副露（吃、碰、杠）；ankan_breaks 为真时暗杠也破一发。
两立直：立直宣言时自己还没有舍过牌，且这之前全桌没有任何副露。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.replay import consts as RC

EV_TSUMO, EV_DAHAI, EV_CHI, EV_PON = RC.EV_TSUMO, RC.EV_DAHAI, RC.EV_CHI, RC.EV_PON
EV_DAIMINKAN, EV_ANKAN, EV_KAKAN = RC.EV_DAIMINKAN, RC.EV_ANKAN, RC.EV_KAKAN
EV_REACH, EV_REACH_ACCEPTED, EV_DORA, EV_HORA = RC.EV_REACH, RC.EV_REACH_ACCEPTED, RC.EV_DORA, RC.EV_HORA
KH_TEHAI0, KH_DORA, KH_EV_LO, KH_EV_HI, KH_MELD_LO, KH_FLAGS, KH_OYA = (RC.KH_TEHAI0, RC.KH_DORA, RC.KH_EV_LO, RC.KH_EV_HI,
                                                                       RC.KH_MELD_LO, RC.KH_FLAGS, RC.KH_OYA)

F_RIICHI, F_IPPATSU, F_DOUBLE, F_TSUMO, F_RINSHAN, F_CHANKAN, F_HAITEI, F_HOUTEI = 1, 2, 4, 8, 16, 32, 64, 128
F_TENHOU, F_CHIIHOU, F_RENHOU = 256, 512, 1024


@njit(cache=True)
def _t34(t):
    if t >= 34:
        return 4 + 9 * (t - 34)
    return t


@njit(cache=True)
def hora_state_kernel(ev, meld, kh, ks, ankan_breaks, o_n, o_seat, o_target, o_hand, o_win, o_meld, o_nmeld, o_flags,
                      o_dora, o_nd, o_ok, o_nacc):
    for q in range(ks.shape[0]):
        k = ks[q]
        hand = np.zeros((4, 37), np.int16)
        for p in range(4):
            for j in range(13):
                hand[p, kh[k, KH_TEHAI0 + 13 * p + j]] += 1
        dora = np.zeros(5, np.int64)
        nd = 1
        dora[0] = kh[k, KH_DORA]
        nmeld = np.zeros(4, np.int64)
        melds = np.full((4, 4, 5), 255, np.int64)          # [seat, idx, 0 = 种类, 1..4 = 牌]
        riichi = np.zeros(4, np.int64)
        ippatsu = np.zeros(4, np.int64)
        dbl = np.zeros(4, np.int64)
        ndisc = np.zeros(4, np.int64)
        anycall = False
        last_draw = np.full(4, -1, np.int64)
        rin_draw = np.zeros(4, np.int64)
        pending_kan = -1
        last_tile = -1
        mi = kh[k, KH_MELD_LO]
        flags = kh[k, KH_FLAGS]
        nh = 0
        ok = 1
        nacc = 0
        oya = kh[k, KH_OYA]
        for e in range(kh[k, KH_EV_LO], kh[k, KH_EV_HI]):
            typ = ev[e, 0]
            seat = ev[e, 1]
            tile = ev[e, 2]
            if typ == EV_TSUMO:
                hand[seat, tile] += 1
                last_draw[seat] = tile
                rin_draw[seat] = 1 if pending_kan == seat else 0
                pending_kan = -1
            elif typ == EV_DAHAI:
                hand[seat, tile] -= 1
                if hand[seat, tile] < 0:
                    ok = 0
                ndisc[seat] += 1
                last_tile = tile
                ippatsu[seat] = 0
                rin_draw[seat] = 0
                pending_kan = -1
            elif typ == EV_CHI or typ == EV_PON or typ == EV_DAIMINKAN:
                actor = meld[mi, 1]
                kind = 1 if typ == EV_CHI else (2 if typ == EV_PON else 3)
                idx = nmeld[actor]
                if idx >= 4:
                    ok = 0
                    idx = 3
                melds[actor, idx, 0] = kind
                n = 0
                for c in range(4, 8):
                    t = meld[mi, c]
                    if t != 255:
                        hand[actor, t] -= 1
                        if hand[actor, t] < 0:
                            ok = 0
                        melds[actor, idx, 1 + n] = t
                        n += 1
                if n < 4:
                    melds[actor, idx, 1 + n] = meld[mi, 3]
                nmeld[actor] = idx + 1
                mi += 1
                anycall = True
                for p in range(4):
                    ippatsu[p] = 0
                pending_kan = actor if typ == EV_DAIMINKAN else -1
            elif typ == EV_ANKAN:
                actor = meld[mi, 1]
                idx = nmeld[actor]
                if idx >= 4:
                    ok = 0
                    idx = 3
                melds[actor, idx, 0] = 4
                for c in range(4):
                    t = meld[mi, 4 + c]
                    hand[actor, t] -= 1
                    if hand[actor, t] < 0:
                        ok = 0
                    melds[actor, idx, 1 + c] = t
                nmeld[actor] = idx + 1
                mi += 1
                anycall = True
                if ankan_breaks:
                    for p in range(4):
                        ippatsu[p] = 0
                pending_kan = actor
            elif typ == EV_KAKAN:
                actor = meld[mi, 1]
                pai = meld[mi, 3]
                hand[actor, pai] -= 1
                if hand[actor, pai] < 0:
                    ok = 0
                found = 0
                for idx in range(nmeld[actor]):
                    if melds[actor, idx, 0] == 2 and _t34(melds[actor, idx, 1]) == _t34(pai):
                        melds[actor, idx, 0] = 5
                        melds[actor, idx, 4] = pai
                        found = 1
                        break
                if found == 0:
                    ok = 0
                mi += 1
                anycall = True
                for p in range(4):
                    ippatsu[p] = 0
                pending_kan = actor
                last_tile = pai
            elif typ == EV_REACH:
                if ndisc[seat] == 0 and not anycall:
                    dbl[seat] = 1
            elif typ == EV_REACH_ACCEPTED:
                riichi[seat] = 1
                ippatsu[seat] = 1
                if nh == 0:
                    nacc += 1
            elif typ == EV_DORA:
                if nd < 5:
                    dora[nd] = tile
                    nd += 1
            elif typ == EV_HORA:
                if nh < 2:
                    target = ev[e, 3]
                    tsumo = 1 if target == seat else 0
                    o_seat[q, nh] = seat
                    o_target[q, nh] = target
                    for t in range(37):
                        o_hand[q, nh, t] = hand[seat, t]
                    if tsumo == 1:
                        o_win[q, nh] = last_draw[seat]
                    else:
                        o_win[q, nh] = last_tile
                        if last_tile >= 0:
                            o_hand[q, nh, last_tile] += 1
                    fl = 0
                    if riichi[seat] == 1:
                        fl |= F_RIICHI
                        if ippatsu[seat] == 1:
                            fl |= F_IPPATSU
                        if dbl[seat] == 1:
                            fl |= F_DOUBLE
                    if tsumo == 1:
                        fl |= F_TSUMO
                        if rin_draw[seat] == 1:
                            fl |= F_RINSHAN
                        if (flags & 4) != 0:
                            fl |= F_HAITEI
                        if not anycall:
                            tot_disc = ndisc[0] + ndisc[1] + ndisc[2] + ndisc[3]
                            if seat == oya and tot_disc == 0:
                                fl |= F_TENHOU
                            elif seat != oya and ndisc[seat] == 0:
                                fl |= F_CHIIHOU
                    else:
                        if (flags & 1) != 0:
                            fl |= F_CHANKAN
                        elif (flags & 4) != 0:
                            fl |= F_HOUTEI
                        if seat != oya and ndisc[seat] == 0 and not anycall:
                            fl |= F_RENHOU
                    o_flags[q, nh] = fl
                    for idx in range(4):
                        for c in range(5):
                            o_meld[q, nh, idx, c] = melds[seat, idx, c]
                    o_nmeld[q, nh] = nmeld[seat]
                    tot = 0
                    for t in range(37):
                        tot += o_hand[q, nh, t]
                        if o_hand[q, nh, t] < 0:
                            ok = 0
                    if tot != 14 - 3 * nmeld[seat]:
                        ok = 0
                    nh += 1
        o_n[q] = nh
        o_nacc[q] = nacc
        for c in range(5):
            o_dora[q, c] = dora[c]
        o_nd[q] = nd
        o_ok[q] = ok if nh > 0 else 0


def run_hora_states(ev: np.ndarray, meld: np.ndarray, kh: np.ndarray, ks: np.ndarray, ankan_breaks: bool = True) -> dict:
    """ks：块内小局序号（int64）。返回上面列出的数组（字典）。"""
    m = len(ks)
    o = dict(
        n=np.zeros(m, np.int64), seat=np.zeros((m, 2), np.int64), target=np.zeros((m, 2), np.int64),
        hand=np.zeros((m, 2, 37), np.int16), win=np.full((m, 2), -1, np.int64), meld=np.full((m, 2, 4, 5), 255, np.int64),
        nmeld=np.zeros((m, 2), np.int64), flags=np.zeros((m, 2), np.int64), dora=np.zeros((m, 5), np.int64),
        nd=np.zeros(m, np.int64), ok=np.zeros(m, np.int64), nacc=np.zeros(m, np.int64))
    hora_state_kernel(np.ascontiguousarray(ev), np.ascontiguousarray(meld), np.ascontiguousarray(kh, dtype=np.int32),
                      np.ascontiguousarray(ks, dtype=np.int64), bool(ankan_breaks), o["n"], o["seat"], o["target"], o["hand"],
                      o["win"], o["meld"], o["nmeld"], o["flags"], o["dora"], o["nd"], o["ok"], o["nacc"])
    return o
