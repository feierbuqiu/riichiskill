"""批量内核：一批对局的文本缓冲区 → 解析 → 重放 → 统计，全在 Numba 里完成。"""
from __future__ import annotations

from numba import njit

from .engine import replay_game
from .parse import parse_game

# GC 计数下标
GC_GAMES = 0
GC_OK = 1
GC_PARSE_ERR = 2
GC_ENGINE_ERR = 3
GC_EVENTS = 4
GC_KYOKU = 5
GC_MELDS = 6
GC_BYTES = 7
GC_LEN = 8

# gstat 列
GS_STATUS = 0
GS_K_LO = 1
GS_K_HI = 2
GS_E_LO = 3
GS_E_HI = 4
GS_M_LO = 5
GS_M_HI = 6
GS_AKA = 7
GS_KFIRST = 8
GS_LEN = 9


@njit(cache=True)
def process_batch(buf, offs, ngames, out_ev, out_meld, out_kh, cnt, raw_ev, raw_meld, F, pat,
                  Z, S, RIV, MEL, cfg, ACC, NC, SINK, TRACE, ERR, ERRLOG, ERRCNT, gstat, GC):
    """buf 是 uint8 缓冲区，offs[g]..offs[g+1] 是第 g 个对局的字节区间。
    解析出的紧凑数组追加在 out_*（cnt 记录已用量，调用者每批清零）。"""
    slot = ERRCNT.shape[0] - 1
    for g in range(ngames):
        e0 = cnt[0]
        m0 = cnt[1]
        k0 = cnt[2]
        err = parse_game(buf, offs[g], offs[g + 1], out_ev, out_meld, out_kh, cnt, raw_ev, raw_meld, F, pat)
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
