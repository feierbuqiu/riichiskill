"""天凤缓存（~/riichiskill/replay/，只读）上的同一套细分层累计，作为雀魂结果的对照。

做法与 fine.run_fine 相同，只是对局来自天凤的重放缓存（紧凑数组，已经解析过），不再解析 JSON：
把一批对局的事件、副露、小局头从缓存里复制出来（小局头里的区间减去批的起点），用引擎的 replay_game（原件，一字未改）逐局重放，
节点表（SINK）交给 fine.agg_batch 累计；天凤的庄家第一张摸牌是真实摸牌，时期一律记为 1。
缓存不被修改（只读打开，复制出来的数组才会被引擎写）。
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from riichiskill.replay import consts as C
from riichiskill.replay.api import Workspace
from riichiskill.replay.cache import YearCache
from riichiskill.replay.engine import replay_game

from . import fine as FN

EV_CAP = 1_500_000
KYOKU_CAP = 20_000
MAX_GAMES = 4096


@njit(cache=True)
def replay_cached(out_ev, out_meld, out_kh, g_klo, g_khi, g_aka, ng, Z, S, RIV, MEL, cfg, ACC, NC, SINK, TRACE, ERR,
                  ERRLOG, ERRCNT, status):
    for g in range(ng):
        status[g] = replay_game(out_ev, out_meld, out_kh, g_klo[g], g_khi[g], g_aka[g], Z, S, RIV, MEL, cfg, ACC, NC, SINK,
                                TRACE, ERR, g, ERRLOG, ERRCNT)


def run_year(year: int, cache_root: str | None = None, limit_games: int | None = None, progress=None) -> dict:
    yc = YearCache(year, cache_root)
    g = yc.g
    n_games = yc.n_games if limit_games is None else min(yc.n_games, limit_games)
    glo = np.asarray(g["kyoku_lo"], np.int64)
    ghi = np.asarray(g["kyoku_hi"], np.int64)
    elo = np.asarray(g["ev_lo"], np.int64)
    ehi = np.asarray(g["ev_hi"], np.int64)
    mlo = np.asarray(g["meld_lo"], np.int64)
    mhi = np.asarray(g["meld_hi"], np.int64)
    gaka = np.asarray(g["aka"], np.int64)
    gids = yc.game_ids
    cap = EV_CAP + 8 * KYOKU_CAP + 64
    ws = Workspace(max_events=1, max_meld=1, max_kyoku=1, sink_cap=cap, errlog_cap=8192)
    ws.cfg[:] = 0
    ws.cfg[C.CFG_CHECK] = 2
    ws.cfg[C.CFG_ACC] = 1
    ws.cfg[C.CFG_STOP] = -1
    ws.cfg[C.CFG_SINK] = 1
    ws.cfg[C.CFG_SINK_CAP] = cap
    acc = FN.new_acc()
    status = np.zeros(MAX_GAMES, np.int64)
    t_start = time.perf_counter()
    t_kernel = 0.0
    n_err_games = 0
    nodes = 0
    nkyoku = 0
    g0 = 0
    while g0 < n_games:
        g1 = g0 + 1
        while g1 < n_games and g1 - g0 < MAX_GAMES and ehi[g1] - elo[g0] <= EV_CAP and ghi[g1] - glo[g0] <= KYOKU_CAP:
            g1 += 1
        e0, e1, m0, m1, k0, k1 = int(elo[g0]), int(ehi[g1 - 1]), int(mlo[g0]), int(mhi[g1 - 1]), int(glo[g0]), int(ghi[g1 - 1])
        out_ev = np.array(yc.events[e0:e1])
        out_meld = np.array(yc.melds[m0:m1]) if m1 > m0 else np.zeros((1, 8), np.uint8)
        kh = yc.kyoku_headers(k0, k1).copy()
        kh[:, C.KH_EV_LO] -= e0
        kh[:, C.KH_EV_HI] -= e0
        kh[:, C.KH_MELD_LO] -= m0
        kh[:, C.KH_MELD_HI] -= m0
        g_klo = (glo[g0:g1] - k0).copy()
        g_khi = (ghi[g0:g1] - k0).copy()
        ng = g1 - g0
        ws.cfg[C.CFG_SINK_N] = 0
        ws.reset_errors()
        t0 = time.perf_counter()
        replay_cached(out_ev, out_meld, kh, g_klo, g_khi, gaka[g0:g1].copy(), ng, ws.Z, ws.S, ws.RIV, ws.MEL, ws.cfg, ws.ACC,
                      ws.NC, ws.SINK, ws.TRACE, ws.ERR, ws.ERRLOG, ws.ERRCNT, status)
        t_kernel += time.perf_counter() - t0
        nn = int(ws.cfg[C.CFG_SINK_N])
        if nn > cap:
            raise RuntimeError("节点表容量不够")
        n_err_games += int((status[:ng] != 0).sum())
        nk = k1 - k0
        per = g_khi - g_klo
        oya = kh[:, C.KH_OYA].astype(np.int64)
        evlo = kh[:, C.KH_EV_LO].astype(np.int64)
        kidx = np.arange(nk, dtype=np.int64) - np.repeat(g_klo, per)
        mo = np.array([int(gids[i][4:6]) for i in range(g0, g1)], np.int64)
        dd = np.array([int(gids[i][6:8]) for i in range(g0, g1)], np.int64)
        month = np.repeat(mo - 1, per)
        day = np.repeat((mo - 1) * 31 + (dd - 1), per)
        kaka = np.repeat((gaka[g0:g1] != 0).astype(np.int64), per)
        kera = np.ones(nk, np.int64)
        FN.agg_batch(ws.SINK, nn, oya, day, kidx, evlo, kera, out_ev[:, 0].copy(), out_ev[:, 2].copy(), FN.GM, FN.IDX, acc["all"],
                     acc["grp"], acc["day"], acc["gday"], acc["dday"], acc["gdday"], acc["open"], acc["open_corr"],
                     acc["open_corr_grp"], acc["kan"], acc["kgrp"], acc["stats"])
        FN.agg_hands(kh, month, kaka, FN.GM, FN.IDX, acc["hand_cnt"], acc["hand_grp"], acc["n_kyoku_month"],
                     acc["n_kyoku_aka"], acc["stats"])
        acc["n_kyoku_era"][1] += nk
        acc["n_game_era"][1] += ng
        nodes += nn
        nkyoku += nk
        if progress is not None and (g0 // MAX_GAMES) % 10 == 0:
            progress(f"天凤 {year}: 细分层已处理 {g1} / {n_games} 个对局，{time.perf_counter() - t_start:.0f} 秒")
        g0 = g1
    return dict(room="tenhou", year=year, acc=acc, engine_acc=ws.ACC.copy(), engine_nc=ws.NC.copy(), games=n_games,
                kyoku=nkyoku, nodes=nodes, kyoku_without_open_row=nkyoku - int(acc["stats"][FN.ST_OPEN_ROWS]),
                engine_error_games=n_err_games, t_total=time.perf_counter() - t_start, t_kernel=t_kernel,
                t_agg=time.perf_counter() - t_start - t_kernel)
