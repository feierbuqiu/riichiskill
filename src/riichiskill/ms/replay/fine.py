"""摸牌均匀性校准的细分层（MS-2 第四步“分 bin 要细”与“杠宝牌指示牌两种放法”的部分）。

CORE-1 的 225 个格子是引擎内置的累计（ACC）。这里用引擎的节点表（SINK：每个随机节点一行，含节点类别、座位、牌、未见牌总数、
巡目、摸牌者状态、他家立直数、小局序号、事件下标、以及未见牌各牌种的枚数）重新累计，分得更细：

  all  [类别, 精确巡目(0..24，24 表示 24 及以上), 与庄家的相对座位(0 庄 1 下家 2 对家 3 上家, 4 无座位), 摸牌者状态, 他家立直数,
        统计量(O, E, V), 牌(37)]                         —— 引擎原顺序（与 CORE-1 一致）
  grp  同样的下标，最后一维换成牌的分组（字牌、风牌、三元牌、万、筒、索、一九牌、赤五、牌序号趋势），统计量同样是 (O, E, V)
  day  [日, 巡目段(1, 2, 3, 4–6, 7–9, 10+), 统计量, 牌]     只含普通摸牌、门清未立直、没有他家立直的节点（偏差集中的地方）
  gday 同上，最后一维是分组
  open [日, 统计量, 牌]                                      开局宝牌指示牌节点
  hand_cnt [赤牌标志, 与庄家的相对座位, 牌]                    开局配牌（13 枚）里各牌种的张数
  hand_grp [月, 与庄家的相对座位, 分组, (手数, 和, 平方和)]    开局配牌里各分组的张数的矩
  kan  [放法(0 引擎原顺序 / 1 岭上牌之后), 杠种, 岭上牌或杠宝牌, 自己巡目段, 摸牌者状态, 他家立直数, 统计量, 牌]   与 kgrp（分组）
       只含岭上牌节点与杠宝牌指示牌节点，按杠种拆开；用来给出“杠宝牌指示牌放在岭上牌之后”的校准结果。

统计量与 CORE-1 一致：O = 实际摸到该牌的节点数，E = Σ p，V = Σ p(1−p)，p = 该节点未见牌里该牌种的枚数 / 未见牌总数。
分组的统计量是同一个节点上的组合量：O = 摸到的牌属于该组（0 或 1），E = P_g = 该组各牌种的 p 之和，V = P_g(1−P_g)。
“牌序号趋势”：把牌按 万 1–9、筒 1–9、索 1–9、东南西北白发中 排成 0–33（赤五记作对应的五），O = 摸到的牌的序号，
E = Σ p·序号，V = Σ p·序号² − E²；它对“越靠后的牌摸到越多”这一类偏差最灵敏。

杠宝牌指示牌的两种放法。引擎（解析器）把每个杠的杠宝牌指示牌挪到开杠事件的紧后面，于是大明杠、加杠的杠宝牌节点排在岭上牌节点之前；
而牌谱里它们翻开在岭上牌之后（暗杠立即翻，顺序不变）。节点表里这样的一对连续两行（杠宝牌 I，岭上牌 R，同座位、事件下标相邻）：
  引擎原顺序：先 I：未见牌向量 N0；再 R：未见牌向量 N0 − e_I；
  岭上牌之后：先 R：未见牌向量 N0；再 I：未见牌向量 N0 − e_R（总数少 1）。
两个节点的分类（自己巡目段、状态、他家立直数）取原来各自那一行的分类。暗杠的一对两种放法相同。
节点表按小局排列：每个小局第一个节点是开局宝牌指示牌（引擎在配牌入手后立刻输出），用它来划分小局，
再用小局在对局里的序号对上庄家与日期；对不上的个数记在 stats 里（正常为 0）。
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from riichiskill.replay import consts as C
from riichiskill.replay.batch import GC_LEN, GS_AKA, GS_K_HI, GS_K_LO, GS_LEN
from riichiskill.replay.consts import EV_ANKAN, EV_DAIMINKAN, EV_KAKAN, KH_EV_LO, KH_OYA, KH_TEHAI0
from riichiskill.replay.consts import ND_COLS, ND_EV, ND_KIND, ND_KYOKU, ND_N0, ND_NREACH, ND_PSTATE, ND_SEAT, ND_TILE
from riichiskill.replay.consts import ND_TOTAL, ND_TURN, NK_DRAW, NK_KAN_DORA, NK_OPEN_DORA, NK_RINSHAN

from . import common as CM
from . import parse_x as X

NT = 25                    # 精确巡目 0..24（24 表示 24 及以上；0 表示没有巡目的节点）
NDAY = 372                 # 日序号 = (月-1)*31 + (日-1)
NTB = 6                    # 巡目段：1, 2, 3, 4–6, 7–9, 10+
GROUPS = ("honor", "wind", "dragon", "man", "pin", "sou", "terminal", "aka", "index_trend")
NGI = 8                    # 指示型分组个数（最后一个是牌序号趋势）
NG = NGI + 1
TB_NAMES = ("1", "2", "3", "4-6", "7-9", "10+")
KAN_TYPES = ("daiminkan", "ankan", "kakan", "rinshan_without_kan_dora_before_it", "kan_dora_without_rinshan_after_it",
             "pair_after_unexpected_event")
NKT = len(KAN_TYPES)
ST_BAD, ST_OPEN_ROWS, ST_SKIP_TILE, ST_PAIR_MISMATCH, ST_PAIRS, ST_KD_ALONE, ST_R_ALONE = 0, 1, 2, 3, 4, 5, 6
NSTATS = 8


def group_tables() -> tuple[np.ndarray, np.ndarray]:
    """分组的成员表 GM[NGI, 37] 与牌序号 IDX[37]。"""
    gm = np.zeros((NGI, 37), np.uint8)
    gm[0, 27:34] = 1                       # 字牌
    gm[1, 27:31] = 1                       # 风牌
    gm[2, 31:34] = 1                       # 三元牌
    gm[3, 0:9] = 1
    gm[3, 34] = 1                          # 万（含赤五万）
    gm[4, 9:18] = 1
    gm[4, 35] = 1                          # 筒
    gm[5, 18:27] = 1
    gm[5, 36] = 1                          # 索
    for t in (0, 8, 9, 17, 18, 26):
        gm[6, t] = 1                       # 一九牌（数牌的 1、9）
    gm[7, 34:37] = 1                       # 赤五
    idx = np.arange(37, dtype=np.int64)
    idx[34], idx[35], idx[36] = 4, 13, 22
    return gm, idx


GM, IDX = group_tables()


ERA_NAMES = ("designated_first_draw_games", "real_first_draw_games")


def new_acc() -> dict:
    return dict(
        all=np.zeros((2, 5, NT, 5, 3, 3, 3, 37), np.float64),     # [时期, 类别, 巡目, 相对座位, 状态, 他家立直数, 统计量, 牌]
        grp=np.zeros((2, 5, NT, 5, 3, 3, 3, NG), np.float64),
        day=np.zeros((NDAY, NTB, 3, 37), np.float64),             # 门清未立直、无他家立直的摸牌，不含庄家的第一张摸牌
        gday=np.zeros((NDAY, NTB, 3, NG), np.float64),
        dday=np.zeros((NDAY, 3, 37), np.float64),                 # 庄家的第一张摸牌（巡目 1、庄家）
        gdday=np.zeros((NDAY, 3, NG), np.float64),
        open=np.zeros((NDAY, 3, 37), np.float64),
        open_corr=np.zeros((2, 3, 37), np.float64),               # 开局宝牌指示牌，指定牌时期的小局里未见牌去掉庄家那枚指定的牌后重新算的 O、E、V：[时期, 统计量, 牌]
        open_corr_grp=np.zeros((2, 3, NG), np.float64),
        hand_cnt=np.zeros((2, 4, 37), np.int64),
        hand_grp=np.zeros((12, 4, NG, 3), np.float64),
        n_kyoku_month=np.zeros(12, np.int64),
        n_kyoku_aka=np.zeros(2, np.int64),
        n_kyoku_era=np.zeros(2, np.int64),
        n_game_era=np.zeros(2, np.int64),
        kan=np.zeros((2, NKT, 2, 5, 3, 3, 3, 37), np.float64),
        kgrp=np.zeros((2, NKT, 2, 5, 3, 3, 3, NG), np.float64),
        stats=np.zeros(NSTATS, np.int64),
    )


@njit(cache=True)
def _tb(turn):
    if turn <= 3:
        return turn - 1
    if turn <= 6:
        return 3
    if turn <= 9:
        return 4
    return 5


@njit(cache=True)
def _seg(turn):
    if turn <= 3:
        return 0
    if turn <= 6:
        return 1
    if turn <= 9:
        return 2
    if turn <= 12:
        return 3
    return 4


@njit(cache=True)
def _prep(vv, total, tile, gm, idx, p, go, ge, gv):
    """一个节点的 p 向量与各分组的 (O, E, V)。vv 是未见牌各牌种的枚数。"""
    inv = 1.0 / total
    m1 = 0.0
    m2 = 0.0
    for c in range(37):
        pc = vv[c] * inv
        p[c] = pc
        m1 += pc * idx[c]
        m2 += pc * idx[c] * idx[c]
    for g in range(NGI):
        s = 0.0
        for c in range(37):
            if gm[g, c] != 0:
                s += p[c]
        go[g] = 1.0 if gm[g, tile] != 0 else 0.0
        ge[g] = s
        gv[g] = s * (1.0 - s)
    go[NGI] = idx[tile]
    ge[NGI] = m1
    gv[NGI] = m2 - m1 * m1


@njit(cache=True)
def _add_kan(kan, kgrp, var, kt, k01, seg, pst, nr, tile, p, go, ge, gv):
    kan[var, kt, k01, seg, pst, nr, 0, tile] += 1.0
    for c in range(37):
        kan[var, kt, k01, seg, pst, nr, 1, c] += p[c]
        kan[var, kt, k01, seg, pst, nr, 2, c] += p[c] * (1.0 - p[c])
    for g in range(NG):
        kgrp[var, kt, k01, seg, pst, nr, 0, g] += go[g]
        kgrp[var, kt, k01, seg, pst, nr, 1, g] += ge[g]
        kgrp[var, kt, k01, seg, pst, nr, 2, g] += gv[g]


@njit(cache=True)
def agg_batch(sink, n, kyoku_oya, kyoku_day, kyoku_idx, kyoku_ev_lo, kyoku_era, ev_type, ev_tile, gm, idx, acc_all, acc_grp,
              acc_day, acc_gday, acc_dday, acc_gdday, acc_open, acc_open_corr, acc_open_corr_grp, kan, kgrp, st):
    """把一批的节点表累计进各张表。kyoku_* 是批内（进了缓存的）每个小局的庄家、日序号、在对局里的序号、事件起点、时期
    （0 = 庄家的第一张摸牌是牌谱转换时指定的牌，1 = 真实摸牌）；ev_type、ev_tile 是批内事件的类型列与牌列。
    开局宝牌指示牌节点另算一份“校正”的累计：指定牌时期的小局里，庄家那枚指定的牌其实在庄家手里，不在牌山里，
    所以宝牌指示牌的未见牌要去掉它（总数减 1）；真实摸牌时期不校正。"""
    nk = kyoku_oya.shape[0]
    kg = -1
    p = np.empty(37)
    go = np.empty(NG)
    ge = np.empty(NG)
    gv = np.empty(NG)
    p2 = np.empty(37)
    go2 = np.empty(NG)
    ge2 = np.empty(NG)
    gv2 = np.empty(NG)
    vv = np.empty(37, np.int64)
    v2 = np.empty(37, np.int64)
    skip_r = -1
    for r in range(n):
        kind = np.int64(sink[r, ND_KIND])
        if kind == NK_OPEN_DORA:
            j = np.int64(sink[r, ND_KYOKU])
            kg += 1
            while kg < nk and kyoku_idx[kg] != j:
                kg += 1
            if kg >= nk:
                st[ST_BAD] += 1
                return
            st[ST_OPEN_ROWS] += 1
        elif kg < 0:
            st[ST_BAD] += 1
            return
        tile = np.int64(sink[r, ND_TILE])
        if tile < 0 or tile >= 37:
            st[ST_SKIP_TILE] += 1
            continue
        total = np.int64(sink[r, ND_TOTAL])
        if total <= 0:
            st[ST_BAD] += 1
            continue
        seat = np.int64(sink[r, ND_SEAT])
        rel = 4
        if seat >= 0 and seat < 4:
            rel = (seat - kyoku_oya[kg]) % 4
        turn = np.int64(sink[r, ND_TURN])
        if turn > NT - 1:
            turn = NT - 1
        pst = np.int64(sink[r, ND_PSTATE])
        nr = np.int64(sink[r, ND_NREACH])
        for c in range(37):
            vv[c] = sink[r, ND_N0 + c]
        _prep(vv, total, tile, gm, idx, p, go, ge, gv)
        era = kyoku_era[kg]
        acc_all[era, kind, turn, rel, pst, nr, 0, tile] += 1.0
        for c in range(37):
            acc_all[era, kind, turn, rel, pst, nr, 1, c] += p[c]
            acc_all[era, kind, turn, rel, pst, nr, 2, c] += p[c] * (1.0 - p[c])
        for g in range(NG):
            acc_grp[era, kind, turn, rel, pst, nr, 0, g] += go[g]
            acc_grp[era, kind, turn, rel, pst, nr, 1, g] += ge[g]
            acc_grp[era, kind, turn, rel, pst, nr, 2, g] += gv[g]
        day = kyoku_day[kg]
        if kind == NK_DRAW and pst == 0 and nr == 0 and turn == 1 and rel == 0:
            acc_dday[day, 0, tile] += 1.0
            for c in range(37):
                acc_dday[day, 1, c] += p[c]
                acc_dday[day, 2, c] += p[c] * (1.0 - p[c])
            for g in range(NG):
                acc_gdday[day, 0, g] += go[g]
                acc_gdday[day, 1, g] += ge[g]
                acc_gdday[day, 2, g] += gv[g]
        elif kind == NK_DRAW and pst == 0 and nr == 0 and turn >= 1:
            tb = _tb(turn)
            acc_day[day, tb, 0, tile] += 1.0
            for c in range(37):
                acc_day[day, tb, 1, c] += p[c]
                acc_day[day, tb, 2, c] += p[c] * (1.0 - p[c])
            for g in range(NG):
                acc_gday[day, tb, 0, g] += go[g]
                acc_gday[day, tb, 1, g] += ge[g]
                acc_gday[day, tb, 2, g] += gv[g]
        elif kind == NK_OPEN_DORA:
            acc_open[day, 0, tile] += 1.0
            for c in range(37):
                acc_open[day, 1, c] += p[c]
                acc_open[day, 2, c] += p[c] * (1.0 - p[c])
        if kind == NK_OPEN_DORA:
            if era == 0:
                t0 = np.int64(ev_tile[kyoku_ev_lo[kg]])
                for c in range(37):
                    v2[c] = vv[c]
                if t0 >= 0 and t0 < 37 and v2[t0] > 0 and total > 1:
                    v2[t0] -= 1
                    _prep(v2, total - 1, tile, gm, idx, p2, go2, ge2, gv2)
                else:
                    _prep(vv, total, tile, gm, idx, p2, go2, ge2, gv2)
            else:
                _prep(vv, total, tile, gm, idx, p2, go2, ge2, gv2)
            acc_open_corr[era, 0, tile] += 1.0
            for c in range(37):
                acc_open_corr[era, 1, c] += p2[c]
                acc_open_corr[era, 2, c] += p2[c] * (1.0 - p2[c])
            for g in range(NG):
                acc_open_corr_grp[era, 0, g] += go2[g]
                acc_open_corr_grp[era, 1, g] += ge2[g]
                acc_open_corr_grp[era, 2, g] += gv2[g]
        # ---- 岭上牌与杠宝牌指示牌：按杠种拆开，累计两种放法
        if kind == NK_KAN_DORA:
            seg = _seg(turn)
            paired = False
            if r + 1 < n:
                if (np.int64(sink[r + 1, ND_KIND]) == NK_RINSHAN and np.int64(sink[r + 1, ND_SEAT]) == seat
                        and np.int64(sink[r + 1, ND_EV]) == np.int64(sink[r, ND_EV]) + 1
                        and np.int64(sink[r + 1, ND_KYOKU]) == np.int64(sink[r, ND_KYOKU])):
                    rt = np.int64(sink[r + 1, ND_TILE])
                    if rt >= 0 and rt < 37:
                        paired = True
            if not paired:
                st[ST_KD_ALONE] += 1
                _add_kan(kan, kgrp, 0, 4, 1, seg, pst, nr, tile, p, go, ge, gv)
                _add_kan(kan, kgrp, 1, 4, 1, seg, pst, nr, tile, p, go, ge, gv)
            else:
                st[ST_PAIRS] += 1
                skip_r = r + 1
                evi = kyoku_ev_lo[kg] + np.int64(sink[r, ND_EV]) - 1
                et = np.int64(-1)
                if evi >= 0 and evi < ev_type.shape[0]:
                    et = np.int64(ev_type[evi])
                kt = 5
                if et == EV_DAIMINKAN:
                    kt = 0
                elif et == EV_ANKAN:
                    kt = 1
                elif et == EV_KAKAN:
                    kt = 2
                # 岭上牌那一行：它的向量应当等于杠宝牌那一行的向量减去杠宝牌
                bad = False
                for c in range(37):
                    v2[c] = sink[r + 1, ND_N0 + c]
                    d = vv[c] - (1 if c == tile else 0)
                    if v2[c] != d:
                        bad = True
                if bad:
                    st[ST_PAIR_MISMATCH] += 1
                rtotal = np.int64(sink[r + 1, ND_TOTAL])
                rturn = np.int64(sink[r + 1, ND_TURN])
                if rturn > NT - 1:
                    rturn = NT - 1
                rpst = np.int64(sink[r + 1, ND_PSTATE])
                rnr = np.int64(sink[r + 1, ND_NREACH])
                rseg = _seg(rturn)
                # 放法 0：引擎原顺序（杠宝牌，岭上牌）
                _add_kan(kan, kgrp, 0, kt, 1, seg, pst, nr, tile, p, go, ge, gv)
                _prep(v2, rtotal, rt, gm, idx, p2, go2, ge2, gv2)
                _add_kan(kan, kgrp, 0, kt, 0, rseg, rpst, rnr, rt, p2, go2, ge2, gv2)
                # 放法 1：暗杠与异常对不变；大明杠、加杠先岭上牌（向量取杠宝牌那一行的向量），后杠宝牌（减去岭上牌）
                if kt == 1 or kt == 5 or bad:
                    _add_kan(kan, kgrp, 1, kt, 1, seg, pst, nr, tile, p, go, ge, gv)
                    _add_kan(kan, kgrp, 1, kt, 0, rseg, rpst, rnr, rt, p2, go2, ge2, gv2)
                else:
                    _prep(vv, total, rt, gm, idx, p2, go2, ge2, gv2)
                    _add_kan(kan, kgrp, 1, kt, 0, rseg, rpst, rnr, rt, p2, go2, ge2, gv2)
                    for c in range(37):
                        v2[c] = vv[c]
                    v2[rt] -= 1
                    _prep(v2, total - 1, tile, gm, idx, p2, go2, ge2, gv2)
                    _add_kan(kan, kgrp, 1, kt, 1, seg, pst, nr, tile, p2, go2, ge2, gv2)
        elif kind == NK_RINSHAN:
            if r != skip_r:
                seg = _seg(turn)
                st[ST_R_ALONE] += 1
                _add_kan(kan, kgrp, 0, 3, 0, seg, pst, nr, tile, p, go, ge, gv)
                _add_kan(kan, kgrp, 1, 3, 0, seg, pst, nr, tile, p, go, ge, gv)


@njit(cache=True)
def agg_hands(kh, kmonth, kaka, gm, idx, hand_cnt, hand_grp, nk_month, nk_aka, st):
    """开局配牌（每家 13 枚）里各牌种的张数与各分组的张数的矩：按与庄家的相对座位、月份、赤牌标志。"""
    gc = np.zeros(NG)
    for k in range(kh.shape[0]):
        m = kmonth[k]
        a_f = kaka[k]
        nk_month[m] += 1
        nk_aka[a_f] += 1
        oya = np.int64(kh[k, KH_OYA])
        for a in range(4):
            rel = (a - oya) % 4
            gc[:] = 0.0
            for j in range(13):
                t = np.int64(kh[k, KH_TEHAI0 + a * 13 + j])
                if t < 0 or t >= 37:
                    st[ST_SKIP_TILE] += 1
                    continue
                hand_cnt[a_f, rel, t] += 1
                for g in range(NGI):
                    if gm[g, t] != 0:
                        gc[g] += 1.0
                gc[NGI] += idx[t]
            for g in range(NG):
                hand_grp[m, rel, g, 0] += 1.0
                hand_grp[m, rel, g, 1] += gc[g]
                hand_grp[m, rel, g, 2] += gc[g] * gc[g]


# ---- 庄家第一摸的时期：只按对局日期判定（2026-12-07 起的正式规则） ----
# 依据 results/ms2/first_draw_rule_day.csv（王座之间 2023 年逐日）：2023-05-23 及以前每一天“庄家第一摸不小于另外 13 枚的最大牌种”
# 的小局占 1.0000（转换工具指定的牌）；2023-05-25 起降到 0.085 左右（真实摸牌碰巧满足的比例）；2023-05-24 当天是 0.2044，
# 说明转换方式在当天中途改变，这一天的对局无法事先判定。
ERA_DESIGNATED = 0       # 庄家第一摸是转换工具指定的牌（不是随机节点）
ERA_REAL = 1             # 真实摸牌
ERA_UNSURE = 2           # 切换当天：无法事先判定，整局不参与牌运修正
ERA_LAST_DESIGNATED_DAY = 230523
ERA_SWITCH_DAY = 230524


def era_of_game_id(game_id, fmt: str = "A") -> int:
    """按对局开始之前就确定的信息判定庄家第一摸的时期：流格式与对局编号前六位的日期 YYMMDD。不看任何一张牌。
    格式 B（旧格式）全部是指定牌；格式 A：2023-05-23 及以前为指定牌，2023-05-24 为切换当天（ERA_UNSURE），之后为真实摸牌。"""
    if str(fmt).upper() == "B":
        return ERA_DESIGNATED
    s = game_id.decode() if isinstance(game_id, (bytes, bytearray, np.bytes_)) else str(game_id)
    d = int(s[:6])
    if d <= ERA_LAST_DESIGNATED_DAY:
        return ERA_DESIGNATED
    if d == ERA_SWITCH_DAY:
        return ERA_UNSURE
    return ERA_REAL


def eras_for_ids(game_ids, fmt: str = "A") -> np.ndarray:
    """一批对局编号的时期 (n,) int8，见 era_of_game_id。"""
    return np.fromiter((era_of_game_id(g, fmt) for g in game_ids), dtype=np.int8, count=len(game_ids))


def kyoku_eras(kh: np.ndarray, out_ev: np.ndarray, klo: np.ndarray, khi: np.ndarray) -> tuple[np.ndarray, int, int]:
    """【旧规则，2026-12-07 起停用】每个小局的时期：0 = 庄家的第一张摸牌是转换时“指定的牌”，1 = 真实摸牌。
    这个判据看整局所有小局的牌，所以前面小局的处理会随后面小局的牌而变，违反牌运修正“当时即可决定”的条件
    （外部审阅 2026-12-07 指出；开发期王座之间 2023 年 6–12 月 5 局、2024 年 19 局被误判，多是一两个小局就结束的对局）。
    只保留来复现 v0.1 的结果与审阅的反例；新代码一律用 era_of_game_id / eras_for_ids。
    判据（按整局）：对局里每个小局的第一个事件都是庄家的 tsumo，且这张牌的序号（赤五记作对应的五）不小于庄家另外 13 枚里最大的序号。
    kh 是批内小局头（事件区间是批内下标），out_ev 是批内事件数组，klo/khi 是每个对局在 kh 里的小局区间（空区间的对局不计）。
    返回 (每个小局的时期, 指定类对局数, 真实类对局数)。"""
    nk = kh.shape[0]
    kera = np.ones(nk, np.int64)
    gsel = np.flatnonzero(np.asarray(khi) > np.asarray(klo))
    if nk == 0 or len(gsel) == 0:
        return kera, 0, 0
    oya = kh[:, KH_OYA].astype(np.int64)
    d13 = kh[:, KH_TEHAI0:KH_TEHAI0 + 52].reshape(nk, 4, 13)[np.arange(nk), oya]
    first = out_ev[kh[:, KH_EV_LO].astype(np.int64)]
    okf = (first[:, 0] == C.EV_TSUMO) & (first[:, 1] == oya)
    ge_max = (IDX[np.minimum(first[:, 2].astype(np.int64), 36)] >= IDX[d13].max(axis=1)) & okf
    designated = np.logical_and.reduceat(ge_max, np.asarray(klo)[gsel].astype(np.int64))
    for gi, dg in zip(gsel, designated):
        if dg:
            kera[klo[gi]:khi[gi]] = 0
    return kera, int(designated.sum()), int(len(designated) - designated.sum())


def to_cells(acc_all: np.ndarray) -> np.ndarray:
    """把细分层的 all 合回 CORE-1 的 225 个格子：(3, 225, 37)，用来与引擎内置的 ACC 对账。"""
    out = np.zeros((3, C.N_CELL, 37))
    for kind in range(5):
        for turn in range(NT):
            if kind in (C.NK_DRAW, C.NK_RINSHAN, C.NK_KAN_DORA) and turn >= 1:
                seg = _seg(turn)
            else:
                seg = 0
            for pst in range(3):
                for nr in range(3):
                    cell = ((kind * C.N_SEG + seg) * C.N_PST + pst) * C.N_NRC + nr
                    out[:, cell, :] += acc_all[kind, turn, :, pst, nr, :, :].sum(axis=0)
    return out


def kan_to_cells(kan: np.ndarray, var: int, ktypes=None) -> np.ndarray:
    """岭上牌与杠宝牌指示牌两类节点在某种放法下的累计，放回 225 个格子：(3, 225, 37)（其余格子为 0）。
    ktypes 给出就只取这些杠种。kan 的形状 (2, NKT, 2, 5, 3, 3, 3, 37)。"""
    out = np.zeros((3, C.N_CELL, 37))
    kts = range(NKT) if ktypes is None else ktypes
    for kt in kts:
        for k01 in range(2):
            kind = C.NK_RINSHAN if k01 == 0 else C.NK_KAN_DORA
            for seg in range(5):
                for pst in range(3):
                    for nr in range(3):
                        cell = ((kind * C.N_SEG + seg) * C.N_PST + pst) * C.N_NRC + nr
                        out[:, cell, :] += kan[var, kt, k01, seg, pst, nr]
    return out
