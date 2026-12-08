# -*- coding: utf-8 -*-
"""雀魂对局的终局成绩重建：最后一个小局的点数变动由牌谱里的动作算出（MS-FINAL，2026-12-07）。

背景：旧格式（B 通道）没有点数变动。最后一个小局之外的点数变动可以由下一局的开局点数减出来，最后一个小局减不出来。
此前用“截断成绩”（最后一局开局时的名次与点数）代替终局成绩；这里改为重建终局成绩。

最后一个小局的点数变动：
  和了（荣和、自摸、双响）：由重放还原和了者的门内牌、副露与场况（ms.luck.hora_state），用雀魂段位场规则的番符模型
      （mahjong 库，设置与 ms.luck.winmodel 相同）算出番数与符数，再由 scoring.points.score_hand 算四家的点数变动
      （本场、供托、双响时的归属都在里面）。旧格式没有记录、因而未知的只有两样：开杠之后翻开的杠宝牌指示牌与立直和了的里宝指示牌。
      它们都是从和了时的未见牌里不放回抽出的，这里按未见牌精确枚举，得到点数变动的概率分布（indicator_distribution）。
      对局在这一局之后结束，这本身也是已知的：只保留按终局规则（scoring.transition.next_kyoku，第一阶段 MS-1 核对过它对雀魂
      2,183 万个小局只错 1 个）会让对局在这一局结束的那些结果，再重新归一化。不加这个条件会系统性低估：大牌更容易打飞别人、
      让南四局的亲家成为一位而结束对局，所以“这是最后一局”本身就说明里宝与杠宝牌偏多（新格式上核对过）。
  荒牌流局：四家是否听牌取派生特征里最后一个事件之后的向听数（0 = 听牌），罚符共 3000 点。
  流し满贯、途中流局与三家和了（缓存只保留两家）作为最后一局：不重建，记缺失状态，计数报告。
  没有任何一种可能的结果会让对局在这一局结束时（与牌谱矛盾），记缺失状态 no_end_outcome，计数报告。
终局点数与名次的口径与目录库相同（ms.catalog.rows）：终局点数 = 最后一局开局点数 + 点数变动 − 本局成立立直的 1000，
终局剩余的供托不加给任何人；名次按终局点数，同分时座位号小者靠前。王座之间的全部结果用的是同一口径。
每（对局，座位）给出终局点数的期望、名次的概率、按名次权重 w 的得分的期望与方差。得分 = 向上取整((终局点数 − 25000) ÷ 1000) + w[名次]。

两种模式（同一次调用可以都算）：
  "b"：把杠宝牌与里宝当作未知（旧格式只能这样）；
  "x"：用牌谱里记录的杠宝牌与里宝（只有新格式有），里宝作为宝牌指示牌一并交给番符模型。在新格式对局上用来核对：
       x 模式应当与真实点数变动逐局相同；b 模式与旧格式的处理完全一样，与真实终局成绩比较就是旧格式重建的误差。"""
from __future__ import annotations

import json
import math
import os
from math import comb

import numpy as np
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig
from mahjong.meld import Meld

from riichiskill.ms.luck import hora_state as HS
from riichiskill.ms.luck import winmodel as WM
from riichiskill.replay import consts as RC
from riichiskill.scoring import transition as T
from riichiskill.scoring.points import Win, score_hand
from riichiskill.scoring.transition import ranks_of
from riichiskill.scoring.ura import DORA_OF_T37
from riichiskill.tiles import to34

W_JADE = np.array([125.0, 60.0, -5.0, -195.0])      # 玉之间，固定参考段位雀豪二
W_THRONE = np.array([135.0, 65.0, -5.0, -240.0])    # 王座之间，固定参考段位雀圣二

OK_EXACT = 0          # 结果唯一（没有未知的指示牌，或未知的指示牌不影响点数）
OK_ENUM = 1           # 按未知的杠宝牌、里宝枚举，结果不唯一
MISS_NAGASHI = 2
MISS_ABORTIVE = 3
MISS_TRIPLE = 4
MISS_HAND = 5         # 桌面还原或番符模型失败、和了者个数不符、未见牌不足
MISS_OTHER = 6        # 没有小局、特征缺失等
MISS_NOEND = 7        # 没有任何一种可能的结果会让对局在这一局结束（与牌谱矛盾）
STATUS_NAMES = {0: "exact", 1: "enumerated", 2: "nagashi", 3: "abortive", 4: "triple_ron", 5: "hand_or_model", 6: "other",
                7: "no_end_outcome"}

WIN_CODES = (RC.RES_RON, RC.RES_TSUMO, RC.RES_DOUBLE_RON)


def ceil_k(x: int) -> int:
    """向上取整(x ÷ 1000)，整数运算。"""
    return -((-int(x)) // 1000)


def score_y(pts, ranks, w) -> np.ndarray:
    """四家得分：向上取整((终局点数 − 25000) ÷ 1000) + w[名次 − 1]。"""
    return np.array([ceil_k(pts[s] - 25000) + w[ranks[s] - 1] for s in range(4)], np.float64)


def evaluate(hand37, melds, nmeld: int, win37: int, flags: int, seat: int, dealer: int, bakaze: int, indicators37):
    """(状态, 番, 符, 役满倍数)。规则设置与 winmodel.evaluate_winner 相同；indicators37 是计入的宝牌指示牌（type37）。
    役满时给出倍数（库里每个役满记 13 番，双倍役满 26 番）。"""
    pool = WM._fresh_pool()
    tiles: list[int] = []
    mobj: list[Meld] = []
    try:
        for i in range(nmeld):
            kind = int(melds[i][0])
            ids = []
            for c in range(1, 5):
                t = int(melds[i][c])
                if t == 255:
                    continue
                ids.append(pool[t].pop())
            mt, opened = WM._MELD_TYPE[kind]
            mobj.append(Meld(meld_type=mt, tiles=ids, opened=opened))
            tiles.extend(ids)
        win_id = -1
        for t in range(37):
            for _ in range(int(hand37[t])):
                tid = pool[t].pop()
                tiles.append(tid)
                if t == win37:
                    win_id = tid
        if win_id < 0:
            return WM.ST_FAIL, 0, 0, 0
        cfg = HandConfig(
            is_tsumo=bool(flags & HS.F_TSUMO), is_riichi=bool(flags & HS.F_RIICHI), is_ippatsu=bool(flags & HS.F_IPPATSU),
            is_rinshan=bool(flags & HS.F_RINSHAN), is_chankan=bool(flags & HS.F_CHANKAN), is_haitei=bool(flags & HS.F_HAITEI),
            is_houtei=bool(flags & HS.F_HOUTEI), is_daburu_riichi=bool(flags & HS.F_DOUBLE), is_tenhou=bool(flags & HS.F_TENHOU),
            is_chiihou=bool(flags & HS.F_CHIIHOU), is_renhou=bool(flags & HS.F_RENHOU),
            player_wind=WM.EAST + (seat - dealer) % 4, round_wind=WM.EAST + bakaze, options=WM._options())
        res = HandCalculator.estimate_hand_value(tiles, win_id, mobj, [4 * to34(int(c)) for c in indicators37], cfg)
    except Exception:       # noqa: BLE001
        return WM.ST_FAIL, 0, 0, 0
    if res.error is not None or res.han is None:
        return WM.ST_FAIL, 0, 0, 0
    if any(getattr(y, "is_yakuman", False) for y in (res.yaku or [])):
        return WM.ST_YAKUMAN, 0, 0, max(1, int(res.han) // 13)
    return WM.ST_OK, int(res.han), int(res.fu), 0


def kan_dora_revealed(ev: np.ndarray, lo: int, hi: int, with_first: bool = False):
    """事件 [lo, hi)（最后一个小局里第一个 hora 之前）中、到和了时为止翻开的杠宝牌指示牌个数。不读 dora 事件，按规则推：
    暗杠立即翻开；大明杠与加杠在开杠者摸岭上牌之后打出牌时翻开（岭上开花、抢杠时不翻）。
    with_first 为真时另给出第一张杠宝牌指示牌翻开时的事件下标（没有为 −1）。"""
    n = 0
    first = -1
    pending = [False, False, False, False]
    for i in range(lo, hi):
        t, a = int(ev[i, 0]), int(ev[i, 1])
        if t == RC.EV_ANKAN:
            n += 1
        elif t == RC.EV_DAIMINKAN or t == RC.EV_KAKAN:
            pending[a] = True
            continue
        elif t == RC.EV_DAHAI and pending[a]:
            n += 1
            pending[a] = False
        else:
            continue
        if first < 0:
            first = i
    n = min(n, 4)
    return (n, first) if with_first else n


TILT_FREE, TILT_RIICHI_AFTER, TILT_RIICHI_BEFORE = 0, 1, 2
TILT_GROUP_NAMES = {0: "free", 1: "riichi_after", 2: "riichi_before"}


def winner_tilt_groups(ev: np.ndarray, lo: int, hi: int, first_reveal: int, wseat) -> list[int]:
    """和了者相对第一张杠宝牌指示牌翻开时的状态：0 没有立直（翻开之后还能调整手牌）；1 立直成立在翻开之后；2 立直成立在翻开之前（手牌已固定）。
    事件范围 [lo, hi) 是这个小局里第一个 hora 之前。"""
    acc = {}
    for i in range(lo, hi):
        if int(ev[i, 0]) == RC.EV_REACH_ACCEPTED:
            acc.setdefault(int(ev[i, 1]), i)
    out = []
    for s in wseat:
        if s not in acc:
            out.append(TILT_FREE)
        elif first_reveal >= 0 and acc[s] < first_reveal:
            out.append(TILT_RIICHI_BEFORE)
        else:
            out.append(TILT_RIICHI_AFTER)
    return out


def load_kan_tilt(room: str, path: str | None = None) -> dict:
    """杠宝牌倾斜参数 {组: θ}，取本房间的估计（scripts/final/fit_kan_tilt.py 在新格式对局最后一局以外的和了上估出）。"""
    # 默认读随软件包一起安装的那份（kan_tilt.json，与 results/ms_final/kan_tilt.json 逐字节相同；fit_kan_tilt.py 估完后两处都写）。
    # 以前默认从源码目录往上找 results/，只有在源码目录里运行才找得到。
    p = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kan_tilt.json")
    with open(p, encoding="utf-8") as f:
        z = json.load(f)
    return {g: float(z["theta"][room][TILT_GROUP_NAMES[g]]) for g in TILT_GROUP_NAMES}


def unseen_counts(ev: np.ndarray, lo: int, hi: int, kh_row: np.ndarray, with_dora_events: bool) -> np.ndarray:
    """全视野下的未见牌（37 种计数，三赤）：牌山与王牌里没翻开的牌。减去四家配牌、开局宝牌指示牌、小局开始到 hi 为止的每一次摸牌；
    with_dora_events 为真时再减去 dora 事件翻开的指示牌（旧格式没有 dora 事件，未知的杠宝牌指示牌留在未见牌里）。"""
    n = np.full(37, 4, np.int64)
    n[4] = n[13] = n[22] = 3
    n[34:] = 1
    for t in kh_row[RC.KH_TEHAI0:RC.KH_TEHAI0 + 52]:
        n[int(t)] -= 1
    n[int(kh_row[RC.KH_DORA])] -= 1
    for i in range(lo, hi):
        t = int(ev[i, 0])
        if t == RC.EV_TSUMO or (with_dora_events and t == RC.EV_DORA):
            n[int(ev[i, 2])] -= 1
    return n


def _compositions(caps: list[int], m: int):
    """全部 (a_0..a_{G-1})：0 ≤ a_g ≤ caps[g]，Σ a_g = m。"""
    G = len(caps)
    if G == 0:
        if m == 0:
            yield ()
        return
    a = [0] * G
    suffix = [0] * (G + 1)
    for g in range(G - 1, -1, -1):
        suffix[g] = suffix[g + 1] + caps[g]

    def rec(g: int, rem: int):
        if g == G - 1:
            if rem <= caps[g]:
                a[g] = rem
                yield tuple(a)
            return
        lo = max(0, rem - suffix[g + 1])
        for x in range(lo, min(rem, caps[g]) + 1):
            a[g] = x
            yield from rec(g + 1, rem - x)

    yield from rec(0, m)


def indicator_distribution(hands34, kan_on, ura_on, m_kan: int, m_ura: int, unseen37, tilt_w=None) -> dict[tuple[int, ...], float]:
    """不放回地从未见牌里先抽 m_kan 张杠宝牌指示牌、再抽 m_ura 张里宝指示牌，各和了者增加的番数（宝牌枚数）的联合分布。
    杠宝牌对 kan_on 为真的和了者计数，里宝只对 ura_on 为真的和了者计数。牌种按“对各和了者加几番”归组后，
    按两段多元超几何分布精确求和：P = Π C(n_g, a_g) / C(N, m_kan) × Π C(n_g − a_g, b_g) / C(N − m_kan, m_ura)。
    tilt_w（每个和了者一个 θ）不为空时，杠宝牌的抽法按 exp(Σ θ_w × 和了者 w 因杠宝牌增加的番数) 加权后重新归一化
    （多元 Fisher 非中心超几何分布）：杠宝牌指示牌在和了之前就翻开了，和了者与其他三家都会据此调整打法
    （没有立直的会留宝牌、鸣宝牌；听牌面是新宝牌时别家扣住不打），所以以和了时的手牌为条件，它不再是未见牌里的均匀抽取。
    里宝在和了之后才翻开，不加权。"""
    nw = len(hands34)
    if m_kan + m_ura == 0:
        return {(0,) * nw: 1.0}
    groups: dict[tuple[int, ...], int] = {}
    for t in range(37):
        c = int(unseen37[t])
        if c > 0:
            d = DORA_OF_T37[t]
            v = tuple(int(hands34[w][d]) for w in range(nw))
            groups[v] = groups.get(v, 0) + c
    keys = list(groups)
    sizes = [groups[k] for k in keys]
    N = sum(sizes)
    if N < m_kan + m_ura:
        raise ValueError("not enough unseen tiles")
    den = comb(N, m_kan) * comb(N - m_kan, m_ura)
    out: dict[tuple[int, ...], float] = {}
    G = len(keys)
    tw = [float(tilt_w[w]) if (tilt_w is not None and kan_on[w]) else 0.0 for w in range(nw)]
    tilted = m_kan > 0 and any(t != 0.0 for t in tw)
    for a in _compositions(sizes, m_kan):
        pa = 1
        for g in range(G):
            if a[g]:
                pa *= comb(sizes[g], a[g])
        add_k = [sum(a[g] * keys[g][w] for g in range(G)) if kan_on[w] else 0 for w in range(nw)]
        if tilted:
            pa = pa * math.exp(sum(tw[w] * add_k[w] for w in range(nw)))
        rest = [sizes[g] - a[g] for g in range(G)]
        for b in _compositions(rest, m_ura):
            pb = pa
            for g in range(G):
                if b[g]:
                    pb *= comb(rest[g], b[g])
            add = tuple(add_k[w] + (sum(b[g] * keys[g][w] for g in range(G)) if ura_on[w] else 0) for w in range(nw))
            out[add] = out.get(add, 0.0) + pb / den
    if tilted:
        s = sum(out.values())
        out = {k: v / s for k, v in out.items()}
    return out


def triple_rows(yc) -> set[int]:
    """三家和了（缓存只保留两个和了者）的小局整年行号，读缓存目录里的 ms_meta.json。"""
    p = os.path.join(yc.dir, "ms_meta.json")
    if not os.path.exists(p):
        return set()
    with open(p, encoding="utf-8") as f:
        m = json.load(f)
    pos = {g: i for i, g in enumerate(yc.game_ids)}
    klo, khi = yc.g["kyoku_lo"], yc.g["kyoku_hi"]
    rows = set()
    for gid, k in m.get("triple_ron_kyoku", []):
        gi = pos.get(gid)
        if gi is not None and int(k) < int(khi[gi] - klo[gi]):
            rows.add(int(klo[gi]) + int(k))
    return rows


def _alloc(n: int, modes) -> dict:
    o = dict(code=np.full(n, -1, np.int8), m_kan=np.full(n, -1, np.int8), nd_rec=np.full(n, -1, np.int8),
             nura_rec=np.full(n, -1, np.int8), n_riichi_win=np.zeros(n, np.int8), n_win=np.zeros(n, np.int8),
             w0_riichi=np.zeros(n, np.int8), w0_group=np.full(n, -1, np.int8))
    if "x" in modes:
        o.update(x_status=np.full(n, MISS_OTHER, np.int8), x_delta=np.zeros((n, 4), np.int32), x_pts=np.zeros((n, 4), np.int32),
                 x_ranks=np.zeros((n, 4), np.int8), x_add0=np.full(n, -1, np.int16), x_kan0=np.full(n, -1, np.int16),
                 x_ura0=np.full(n, -1, np.int16), x_endok=np.full(n, -1, np.int8))
    if "b" in modes:
        o.update(b_status=np.full(n, MISS_OTHER, np.int8), b_nout=np.zeros(n, np.int32), b_efinal=np.zeros((n, 4)),
                 b_prank=np.zeros((n, 4, 4)), b_ey=np.zeros((n, 4)), b_vy=np.zeros((n, 4)), b_add0=np.full(n, -1.0),
                 b_add0_uncond=np.full(n, -1.0), b_mu0=np.full(n, -1.0), b_pend=np.full(n, -1.0))
    return o


def reconstruct_chunk(yd, gi0: int, gi1: int, games, modes=("b",), w=W_JADE, triples: set | frozenset = frozenset(),
                      kan_tilt: dict | None = None) -> dict:
    """对局块 [gi0, gi1) 里 games（整年对局序号，升序）的终局成绩。返回逐对局的数组（见 _alloc）：
    公共列 code（最后一局结果）、m_kan（按规则推的杠宝牌个数）、nd_rec（牌谱里和了时已翻开的指示牌个数，只在新格式有意义）、
    nura_rec（立直和了者记录的里宝个数）、n_win、n_riichi_win；
    x 模式：x_status、x_delta（最后一局点数变动，不含立直棒）、x_pts（终局点数）、x_ranks（名次 1..4）、x_add0（第一个和了者的杠宝牌与里宝番数）、
            x_endok（按终局规则这个结果是否结束对局）；
    b 模式：b_status、b_nout（结果种数）、b_efinal（终局点数期望）、b_prank（名次概率 [座位, 名次−1]）、b_ey / b_vy（得分的期望与方差）、
            b_add0（第一个和了者的杠宝牌与里宝番数的期望，以对局结束为条件；b_add0_uncond 不加条件）、b_pend（均匀抽取下对局结束的概率）。"""
    g = yd.g
    e_lo, e_hi = int(g["ev_lo"][gi0]), int(g["ev_hi"][gi1 - 1])
    m_lo, m_hi = int(g["meld_lo"][gi0]), int(g["meld_hi"][gi1 - 1])
    k_lo, k_hi = int(g["kyoku_lo"][gi0]), int(g["kyoku_hi"][gi1 - 1])
    games = np.asarray(games, np.int64)
    n = len(games)
    out = _alloc(n, modes)
    if k_hi <= k_lo or n == 0:
        return out
    ev = np.ascontiguousarray(np.array(yd.yc.events[e_lo:e_hi]))
    meld = np.ascontiguousarray(np.array(yd.yc.melds[m_lo:m_hi])) if m_hi > m_lo else np.zeros((1, 8), np.uint8)
    kh = yd.yc.kyoku_headers(k_lo, k_hi).astype(np.int32)
    kh[:, RC.KH_EV_LO] -= e_lo
    kh[:, RC.KH_EV_HI] -= e_lo
    kh[:, RC.KH_MELD_LO] -= m_lo
    kh[:, RC.KH_MELD_HI] -= m_lo
    has = g["kyoku_hi"][games] > g["kyoku_lo"][games]
    last = np.where(has, g["kyoku_hi"][games].astype(np.int64) - 1 - k_lo, 0)
    codes = np.where(has, kh[last, RC.KH_RESULT], -1)
    out["code"][:] = codes
    wsel = has & np.isin(codes, WIN_CODES)
    win_rows = last[wsel]
    hs = HS.run_hora_states(ev, meld, kh, win_rows) if len(win_rows) else None
    hpos = {int(r): i for i, r in enumerate(win_rows)}
    xsel = has & (codes == RC.RES_EXHAUSTIVE)
    tenpai: dict[int, tuple | None] = {}
    if xsel.any():
        ex_rows = last[xsel]
        aft = yd.yf.after((kh[ex_rows, RC.KH_EV_HI].astype(np.int64) - 1 + e_lo))
        for i, r in enumerate(ex_rows):
            ok = bool(aft["valid"][i].all()) and not bool(aft["st14"][i].any())
            tenpai[int(r)] = tuple(bool(aft["shanten"][i, s] == 0) for s in range(4)) if ok else None
    do_x, do_b = "x" in modes, "b" in modes

    def put(prefix: str, i: int, st: int):
        out[prefix + "_status"][i] = st

    for i in range(n):
        if not has[i]:
            continue
        r = int(last[i])
        row = kh[r]
        code = int(codes[i])
        lo, hi = int(row[RC.KH_EV_LO]), int(row[RC.KH_EV_HI])
        dealer = int(row[RC.KH_OYA])
        honba, sticks0 = int(row[RC.KH_HONBA]), int(row[RC.KH_KYOTAKU])
        start = [int(x) for x in row[RC.KH_SCORE0:RC.KH_SCORE0 + 4]]
        evk = ev[lo:hi]
        reach = sorted(set(int(x) for x in evk[evk[:, 0] == RC.EV_REACH_ACCEPTED][:, 1]))
        miss = None
        if k_lo + r in triples:
            miss = MISS_TRIPLE
        elif code == RC.RES_NAGASHI:
            miss = MISS_NAGASHI
        elif code not in WIN_CODES and code != RC.RES_EXHAUSTIVE:
            miss = MISS_ABORTIVE
        if miss is not None:
            for pf in ("x", "b"):
                if pf in modes:
                    put(pf, i, miss)
            continue

        def finish(delta) -> tuple:
            pts = [start[s] + int(delta[s]) - (1000 if s in reach else 0) for s in range(4)]
            return pts, ranks_of(pts)

        state = T.KyokuState(4 * int(row[RC.KH_BAKAZE]) + int(row[RC.KH_KYOKU]) - 1, honba, sticks0, dealer, tuple(start))

        def ends(kind, delta, winners=(), dealer_tenpai=False) -> bool:
            res = T.KyokuResult(kind, tuple(int(x) for x in delta), tuple(reach), tuple(winners), dealer_tenpai)
            return isinstance(T.next_kyoku(state, res), T.GameEnd)

        if code == RC.RES_EXHAUSTIVE:
            tp = tenpai.get(r)
            if tp is None:
                continue
            nt = sum(tp)
            delta = [0, 0, 0, 0]
            if 0 < nt < 4:
                for s in range(4):
                    delta[s] = 3000 // nt if tp[s] else -(3000 // (4 - nt))
            pts, rk = finish(delta)
            end_ok = ends(T.EXHAUST, delta, (), tp[dealer])
            if do_x:
                out["x_delta"][i], out["x_pts"][i], out["x_ranks"][i] = delta, pts, rk
                out["x_endok"][i] = int(end_ok)
                put("x", i, OK_EXACT)
            if do_b:
                out["b_pend"][i] = float(end_ok)
                if not end_ok:
                    put("b", i, MISS_NOEND)
                    continue
                y = score_y(pts, rk, w)
                out["b_efinal"][i], out["b_ey"][i] = pts, y
                out["b_prank"][i][np.arange(4), np.array(rk) - 1] = 1.0
                out["b_nout"][i] = 1
                put("b", i, OK_EXACT)
            continue

        # ---- 和了
        j = hpos[r]
        nh = int(hs["n"][j])
        out["n_win"][i] = nh
        if not hs["ok"][j] or nh != int(row[RC.KH_NHORA]) or nh < 1:
            for pf in ("x", "b"):
                if pf in modes:
                    put(pf, i, MISS_HAND)
            continue
        first_hora = lo + int(np.flatnonzero(evk[:, 0] == RC.EV_HORA)[0])
        bakaze = int(row[RC.KH_BAKAZE])
        nd_rec = int(hs["nd"][j])
        out["nd_rec"][i] = nd_rec
        m_kan, first_rev = kan_dora_revealed(ev, lo, first_hora, with_first=True)
        out["m_kan"][i] = m_kan
        is_tsumo = code == RC.RES_TSUMO
        loser = None if is_tsumo else int(hs["target"][j, 0])
        sticks = sticks0 + int(hs["nacc"][j])
        wseat = [int(hs["seat"][j, p]) for p in range(nh)]
        wflag = [int(hs["flags"][j, p]) for p in range(nh)]
        hands = [WM.hand34_of(hs["hand"][j, p], hs["meld"][j, p], int(hs["nmeld"][j, p])) for p in range(nh)]
        out["n_riichi_win"][i] = sum(1 for f in wflag if f & HS.F_RIICHI)
        out["w0_riichi"][i] = 1 if wflag[0] & HS.F_RIICHI else 0
        tgroup = winner_tilt_groups(ev, lo, first_hora, first_rev, wseat)
        out["w0_group"][i] = tgroup[0]
        tilt_w = [kan_tilt[gr] for gr in tgroup] if (kan_tilt and m_kan > 0) else None
        ura_rec = []
        for p in range(nh):
            base = RC.KH_H1 if p == 0 else RC.KH_H2
            nu = int(row[base + RC.H_NURA])
            ura_rec.append([int(u) for u in row[base + RC.H_URA: base + RC.H_URA + nu]] if (wflag[p] & HS.F_RIICHI) else [])
        out["nura_rec"][i] = max([len(u) for u in ura_rec] + [0])

        def ev_one(p: int, inds):
            return evaluate(hs["hand"][j, p], hs["meld"][j, p], int(hs["nmeld"][j, p]), int(hs["win"][j, p]), wflag[p], wseat[p],
                            dealer, bakaze, inds)

        if do_x:
            dora_rec = [int(x) for x in hs["dora"][j, :nd_rec]]
            wins, okx = [], True
            for p in range(nh):
                st, han, fu, ym = ev_one(p, dora_rec + ura_rec[p])
                if st == WM.ST_FAIL:
                    okx = False
                    break
                wins.append(Win(winner=wseat[p], han=han, fu=fu, yakuman=ym))
            if okx:
                try:
                    d = score_hand(wins, dealer=dealer, is_tsumo=is_tsumo, loser=loser, honba=honba, sticks=sticks)
                    pts, rk = finish(d)
                    out["x_delta"][i], out["x_pts"][i], out["x_ranks"][i] = d, pts, rk
                    out["x_endok"][i] = int(ends(T.AGARI, d, wseat))
                    put("x", i, OK_EXACT)
                    if wins[0].yakuman == 0:
                        out["x_kan0"][i] = sum(hands[0][DORA_OF_T37[t]] for t in dora_rec[1:])
                        out["x_ura0"][i] = sum(hands[0][DORA_OF_T37[t]] for t in ura_rec[0])
                        out["x_add0"][i] = out["x_kan0"][i] + out["x_ura0"][i]
                except ValueError:
                    put("x", i, MISS_HAND)
            else:
                put("x", i, MISS_HAND)

        if do_b:
            base_w, okb = [], True
            for p in range(nh):
                st, han, fu, ym = ev_one(p, [int(row[RC.KH_DORA])])
                if st == WM.ST_FAIL:
                    okb = False
                    break
                base_w.append((han, fu, ym))
            if not okb:
                put("b", i, MISS_HAND)
                continue
            kan_on = [ym == 0 for (_, _, ym) in base_w]
            ura_on = [bool(wflag[p] & HS.F_RIICHI) and base_w[p][2] == 0 for p in range(nh)]
            m_ura = (1 + m_kan) if any(ura_on) else 0
            unseen = unseen_counts(ev, lo, first_hora, row, with_dora_events=False)
            if (unseen < 0).any():
                put("b", i, MISS_HAND)
                continue
            nu_tot = int(unseen.sum())
            if nu_tot > 0:
                out["b_mu0"][i] = sum(int(unseen[t]) * hands[0][DORA_OF_T37[t]] for t in range(37)) / nu_tot
            try:
                dist = indicator_distribution(hands, kan_on, ura_on, m_kan if any(kan_on) else 0, m_ura, unseen, tilt_w=tilt_w)
                outs = []
                for add, p in dist.items():
                    ws = [Win(winner=wseat[q], han=base_w[q][0] + add[q], fu=base_w[q][1], yakuman=base_w[q][2]) for q in range(nh)]
                    d = score_hand(ws, dealer=dealer, is_tsumo=is_tsumo, loser=loser, honba=honba, sticks=sticks)
                    outs.append((p, add[0], d))
            except ValueError:
                put("b", i, MISS_HAND)
                continue
            out["b_add0_uncond"][i] = sum(p * a0 for p, a0, _ in outs)
            # 对局在这一局结束：只保留按终局规则会结束对局的结果，重新归一化
            endc: dict = {}
            pend = 0.0
            for p, _, d in outs:
                if d not in endc:
                    endc[d] = ends(T.AGARI, d, wseat)
                if endc[d]:
                    pend += p
            out["b_pend"][i] = pend
            if pend <= 0.0:
                put("b", i, MISS_NOEND)
                continue
            bydelta: dict = {}
            add0 = 0.0
            for p, a0, d in outs:
                if endc[d]:
                    bydelta[d] = bydelta.get(d, 0.0) + p / pend
                    add0 += a0 * p / pend
            ef = np.zeros(4)
            pr = np.zeros((4, 4))
            ey = np.zeros(4)
            ey2 = np.zeros(4)
            for d, p in bydelta.items():
                pts, rk = finish(d)
                y = score_y(pts, rk, w)
                ef += p * np.asarray(pts, np.float64)
                pr[np.arange(4), np.array(rk) - 1] += p
                ey += p * y
                ey2 += p * y * y
            out["b_efinal"][i], out["b_prank"][i], out["b_ey"][i] = ef, pr, ey
            out["b_vy"][i] = np.maximum(ey2 - ey * ey, 0.0)
            out["b_nout"][i] = len(bydelta)
            out["b_add0"][i] = add0
            put("b", i, OK_EXACT if len(bydelta) == 1 else OK_ENUM)
    return out
