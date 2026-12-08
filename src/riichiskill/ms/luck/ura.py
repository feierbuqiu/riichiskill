"""里宝修正项（雀魂 A 通道；同一份代码也能用在天凤的年份上做对照）。

与天凤的做法（riichiskill.luck.ura）的区别：雀魂的数据没有番数、符数和和了者的终局手牌，只有每个和了的点数变动与里宝指示牌，
所以这里由重放还原和了者的桌面（hora_state.py），再由固定的番符模型（winmodel.py，mahjong 库）算出“不含里宝的番数 han0”和符 fu。

零期望的由来（不依赖模型是否准确）：一个有立直和了者的小局，里宝节点之前的信息 I 包括牌型、副露、宝牌指示牌、场况、点数与未见牌；
模型给出的 (han0, fu)、里宝番数与点数变动函数 f(u) 都只由 I 与里宝指示牌 u 决定。修正项取
    L = G(下一状态(f(u_实际))) − Σ_u P(u | I) · G(下一状态(f(u)))
其中 u_实际 是牌谱里真实翻出的里宝指示牌，f 一律用模型（包括“实际结果”那一项，不使用牌谱里记录的真实点数变动）。
这样 E[L | I] = 0 对任何固定的 f 成立。模型与牌谱记录不符时只是方差缩减变小，不引入偏差；
因此不按“模型与牌谱是否相符”这种依赖里宝抽取结果的条件去跳过小局。跳过的小局（修正项记 0）只按里宝揭示之前就已确定的条件：
  役满（模型判定）、三家和了（缓存只保留两家）、桌面还原失败（张数、副露、库报错）、重放内核异常、和了个数与缓存不符、
  立直标记与里宝张数不符、里宝指示牌数与已翻开的宝牌指示牌数不符、实际里宝指示牌不在未见牌里（数据异常）。
下一状态用天凤规则的 next_kyoku（飞、南入、亲家止的规则与雀魂基本相同；与牌谱里真实的下一局状态不符的比例在统计里报告）；
G 取 G3。
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np

from riichiskill.replay import consts as RC
from riichiskill.scoring.transition import AGARI, TENHOU, GameEnd, KyokuResult, KyokuState, next_kyoku
from riichiskill.scoring.ura import DORA_OF_T37, UraWinner, enumerate_ura

from . import hora_state as HS
from . import winmodel as WM

ST_OK = 0
ST_YAKUMAN = 1
ST_MODEL_FAIL = 2
ST_UNSEEN = 3
ST_NOT_IN_SUPPORT = 4
ST_EXCEPTION = 5


def _work(job):
    """一个小局的枚举。返回 (序号, 状态, 结果数组 (m, 10), 实际结果的行号, 模型点数变动是否等于牌谱记录)。
    数组列：概率、种类（0 下一局 1 终局）、种类 0：局序号、本场、供托、亲家、四家点数；种类 1：四家名次 0..3 与 4 个 0；最后 4 列：四家的点数变动（千点）。"""
    (j, round_no, honba0, sticks0, nacc, dealer, pts, riichi_seats, ws, is_tsumo, loser, k, n37, bakaze, dora37, actual_tiles,
     real_delta) = job
    try:
        winners = []
        for w in ws:
            seat, hand37, melds, nmeld, win37, fl = w
            st, han0, fu = WM.evaluate_winner(hand37, melds, nmeld, win37, fl, seat, dealer, bakaze, dora37)
            if st == WM.ST_YAKUMAN:
                return j, ST_YAKUMAN, None, -1, False
            if st != WM.ST_OK:
                return j, ST_MODEL_FAIL, None, -1, False
            winners.append(UraWinner(winner=seat, hand34=WM.hand34_of(hand37, melds, nmeld), han_without_ura=han0, fu=fu, pao=None,
                                     riichi=bool(fl & HS.F_RIICHI)))
        if sum(n37) < k:
            return j, ST_UNSEEN, None, -1, False
        actual = tuple(sum(wi.hand34[DORA_OF_T37[c]] for c in actual_tiles) if wi.riichi else 0 for wi in winners)
        outs = enumerate_ura(winners, k=k, unseen37=n37, dealer=dealer, is_tsumo=is_tsumo, loser=loser, honba=honba0,
                             sticks=sticks0 + nacc, exact=False)
        groups = {}
        act_delta = None
        for o in outs:
            groups[o.delta] = groups.get(o.delta, 0.0) + o.prob
            if tuple(o.ura_han) == actual:
                act_delta = o.delta
        if act_delta is None:
            return j, ST_NOT_IN_SUPPORT, None, -1, False
        state = KyokuState(round_no, honba0, sticks0, dealer, tuple(pts))
        wseats = tuple(w[0] for w in ws)
        rows = np.zeros((len(groups), 14), np.float64)
        act_i = -1
        for i, (d, p) in enumerate(groups.items()):
            res = next_kyoku(state, KyokuResult(AGARI, tuple(d), tuple(riichi_seats), wseats), TENHOU)
            rows[i, 0] = p
            rows[i, 10:14] = np.asarray(d, np.float64) / 1000.0                 # 这个里宝结果下各座位的和了点数变动（千点），素点部分用
            if isinstance(res, GameEnd):
                rows[i, 1] = 1
                rows[i, 2:6] = [r - 1 for r in res.ranks]
            else:
                rows[i, 1] = 0
                rows[i, 2:6] = [res.round_no, res.honba, res.sticks, res.dealer]
                rows[i, 6:10] = res.points
            if d == act_delta:
                act_i = i
        return j, ST_OK, rows, act_i, tuple(act_delta) == tuple(real_delta)
    except Exception:       # noqa: BLE001  枚举异常的小局记 0（里宝揭示之前就能确定的原因，不依赖抽取结果）
        return j, ST_EXCEPTION, None, -1, False


def _kyoku_arrays(yd) -> dict:
    kt = yd.yc.kyoku_table(["bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    return {c: kt.column(c).to_numpy() for c in kt.column_names}


def ura_year(yd, game_sel: np.ndarray, gname: str = "G3", procs: int = 6, chunk_games: int = 3000, device: str = "cuda",
             ankan_breaks: bool = True, max_games: int | None = None, log=None) -> dict:
    """yd 的 game_sel（对局上的布尔数组，再与 keep 相与）里的里宝修正项。
    返回 dict(rows=整年小局行号, L=(n,4,4) float32, ref=第一个和了者座位, nrc=参考座位之外的立直人数（0..2）, stats=dict)。"""
    from riichiskill.luck2 import gtab as GT
    from riichiskill.luck2.prep import run_chunk
    t0 = time.time()
    keep = yd.gt["keep"] & game_sel
    if max_games:
        idx = np.nonzero(keep)[0][:max_games]
        keep = np.zeros_like(keep)
        keep[idx] = True
    cnt = yd.cnt
    klo = yd.g["kyoku_lo"].astype(np.int64)
    nk_all = int(klo[-1] + cnt[-1])
    keep_k = np.repeat(keep, cnt)
    # 候选小局：有和了且有立直和了者（缓存的小局头里的里宝张数 > 0）
    g_of_k = np.repeat(np.arange(len(cnt)), cnt)
    need_games = np.zeros(yd.n_games, bool)
    stats = dict(games=int(keep.sum()))
    # 小局头按块读（缓存的小局头里 KH_NHORA、KH_H1 + H_NURA、KH_H2 + H_NURA）
    cand = []
    for gi0, gi1 in yd.chunk_ranges(chunk_games, mask=keep):
        a, b = int(klo[gi0]), int(klo[gi1 - 1] + cnt[gi1 - 1])
        kh = yd.yc.kyoku_headers(a, b)
        sel = keep_k[a:b] & (kh[:, RC.KH_NHORA] >= 1) & ((kh[:, RC.KH_H1 + RC.H_NURA] > 0) | (kh[:, RC.KH_H2 + RC.H_NURA] > 0))
        cand.append(np.nonzero(sel)[0] + a)
    cand = np.concatenate(cand) if cand else np.zeros(0, np.int64)
    skip_triple = np.zeros(0, np.int64)
    if hasattr(yd, "triple_ron_kyoku_rows"):
        skip_triple = yd.triple_ron_kyoku_rows()
    n_triple = int(np.isin(cand, skip_triple).sum())
    cand = cand[~np.isin(cand, skip_triple)]
    stats["candidates"] = int(len(cand))
    stats["triple_ron_skipped"] = n_triple
    need_games[g_of_k[cand]] = True
    ntot = len(cand)
    # 每个候选小局的输入
    A = dict(n=np.zeros(ntot, np.int64), seat=np.zeros((ntot, 2), np.int64), target=np.zeros((ntot, 2), np.int64),
             hand=np.zeros((ntot, 2, 37), np.int16), win=np.zeros((ntot, 2), np.int64), meld=np.zeros((ntot, 2, 4, 5), np.int64),
             nmeld=np.zeros((ntot, 2), np.int64), flags=np.zeros((ntot, 2), np.int64), dora=np.zeros((ntot, 5), np.int64),
             nd=np.zeros(ntot, np.int64), ok=np.zeros(ntot, np.int64), nacc=np.zeros(ntot, np.int64))
    k_uran = np.zeros((ntot, 37), np.int16)
    k_rm = np.zeros(ntot, np.int8)
    k_ok = np.zeros(ntot, np.int8)
    KH = np.zeros((ntot, RC.NKH), np.int32)
    for gi0, gi1 in yd.chunk_ranges(chunk_games, mask=need_games):
        out = run_chunk(yd, gi0, gi1, sample_q=0, need_feats=False, game_sel=need_games[gi0:gi1])
        lo = np.searchsorted(cand, out["k_lo"])
        hi = np.searchsorted(cand, out["k_hi"])
        if hi <= lo:
            continue
        loc = cand[lo:hi] - out["k_lo"]
        e_lo = int(out["e_lo"])
        m_lo = int(yd.g["meld_lo"][gi0])
        g = yd.g
        e_hi = int(g["ev_hi"][gi1 - 1])
        m_hi = int(g["meld_hi"][gi1 - 1])
        ev = np.ascontiguousarray(np.array(yd.yc.events[e_lo:e_hi]))
        meld = np.ascontiguousarray(np.array(yd.yc.melds[m_lo:m_hi])) if m_hi > m_lo else np.zeros((1, 8), np.uint8)
        o = HS.run_hora_states(ev, meld, out["kh"], loc, ankan_breaks=ankan_breaks)
        for kk, v in o.items():
            A[kk][lo:hi] = v
        k_uran[lo:hi] = out["k_uran"][loc]
        k_rm[lo:hi] = out["k_reachmask"][loc]
        k_ok[lo:hi] = out["k_ok"][loc]
        KH[lo:hi] = out["kh"][loc]
    # 一致性检查与任务清单
    st = dict(nhora_mismatch=0, kernel_not_ok=0, riichi_flag_mismatch=0, no_riichi_winner=0, k_mismatch=0, ura_tiles_bad=0, hand_not_ok=0, winner_order_mismatch=0)
    jobs = []
    for j in range(ntot):
        kh = KH[j]
        if not k_ok[j]:
            st["kernel_not_ok"] += 1
            continue
        if not A["ok"][j]:
            st["hand_not_ok"] += 1
            continue
        nh = int(A["n"][j])
        if nh != int(kh[RC.KH_NHORA]):
            st["nhora_mismatch"] += 1
            continue
        ws = []
        ok = True
        nuras = []
        ura_lists = []
        real = [0, 0, 0, 0]
        for p in range(nh):
            base = RC.KH_H1 if p == 0 else RC.KH_H2
            nura = int(kh[base + RC.H_NURA])
            fl = int(A["flags"][j, p])
            if int(A["seat"][j, p]) != int(kh[base + RC.H_ACTOR]) or int(A["target"][j, p]) != int(kh[base + RC.H_TARGET]):
                st["winner_order_mismatch"] += 1
                ok = False
                break
            if bool(fl & HS.F_RIICHI):
                if nura <= 0:
                    st["riichi_flag_mismatch"] += 1       # 重放里这个和了者立直成立，缓存的小局头里却没有里宝
                    ok = False
                    break
                nuras.append(nura)
                ura_lists.append(tuple(int(x) for x in kh[base + RC.H_URA: base + RC.H_URA + nura]))
            for s in range(4):
                real[s] += int(kh[base + RC.H_DELTA + s])
            ws.append((int(A["seat"][j, p]), A["hand"][j, p].astype(np.int64).tolist(), A["meld"][j, p].astype(np.int64).tolist(),
                       int(A["nmeld"][j, p]), int(A["win"][j, p]), fl))
        if not ok:
            continue
        k = int(A["nd"][j])
        if not nuras:
            st["no_riichi_winner"] += 1                   # 只有非立直的和了者记了里宝（天凤的双响）：没有里宝节点
            continue
        if any(n != k for n in nuras):
            st["k_mismatch"] += 1
            continue
        if len(ura_lists) == 2 and ura_lists[0] != ura_lists[1]:
            st["ura_tiles_bad"] += 1
            continue
        tiles = ura_lists[0]
        if any(t < 0 or t > 36 for t in tiles):
            st["ura_tiles_bad"] += 1
            continue
        n37 = k_uran[j].astype(int)
        cnt_t = np.zeros(37, int)
        for t in tiles:
            cnt_t[t] += 1
        if (cnt_t > n37).any():
            st["ura_tiles_bad"] += 1
            continue
        round_no = int(kh[RC.KH_BAKAZE]) * 4 + int(kh[RC.KH_KYOKU]) - 1
        rm = int(k_rm[j])
        jobs.append((j, round_no, int(kh[RC.KH_HONBA]), int(kh[RC.KH_KYOTAKU]), int(A["nacc"][j]), int(kh[RC.KH_OYA]),
                     [int(x) for x in kh[RC.KH_SCORE0:RC.KH_SCORE0 + 4]], tuple(s for s in range(4) if (rm >> s) & 1), ws,
                     bool(int(A["seat"][j, 0]) == int(A["target"][j, 0])), int(A["target"][j, 0]), k, n37.tolist(),
                     int(kh[RC.KH_BAKAZE]), [int(x) for x in A["dora"][j, :k]], tiles, tuple(real)))
    stats.update(st)
    stats["jobs"] = len(jobs)
    ctx = mp.get_context("fork")
    results = []
    with ctx.Pool(procs) as pool:
        for r in pool.imap(_work, jobs, chunksize=256):
            results.append(r)
    sta = np.array([r[1] for r in results], np.int64) if results else np.zeros(0, np.int64)
    for code, name in ((ST_YAKUMAN, "yakuman_skipped"), (ST_MODEL_FAIL, "model_fail_skipped"), (ST_UNSEEN, "unseen_lt_k"),
                       (ST_NOT_IN_SUPPORT, "not_in_support"), (ST_EXCEPTION, "exception")):
        stats[name] = int((sta == code).sum())
    good = [r for r in results if r[1] == ST_OK]
    stats["ok_rows"] = len(good)
    stats["delta_equals_real"] = int(sum(1 for r in good if r[4]))
    if not good:
        return dict(rows=np.zeros(0, np.int64), L=np.zeros((0, 4, 4), np.float32), ref=np.zeros(0, np.int64),
                    nrc=np.zeros(0, np.int64), pts=np.zeros((0, 4), np.float32), stats=stats)
    arrs = [r[2] for r in good]
    lens = np.array([len(a) for a in arrs], np.int64)
    Aall = np.concatenate(arrs, axis=0)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    act_global = offs + np.array([r[3] for r in good], np.int64)
    N = len(Aall)
    M = np.zeros((N, 4, 4), np.float64)
    nonend = Aall[:, 1] == 0
    X = np.empty((int(nonend.sum()), 8), np.float32)
    X[:, 0:4] = Aall[nonend, 2:6]
    X[:, 4:8] = Aall[nonend, 6:10]
    M[nonend] = GT.g_of_states(gname, X, device=device)
    end_rows = np.nonzero(~nonend)[0]
    if len(end_rows):
        M[end_rows] = GT.terminal_matrix(Aall[end_rows, 2:6].astype(np.int64))
    prob = Aall[:, 0]
    Mexp = np.add.reduceat((prob[:, None] * M.reshape(N, 16)), offs, axis=0).reshape(-1, 4, 4)
    Mact = M[act_global]
    L = (Mact - Mexp).astype(np.float32)
    Pexp = np.add.reduceat(prob[:, None] * Aall[:, 10:14], offs, axis=0)
    Lp = Aall[act_global, 10:14] - Pexp
    Lp = (Lp - Lp.mean(axis=1, keepdims=True)).astype(np.float32)                 # 四个座位的修正项合计为 0
    good_j = np.array([r[0] for r in good], np.int64)
    rows = cand[good_j]
    # 模型的实际结果的下一状态与牌谱里真实的下一局状态是否一致
    cols = _kyoku_arrays(yd)
    last_of_game = (yd.g["kyoku_hi"] - 1)
    is_last = np.isin(rows, last_of_game)
    nxt = np.minimum(rows + 1, len(cols["bakaze"]) - 1)
    real_state = np.stack([cols["bakaze"][nxt] * 4 + cols["kyoku"][nxt] - 1, cols["honba"][nxt], cols["kyotaku"][nxt],
                           cols["oya"][nxt], cols["score0"][nxt], cols["score1"][nxt], cols["score2"][nxt],
                           cols["score3"][nxt]], axis=1).astype(np.int64)
    Aact = Aall[act_global]
    enum_state = np.concatenate([Aact[:, 2:6], Aact[:, 6:10]], axis=1).astype(np.int64)
    same = (enum_state == real_state).all(axis=1) & (Aact[:, 1] == 0) & ~is_last
    gi_of_row = np.searchsorted(klo, rows, side="right") - 1
    ranks = yd.gt["ranks"][gi_of_row].astype(np.int64)
    end_ok = (Aact[:, 1] == 1) & is_last & (Aact[:, 2:6].astype(np.int64) == ranks).all(axis=1)
    stats["actual_state_equals_real"] = int((same | end_ok).sum())
    stats["actual_state_differs"] = int((~(same | end_ok)).sum())
    ref = A["seat"][good_j, 0].astype(np.int64)
    rm = k_rm[good_j].astype(np.int64)
    pop = np.array([bin(int(m)).count("1") for m in rm], np.int64)
    nrc = np.clip(pop - ((rm >> ref) & 1), 0, 2)
    stats["seconds"] = round(time.time() - t0, 1)
    if log:
        log(f"ura: {stats}")
    return dict(rows=rows, L=L, ref=ref, nrc=nrc, pts=Lp, stats=stats)
