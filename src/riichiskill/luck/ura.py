"""里宝修正项（精确，不用拟合）。

立直者和了、里宝指示牌翻开之前，点数变动由里宝番数决定；里宝指示牌是从当时的全视野未见牌里不放回抽出的 k 枚（k = 已翻宝牌指示牌数）。
修正项 = G(实际结果之后的状态) − Σ_结果 概率 × G(该结果之后的状态)，
“结果之后的状态”用 scoring.transition.next_kyoku 由假设的点数变动推出：下一局起始状态，或者对局结束（取真实排列的独热向量，
假设的结果可能改变名次）。里宝番数相同、点数变动相同的结果合并；实际结果的 G 取自同一次枚举。

不参与的小局（修正项记 0，不影响无偏性）：和了者里有役满手牌的小局（里宝对役满不起作用，双响里另一家的里宝抽取这里也不算），
以及枚举结果与牌谱记录对不上的小局（统计后在报告里列出）。
"""
from __future__ import annotations

import multiprocessing as mp
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from riichiskill.replay import consts as RC
from riichiskill.scoring.transition import AGARI, GameEnd, KyokuResult, KyokuState, next_kyoku, rules_for_game
from riichiskill.scoring.ura import UraWinner, enumerate_ura, hand_counts34

from . import common as C
from . import gtab as GT
from .prep import YearData, run_chunk

HORA_COLS = ["game_id", "kyoku", "seq", "dealer", "winner", "loser", "is_tsumo", "pao", "honba", "sticks", "fu", "han",
             "han_ura", "yakuman_ids", "riichi", "dora_ind_t37", "hand_t37", "meld_codes", "delta0", "delta1",
             "delta2", "delta3"]

CALIB = False               # 置为 True 时，ura_year 另外返回每个小局里宝番数合计的预测分布摘要（56_ura_calibration.py 用；不影响修正项）

ST_OK = 0
ST_NOT_IN_SUPPORT = 1       # 实际的里宝番数不在枚举结果里
ST_DELTA_MISMATCH = 2       # 实际里宝番数对应的点数变动与牌谱不符
ST_EXCEPTION = 3
ST_UNSEEN = 4               # 未见牌不足 k 枚（内核数据异常）


def _work(job):
    """一个小局的枚举。返回 (序号, 状态, 结果数组 (m, 10), 实际结果的行号)。数组列：概率、种类（0 下一局 1 终局）、
    种类 0：局序号、本场、供托、亲家、四家点数；种类 1：四家名次 0..3 与 4 个 0。"""
    (j, gid, round_no, honba0, sticks0, dealer, pts, riichi_seats, ws, is_tsumo, loser, honba_h, sticks_h, k, n37,
     actual_ura, actual_delta) = job
    try:
        winners = [UraWinner(winner=w[0], hand34=hand_counts34(w[6], w[7]), han_without_ura=w[2] - w[3], fu=w[1],
                             pao=w[5], riichi=bool(w[4])) for w in ws]
        if sum(n37) < k:
            return j, ST_UNSEEN, None, -1
        outs = enumerate_ura(winners, k=k, unseen37=n37, dealer=dealer, is_tsumo=is_tsumo, loser=loser, honba=honba_h,
                             sticks=sticks_h, exact=False)
        groups = {}
        act_delta = None
        for o in outs:
            groups[o.delta] = groups.get(o.delta, 0.0) + o.prob
            if o.ura_han == actual_ura:
                act_delta = o.delta
        if act_delta is None:
            return j, ST_NOT_IN_SUPPORT, None, -1
        if tuple(act_delta) != tuple(actual_delta):
            return j, ST_DELTA_MISMATCH, None, -1
        rules = rules_for_game(gid)
        state = KyokuState(round_no, honba0, sticks0, dealer, tuple(pts))
        wseats = tuple(w[0] for w in ws)
        rows = np.zeros((len(groups), 10), np.float64)
        act_i = -1
        for i, (d, p) in enumerate(groups.items()):
            res = next_kyoku(state, KyokuResult(AGARI, tuple(d), tuple(riichi_seats), wseats), rules)
            rows[i, 0] = p
            if isinstance(res, GameEnd):
                rows[i, 1] = 1
                rows[i, 2:6] = [r - 1 for r in res.ranks]
            else:
                rows[i, 1] = 0
                rows[i, 2:6] = [res.round_no, res.honba, res.sticks, res.dealer]
                rows[i, 6:10] = res.points
            if d == act_delta:
                act_i = i
        extra = None
        if CALIB:
            # 每个和了小局里宝番数合计 T（各和了者之和）的预测分布：均值、方差、实际值、实际值之下的累积概率、实际值的概率、k
            tdist = {}
            for o in outs:
                t = int(sum(o.ura_han))
                tdist[t] = tdist.get(t, 0.0) + o.prob
            ta = int(sum(actual_ura))
            e = sum(t * p for t, p in tdist.items())
            v = sum(t * t * p for t, p in tdist.items()) - e * e
            extra = (e, v, ta, sum(p for t, p in tdist.items() if t < ta), tdist.get(ta, 0.0), k)
        return j, ST_OK, rows, act_i, extra
    except Exception:       # noqa: BLE001  枚举异常的小局记 0
        return j, ST_EXCEPTION, None, -1


def ura_year(yd: YearData, game_sel: np.ndarray, gname: str, procs: int = 6, chunk_games: int = 3000,
             device: str = "cuda", log=None) -> dict:
    """某一年里 game_sel（对局上的布尔数组，会再与 keep 相与）的里宝修正项。
    返回 dict(rows=整年小局行号, L=(n,4,4) float32, stats=dict)。"""
    t0 = time.time()
    year = yd.year
    keep = yd.gt["keep"] & game_sel
    t = pq.read_table(C.CATALOG / "hora" / f"{year}.parquet", columns=HORA_COLS)
    gp = pc.fill_null(pc.index_in(t["game_id"], value_set=pa.array(yd.yc.game_ids, pa.string())), -1).to_numpy()
    kyoku = t["kyoku"].to_numpy().astype(np.int64)
    gp0 = np.where(gp >= 0, gp, 0)
    ok = (gp >= 0) & keep[gp0] & (kyoku < yd.cnt[gp0])
    krow = np.where(ok, yd.g["kyoku_lo"][gp0] + kyoku, -1)
    riichi = t["riichi"].to_numpy(zero_copy_only=False).astype(bool)
    no_yk = pc.list_value_length(t["yakuman_ids"]).to_numpy() == 0
    q_all = np.unique(krow[ok & riichi & no_yk])
    q_yk = np.unique(krow[ok & ~no_yk])
    qual = np.setdiff1d(q_all, q_yk)
    stats = dict(year=year, riichi_groups=len(q_all), skipped_yakuman_groups=len(np.intersect1d(q_all, q_yk)))
    sel_idx = np.nonzero(ok & np.isin(krow, qual))[0]
    seq = t["seq"].to_numpy()[sel_idx].astype(np.int64)
    order = np.lexsort((seq, krow[sel_idx]))
    sel_idx = sel_idx[order]
    sub = t.take(pa.array(sel_idx)).to_pydict()
    krow_s = krow[sel_idx]
    # 每个小局的和了者行区间
    starts = np.concatenate([[0], np.nonzero(np.diff(krow_s))[0] + 1]) if len(krow_s) else np.zeros(0, np.int64)
    ends = np.concatenate([starts[1:], [len(krow_s)]]) if len(krow_s) else np.zeros(0, np.int64)
    assert (krow_s[starts] == qual).all()
    # 小局级的量：配牌、和了时的未见牌、立直成立集合
    nq = len(qual)
    q_n37 = np.zeros((nq, 37), np.int16)
    q_rm = np.zeros(nq, np.int8)
    q_ok = np.zeros(nq, np.int8)
    q_state = np.zeros((nq, 9), np.int64)       # 局序号、本场、供托、亲家、四家点数
    need_games = np.zeros(yd.n_games, bool)
    gq = np.searchsorted(yd.g["kyoku_lo"], qual, side="right") - 1
    need_games[gq] = True
    for gi0, gi1 in yd.chunk_ranges(chunk_games, mask=need_games):
        out = run_chunk(yd, gi0, gi1, sample_q=0, need_feats=False, game_sel=need_games[gi0:gi1])
        lo = np.searchsorted(qual, out["k_lo"])
        hi = np.searchsorted(qual, out["k_hi"])
        if hi > lo:
            loc = qual[lo:hi] - out["k_lo"]
            q_n37[lo:hi] = out["k_uran"][loc]
            q_rm[lo:hi] = out["k_reachmask"][loc]
            q_ok[lo:hi] = out["k_ok"][loc]
            kh = out["kh"][loc]
            q_state[lo:hi, 0] = kh[:, RC.KH_BAKAZE] * 4 + kh[:, RC.KH_KYOKU] - 1
            q_state[lo:hi, 1] = kh[:, RC.KH_HONBA]
            q_state[lo:hi, 2] = kh[:, RC.KH_KYOTAKU]
            q_state[lo:hi, 3] = kh[:, RC.KH_OYA]
            q_state[lo:hi, 4:8] = kh[:, RC.KH_SCORE0:RC.KH_SCORE0 + 4]
    stats["kernel_not_ok"] = int((q_ok == 0).sum())
    # 任务清单
    gids = yd.yc.game_ids
    jobs = []
    for j in range(nq):
        if not q_ok[j]:
            continue
        a, b = int(starts[j]), int(ends[j])
        ws = []
        dsum = [0, 0, 0, 0]
        actual = []
        for i in range(a, b):
            ws.append((sub["winner"][i], sub["fu"][i], sub["han"][i], sub["han_ura"][i], bool(sub["riichi"][i]),
                       sub["pao"][i], sub["hand_t37"][i], sub["meld_codes"][i]))
            actual.append(sub["han_ura"][i] if sub["riichi"][i] else 0)
            for s in range(4):
                dsum[s] += sub[f"delta{s}"][i]
        k = len(sub["dora_ind_t37"][a])
        rm = int(q_rm[j])
        jobs.append((j, gids[int(gq[j])], int(q_state[j, 0]), int(q_state[j, 1]), int(q_state[j, 2]),
                     int(q_state[j, 3]), [int(x) for x in q_state[j, 4:8]], tuple(s for s in range(4) if (rm >> s) & 1),
                     ws, bool(sub["is_tsumo"][a]), sub["loser"][a], sub["honba"][a], sub["sticks"][a], k,
                     q_n37[j].astype(int).tolist(), tuple(actual), tuple(dsum)))
    stats["jobs"] = len(jobs)
    ctx = mp.get_context("fork")
    results = []
    with ctx.Pool(procs) as pool:
        for r in pool.imap(_work, jobs, chunksize=256):
            results.append(r)
    st = np.array([r[1] for r in results], np.int64) if results else np.zeros(0, np.int64)
    for code, name in ((ST_NOT_IN_SUPPORT, "not_in_support"), (ST_DELTA_MISMATCH, "delta_mismatch"),
                       (ST_EXCEPTION, "exception"), (ST_UNSEEN, "unseen_lt_k")):
        stats[name] = int((st == code).sum())
    good = [r for r in results if r[1] == ST_OK]
    stats["ok_rows"] = len(good)
    if not good:
        return dict(rows=np.zeros(0, np.int64), L=np.zeros((0, 4, 4), np.float32), ref=np.zeros(0, np.int64),
                    nrc=np.zeros(0, np.int64), stats=stats)
    arrs = [r[2] for r in good]
    lens = np.array([len(a) for a in arrs], np.int64)
    A = np.concatenate(arrs, axis=0)
    job_pos = np.repeat(np.arange(len(good)), lens)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    act_global = offs + np.array([r[3] for r in good], np.int64)
    # 每个结果的 G
    N = len(A)
    M = np.zeros((N, 4, 4), np.float64)
    nonend = A[:, 1] == 0
    X = np.empty((int(nonend.sum()), 8), np.float32)
    X[:, 0:4] = A[nonend, 2:6]
    X[:, 4:8] = A[nonend, 6:10]
    M[nonend] = GT.g_of_states(gname, X, device=device)
    end_rows = np.nonzero(~nonend)[0]
    if len(end_rows):
        ranks = A[end_rows, 2:6].astype(np.int64)
        M[end_rows] = GT.terminal_matrix(ranks)
    prob = A[:, 0]
    Mexp = np.add.reduceat((prob[:, None] * M.reshape(N, 16)), offs, axis=0).reshape(-1, 4, 4)
    Mact = M[act_global]
    L = (Mact - Mexp).astype(np.float32)
    # 实际结果的下一局状态与牌谱里真实的下一局状态是否一致
    good_j = np.array([r[0] for r in good], np.int64)
    rows = qual[good_j]
    kt = yd.yc.kyoku_table(["bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    cols = {c: kt.column(c).to_numpy() for c in kt.column_names}
    last_of_game = (yd.g["kyoku_hi"] - 1)
    is_last = np.isin(rows, last_of_game)
    nxt = np.minimum(rows + 1, len(cols["bakaze"]) - 1)
    real = np.stack([cols["bakaze"][nxt] * 4 + cols["kyoku"][nxt] - 1, cols["honba"][nxt], cols["kyotaku"][nxt],
                     cols["oya"][nxt], cols["score0"][nxt], cols["score1"][nxt], cols["score2"][nxt],
                     cols["score3"][nxt]], axis=1).astype(np.int64)
    Aact = A[act_global]
    enum_state = np.concatenate([Aact[:, 2:6], Aact[:, 6:10]], axis=1).astype(np.int64)
    same = (enum_state == real).all(axis=1) & (Aact[:, 1] == 0) & ~is_last
    gi_of_row = np.searchsorted(yd.g["kyoku_lo"], rows, side="right") - 1
    end_ok = (Aact[:, 1] == 1) & is_last & (Aact[:, 2:6].astype(np.int64) == yd.gt["ranks"][gi_of_row].astype(np.int64)).all(axis=1)
    stats["actual_state_equals_real"] = int((same | end_ok).sum())
    stats["actual_state_differs"] = int((~(same | end_ok)).sum())
    ref = np.array(sub["winner"], np.int64)[starts][good_j]
    rm = q_rm[good_j].astype(np.int64)
    pop = np.array([bin(int(m)).count("1") for m in rm], np.int64)
    nrc = np.clip(pop - ((rm >> ref) & 1), 0, 2)
    stats["seconds"] = round(time.time() - t0, 1)
    if log:
        log(f"ura {year}: {stats}")
    out = dict(rows=rows, L=L, ref=ref, nrc=nrc, stats=stats)
    if CALIB:
        out["calib"] = np.array([r[4] for r in good], np.float64).reshape(-1, 6)
    return out
