"""每个年份的对局表与 G 值表。

对局表（games_<年>.npz，RUN_ROOT/gtab/）：重放缓存里该年的每个对局一行，
  keep    bool   参与本任务（规则类型 169、缓存状态为 0、各小局 err 为 0、不在排除清单、目录库名次是 0..3 的排列）
  val     bool   验证集（对局编号哈希）
  ranks   int8 (n, 4)  各座位终局名次 0..3（0 = 一位），取自目录库
  klo/khi int64  小局行区间（缓存的整年行号）
  game_id (n,) 字节串
G 值表（<G>_<年>.npz）：每个小局行
  m_start (n_rows, 4, 4) float32   G(小局开头状态) 的座位 × 名次概率
  m_end   (n_rows, 4, 4) float32   G(小局结束之后的状态)：下一局开头的 G，最后一局取真实排列的独热
同一小局的效用 u = m_end − m_start（座位 × 名次，行和列和都为 0）。
"""
from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from riichiskill.replay.cache import YearCache
from riichiskill.value.grp import load_grp
from riichiskill.value.features import make_states
from riichiskill.value.perms import perm_index, ranks_from_points

from . import common as C


def _gt_path(year: int):
    return C.run_dir("gtab") / f"games_{year}.npz"


def game_table(year: int, force: bool = False) -> dict:
    year = C.check_year(year)
    p = _gt_path(year)
    if p.exists() and not force:
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}
    raise FileNotFoundError(f"{p} 不存在：VAL-3a 只读取 VAL-2 已算好的对局表（不在 VAL-2 的输出目录里重算）")
    yc = YearCache(year)
    gt = yc.games_table()
    ids = gt.column("game_id").to_pylist()
    klo = gt.column("kyoku_lo").to_numpy()
    khi = gt.column("kyoku_hi").to_numpy()
    status = gt.column("status").to_numpy()
    n = len(ids)
    kt = yc.kyoku_table(["err"])
    err = kt.column("err").to_numpy()
    # 每个对局内是否有 err 非零的小局
    bad_err = np.add.reduceat((err != 0).astype(np.int64), klo) > 0 if n else np.zeros(0, bool)
    cg = pq.read_table(C.CATALOG / "games" / f"{year}.parquet",
                       columns=["game_id", "rule_type", "rank0", "rank1", "rank2", "rank3", "n_kyoku",
                                "pts0", "pts1", "pts2", "pts3"])
    cid = cg.column("game_id").to_pylist()
    pos = {g: i for i, g in enumerate(cid)}
    ci = np.array([pos.get(g, -1) for g in ids], np.int64)
    have = ci >= 0
    ci0 = np.where(have, ci, 0)
    rule = np.where(have, cg.column("rule_type").to_numpy()[ci0], -1)
    ranks = np.stack([cg.column(f"rank{i}").to_numpy()[ci0] for i in range(4)], axis=1).astype(np.int64) - 1
    cnk = np.where(have, cg.column("n_kyoku").to_numpy()[ci0], -1)
    pts = np.stack([cg.column(f"pts{i}").to_numpy()[ci0] for i in range(4)], axis=1)
    excl = C.excluded_game_ids()
    bad_excl = np.array([g in excl for g in ids])
    valid_perm = (np.sort(ranks, axis=1) == np.arange(4)).all(axis=1) & have
    keep = (rule == C.RULE_TYPE) & (status == 0) & (~bad_err) & (~bad_excl) & valid_perm & (cnk == (khi - klo))
    recomputed = ranks_from_points(pts).astype(np.int64)
    rank_mismatch = int((keep & (recomputed != ranks).any(axis=1)).sum())
    keep &= ~(recomputed != ranks).any(axis=1)
    val = np.array([C.is_val_game(g) for g in ids])
    out = dict(keep=keep, val=val, ranks=np.where(keep[:, None], ranks, 0).astype(np.int8), klo=klo, khi=khi,
               game_id=np.array(ids, dtype="S40"), n_total=np.int64(n), rank_mismatch=np.int64(rank_mismatch),
               excl_count=np.int64(bad_excl.sum()), err_count=np.int64(bad_err.sum()))
    np.savez(p, **out)
    return out


def _states_from_cache(yc: YearCache) -> np.ndarray:
    kt = yc.kyoku_table(["bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    g = {c: kt.column(c).to_numpy() for c in kt.column_names}
    pts = np.stack([g[f"score{i}"] for i in range(4)], axis=1)
    return make_states(g["bakaze"], g["kyoku"], g["honba"], g["kyotaku"], g["oya"], pts)


def terminal_matrix(ranks: np.ndarray) -> np.ndarray:
    """(n, 4) 各座位名次 0..3 → (n, 4, 4) 独热 M[s, r]。"""
    n = ranks.shape[0]
    m = np.zeros((n, 4, 4), np.float32)
    m[np.arange(n)[:, None], np.arange(4)[None, :], ranks.astype(np.int64)] = 1.0
    return m


def g_tables(year: int, gname: str, force: bool = False, device: str = "cuda", chunk: int = 1 << 20) -> dict:
    year = C.check_year(year)
    p = C.run_dir("gtab") / f"{gname}_{year}.npz"
    if p.exists() and not force:
        z = np.load(p)
        return {k: z[k] for k in z.files}
    raise FileNotFoundError(f"{p} 不存在：VAL-3a 只读取 VAL-2 已算好的 G 值表")
    yc = YearCache(year)
    gtab = game_table(year)
    X = _states_from_cache(yc)
    g = load_grp(gname, cache=True)
    n = X.shape[0]
    m_start = np.empty((n, 4, 4), np.float32)
    for a in range(0, n, chunk):
        m_start[a:a + chunk] = g.seat_rank_probs(X[a:a + chunk], backend="torch", device=device).astype(np.float32)
    klo, khi = gtab["klo"], gtab["khi"]
    m_end = np.empty_like(m_start)
    m_end[:-1] = m_start[1:]
    last = khi - 1
    m_end[last] = terminal_matrix(gtab["ranks"])
    out = dict(m_start=m_start, m_end=m_end)
    np.savez(p, **out)
    return out


def g_of_states(gname: str, X: np.ndarray, device: str = "cuda", chunk: int = 1 << 20) -> np.ndarray:
    """状态数组 (n, 8) → (n, 4, 4) float32 的 G 值（座位 × 名次）。"""
    g = load_grp(gname, cache=True)
    n = X.shape[0]
    out = np.empty((n, 4, 4), np.float32)
    for a in range(0, n, chunk):
        out[a:a + chunk] = g.seat_rank_probs(np.ascontiguousarray(X[a:a + chunk], dtype=np.float32),
                                             backend="torch", device=device).astype(np.float32)
    return out


def row_game_index(gtab: dict) -> np.ndarray:
    """缓存里每个小局行所属的对局序号（0..n−1）。"""
    cnt = (gtab["khi"] - gtab["klo"]).astype(np.int64)
    return np.repeat(np.arange(len(cnt)), cnt)
