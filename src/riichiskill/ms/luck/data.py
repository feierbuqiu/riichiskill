"""A 通道一个（房间，年份）的数据句柄与对局表。

对局表（~/riichiskill/ms/runs/ms4/gtab/games_<房间>-<年份>.npz，由本模块首次调用时从重放缓存与目录库算出）：每个缓存里的对局一行
  keep   bool   参与本任务：缓存状态为 0、各小局 err 为 0、目录库有四个座位且名次是 0..3 的排列、目录库小局数与缓存相同、
                由终局点数重算的名次（同分座位号小者靠前）与目录库名次相同、第一个小局是东一局、亲家是 0 号座位、四家都是 25000 点
  era    int8   庄家第一摸的时期：0 = 转换工具指定的牌，1 = 真实摸牌，2 = 切换当天（2023-05-24，keep 为假）；
                只按对局日期判定（riichiskill.ms.replay.fine.era_of_game_id）。2026-12-07 以前用整局判定（kyoku_eras），已停用
  fold   int8   两折交叉拟合的折号（common.fold_of）
  val    bool   验证用对局（common.is_val，训练折里另留约 5%）
  ranks  int8 (n,4)  各座位终局名次 0..3（0 = 一位）；pts int32 (n,4) 终局点数
  klo/khi int64  小局行区间（缓存的整年行号）；game_id (n,) 字节串
MsYear 对外的属性与 riichiskill.luck2.prep.YearData 相同（yc、yf、gt、g、n_games、cnt、year、chunk_ranges），
因此 luck2.prep.run_chunk3 与本任务的评价函数都可以直接用。
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from riichiskill.feats import YearFeats
from riichiskill.ms.replay.fine import ERA_UNSURE, eras_for_ids
from riichiskill.replay import consts as RC
from riichiskill.replay.cache import YearCache
from riichiskill.value.perms import ranks_from_points

from . import common as C


def room_cache(room: str, year: int) -> YearCache:
    return YearCache(int(year), root=str(C.A_REPLAY / room))


def _gt_path(room: str, year: int):
    return C.run_dir("gtab") / f"games_{C.ry_name(room, year)}.npz"


def game_eras(yc: YearCache, batch_games: int = 60000, fmt: str = "A") -> np.ndarray:
    """每个对局的庄家第一摸时期：0 指定牌、1 真实摸牌、2 切换当天（2023-05-24，不参与）。
    2026-12-07 起只按对局编号的日期与流格式判定（fine.era_of_game_id），不看任何一张牌；此前的整局判定（fine.kyoku_eras）会用到后面小局的牌。
    fmt：缓存的流格式。B 通道（旧格式）一律是指定牌，调用方必须传 fmt="B"。batch_games 不再使用，留着是为了调用方式不变。"""
    return eras_for_ids(yc.game_ids, fmt)


def build_game_table(room: str, year: int) -> dict:
    yc = room_cache(room, year)
    ids = list(yc.game_ids)
    n = len(ids)
    klo = yc.g["kyoku_lo"].astype(np.int64)
    khi = yc.g["kyoku_hi"].astype(np.int64)
    status = yc.g["status"]
    kt = yc.kyoku_table(["err", "bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    col = {c: kt.column(c).to_numpy() for c in kt.column_names}
    has = khi > klo
    bad_err = np.zeros(n, bool)
    if n:
        s = np.add.reduceat((col["err"] != 0).astype(np.int64), np.minimum(klo, len(col["err"]) - 1))
        bad_err = (s > 0) & has
    # 第一个小局
    first = np.minimum(klo, len(col["err"]) - 1)
    first_ok = (has & (col["bakaze"][first] == 0) & (col["kyoku"][first] == 1) & (col["honba"][first] == 0)
                & (col["kyotaku"][first] == 0) & (col["oya"][first] == 0)
                & (col["score0"][first] == 25000) & (col["score1"][first] == 25000)
                & (col["score2"][first] == 25000) & (col["score3"][first] == 25000))
    name = C.ry_name(room, year)
    sv = pa.array(ids, pa.string())
    st = pq.read_table(C.CATALOG / "seats" / f"{name}.parquet", columns=["game_id", "seat", "rank", "final_pts"])
    gi = pc.fill_null(pc.index_in(st["game_id"], value_set=sv), -1).to_numpy()
    seat = st["seat"].to_numpy().astype(np.int64)
    rank = pc.fill_null(st["rank"], 0).to_numpy().astype(np.int64)
    pts = pc.fill_null(st["final_pts"], 0).to_numpy().astype(np.int64)
    ok = (gi >= 0) & (seat >= 0) & (seat < 4)
    ranks = np.full((n, 4), -1, np.int64)
    ptsg = np.zeros((n, 4), np.int64)
    nseat = np.zeros(n, np.int64)
    ranks[gi[ok], seat[ok]] = rank[ok] - 1
    ptsg[gi[ok], seat[ok]] = pts[ok]
    np.add.at(nseat, gi[ok], 1)
    valid_perm = (np.sort(ranks, axis=1) == np.arange(4)).all(axis=1) & (nseat == 4)
    cg = pq.read_table(C.CATALOG / "games" / f"{name}.parquet", columns=["game_id", "n_kyoku"])
    gj = pc.fill_null(pc.index_in(cg["game_id"], value_set=sv), -1).to_numpy()
    cnk = np.full(n, -1, np.int64)
    okc = gj >= 0
    cnk[gj[okc]] = cg["n_kyoku"].to_numpy().astype(np.int64)[okc]
    recomputed = ranks_from_points(ptsg).astype(np.int64)
    rank_mismatch = valid_perm & (recomputed != ranks).any(axis=1)
    era = game_eras(yc)
    # 切换当天的对局无法事先判定庄家第一摸是不是随机节点，整局不参与（按日期决定，不依赖任何结果）
    keep = (status == 0) & (~bad_err) & valid_perm & (cnk == (khi - klo)) & (~rank_mismatch) & first_ok & (era != ERA_UNSURE)
    out = dict(keep=keep, era=era, fold=C.folds_of(ids), val=C.vals_of(ids),
               ranks=np.where(keep[:, None], ranks, 0).astype(np.int8), pts=ptsg.astype(np.int32), klo=klo, khi=khi,
               game_id=np.array(ids, dtype="S48"), n_total=np.int64(n),
               n_status_bad=np.int64((status != 0).sum()), n_err=np.int64(bad_err.sum()),
               n_not_perm=np.int64((~valid_perm).sum()), n_kyoku_mismatch=np.int64((valid_perm & (cnk != (khi - klo))).sum()),
               n_rank_mismatch=np.int64(rank_mismatch.sum()), n_first_bad=np.int64((~first_ok).sum()),
               n_era_unsure=np.int64((era == ERA_UNSURE).sum()))
    return out


def game_table(room: str, year: int, force: bool = False) -> dict:
    p = _gt_path(room, year)
    if p.exists() and not force:
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}
    out = build_game_table(room, year)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(p)
    return out


class MsYear:
    """一个（房间，年份）的缓存、特征与对局表的句柄。属性与 luck2.prep.YearData 相同。"""

    def __init__(self, room: str, year: int, need_feats: bool = True):
        self.room = room
        self.year = int(year)
        self.yc = room_cache(room, year)
        self.yf = YearFeats(self.year, root=str(C.A_FEATS / room), cache=self.yc) if need_feats else None
        self.gt = game_table(room, year)
        self.g = self.yc.g
        self.n_games = self.yc.n_games
        assert len(self.gt["keep"]) == self.n_games
        self.cnt = (self.g["kyoku_hi"] - self.g["kyoku_lo"]).astype(np.int64)
        self.era = self.gt["era"]

    def chunk_ranges(self, games_per_chunk: int = 1500, mask: np.ndarray | None = None):
        out = []
        for a in range(0, self.n_games, games_per_chunk):
            b = min(a + games_per_chunk, self.n_games)
            if mask is not None and not mask[a:b].any():
                continue
            out.append((a, b))
        return out

    def triple_ron_kyoku_rows(self) -> np.ndarray:
        """三家和了（缓存只保留两个和了者）的小局的整年行号。"""
        import json
        with open(C.A_REPLAY / self.room / str(self.year) / "ms_meta.json", encoding="utf-8") as f:
            m = json.load(f)
        pos = {g: i for i, g in enumerate(self.yc.game_ids)}
        rows = []
        for gid, k in m.get("triple_ron_kyoku", []):
            gi = pos.get(gid)
            if gi is not None and k < int(self.cnt[gi]):
                rows.append(int(self.g["kyoku_lo"][gi]) + int(k))
        return np.array(sorted(rows), np.int64)


def kyoku_state_arrays(yc: YearCache) -> dict:
    """整年小局的状态列（G 的输入）：bakaze、kyoku、honba、kyotaku、oya、score0..3（numpy）。"""
    kt = yc.kyoku_table(["bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    return {c: kt.column(c).to_numpy() for c in kt.column_names}
