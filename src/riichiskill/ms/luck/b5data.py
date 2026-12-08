"""MS-5 的数据句柄：A 通道（用 MS-4 的 MsYear 与对局表，只读）与 B 通道（玉之间旧格式）的对局表、截断成绩所需的 pre_rank / pre_pts。

B 通道对局表（~/riichiskill/ms/runs/ms5/gtab/games_B-jade-<年>.npz，首次调用时由重放缓存与目录库算出）：每个缓存里的对局一行
  keep      参与本任务：缓存状态为 0、各小局 err 为 0、目录库有四个座位且 pre_rank 是 1..4 的排列、pre_pts 都不缺、目录库小局数与缓存相同、
            由 pre_pts 重算的名次（同分座位号小者靠前）与目录库 pre_rank 相同、第一个小局是东一局、亲家是 0 号座位、四家都是 25000 点
  era       庄家第一摸的时期：B 通道全为 0（指定牌）；2026-12-07 起按流格式判定（data.game_eras(fmt="B")），此前按整局判定（fine.kyoku_eras），结果相同
  fold      MS-4 的两折散列（common.fold_of，对任何 game_id 都有定义；B 通道的对局两折的网络都没见过）
  pre_rank  (n,4) 名次 1..4（目录库座位表；最后一个小局开局时）；pre_pts (n,4) 点数
  klo/khi   小局行区间；game_id (n,) 字节串
B5Year 的属性与 MsYear / luck2.prep.YearData 相同（yc、yf、gt、g、n_games、cnt、year、chunk_ranges），因此 luck2.prep.run_chunk3 与 b5apply 可以直接用。
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from riichiskill.feats import YearFeats
from riichiskill.ms.luck import common as C4
from riichiskill.ms.luck import data as D4
from riichiskill.ms.replay import common as CM
from riichiskill.ms.replay import store
from riichiskill.value.perms import ranks_from_points

from . import b5common as C


def pre_arrays(room: str, year: int, ids) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """目录库座位表里的 pre_rank、pre_pts：(n,4) int8（缺为 0）、(n,4) float64（缺为 NaN）、(n,) 四个座位是否齐全。ids：缓存里的对局编号（顺序即对局序号）。"""
    sv = pa.array(list(ids), pa.string())
    st = pq.read_table(C.CATALOG / "seats" / f"{room}-{int(year)}.parquet", columns=["game_id", "seat", "pre_rank", "pre_pts"])
    gi = pc.fill_null(pc.index_in(st["game_id"], value_set=sv), -1).to_numpy()
    seat = st["seat"].to_numpy().astype(np.int64)
    ok = (gi >= 0) & (seat >= 0) & (seat < 4)
    n = len(ids)
    pre_rank = np.zeros((n, 4), np.int8)
    pre_pts = np.full((n, 4), np.nan)
    nseat = np.zeros(n, np.int64)
    pr = pc.fill_null(st["pre_rank"], 0).to_numpy().astype(np.int8)
    pp = pc.fill_null(st["pre_pts"].cast(pa.float64()), float("nan")).to_numpy()
    pre_rank[gi[ok], seat[ok]] = pr[ok]
    pre_pts[gi[ok], seat[ok]] = pp[ok]
    np.add.at(nseat, gi[ok], 1)
    return pre_rank, pre_pts, nseat == 4


def trunc_valid(pre_rank: np.ndarray, pre_pts: np.ndarray) -> np.ndarray:
    """(n,) pre_rank 是 1..4 的排列、pre_pts 都有限，且由 pre_pts 重算的名次与 pre_rank 相同。"""
    perm = (np.sort(pre_rank.astype(np.int64), axis=1) == np.arange(1, 5)[None, :]).all(axis=1)
    fin = np.isfinite(pre_pts).all(axis=1)
    ok = perm & fin
    rec = np.zeros_like(pre_rank, dtype=np.int64)
    if ok.any():
        rec[ok] = ranks_from_points(np.where(fin[ok][:, None], pre_pts[ok], 0).astype(np.int64)).astype(np.int64) + 1
    return ok & (rec == pre_rank.astype(np.int64)).all(axis=1)


# ---------------------------------------------------------------------------------------------------------------
# B 通道
# ---------------------------------------------------------------------------------------------------------------
def b_cache(year: int):
    return store.open_year("jade", int(year), CM.CACHE_ROOT_B)


def _bgt_path(year: int):
    return C.run_dir("gtab") / f"games_B-jade-{int(year)}.npz"


def build_b_table(year: int) -> dict:
    yc = b_cache(year)
    ids = list(yc.game_ids)
    n = len(ids)
    klo = yc.g["kyoku_lo"].astype(np.int64)
    khi = yc.g["kyoku_hi"].astype(np.int64)
    status = yc.g["status"]
    kt = yc.kyoku_table(["err", "bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3", "nkan"])
    col = {c: kt.column(c).to_numpy() for c in kt.column_names}
    has = khi > klo
    bad_err = np.zeros(n, bool)
    if n:
        s = np.add.reduceat((col["err"] != 0).astype(np.int64), np.minimum(klo, len(col["err"]) - 1))
        bad_err = (s > 0) & has
    first = np.minimum(klo, len(col["err"]) - 1)
    first_ok = (has & (col["bakaze"][first] == 0) & (col["kyoku"][first] == 1) & (col["honba"][first] == 0)
                & (col["kyotaku"][first] == 0) & (col["oya"][first] == 0)
                & (col["score0"][first] == 25000) & (col["score1"][first] == 25000)
                & (col["score2"][first] == 25000) & (col["score3"][first] == 25000))
    pre_rank, pre_pts, seats4 = pre_arrays("jade", year, ids)
    tv = trunc_valid(pre_rank, pre_pts)
    sv = pa.array(ids, pa.string())
    cg = pq.read_table(C.CATALOG / "games" / f"jade-{int(year)}.parquet", columns=["game_id", "n_kyoku"])
    gj = pc.fill_null(pc.index_in(cg["game_id"], value_set=sv), -1).to_numpy()
    cnk = np.full(n, -1, np.int64)
    okc = gj >= 0
    cnk[gj[okc]] = cg["n_kyoku"].to_numpy().astype(np.int64)[okc]
    keep = (status == 0) & (~bad_err) & seats4 & tv & (cnk == (khi - klo)) & first_ok
    era = D4.game_eras(yc, fmt="B")                       # 旧格式：庄家第一摸一律是转换时指定的牌（全为 0）
    # 缓存里最后一个小局开局时的点数与目录库 pre_pts 是否一致（核对）
    last = np.maximum(khi - 1, 0)
    sc = np.stack([col[f"score{i}"][last] for i in range(4)], axis=1).astype(np.float64)
    pre_mismatch = (keep[:, None] & (sc != pre_pts)).any(axis=1)
    kan_k = np.zeros(n, np.int32)
    kcum = np.concatenate([[0], np.cumsum(col["nkan"] > 0)])
    kan_k = (kcum[khi] - kcum[klo]).astype(np.int32)
    return dict(keep=keep, era=era, fold=C4.folds_of(ids), pre_rank=pre_rank, pre_pts=np.where(np.isfinite(pre_pts), pre_pts, 0).astype(np.int32),
                klo=klo, khi=khi, game_id=np.array(ids, dtype="S48"), n_total=np.int64(n), n_kan_kyoku=kan_k,
                n_status_bad=np.int64((status != 0).sum()), n_err=np.int64(bad_err.sum()), n_seats_bad=np.int64((~seats4).sum()),
                n_trunc_bad=np.int64((seats4 & ~tv).sum()), n_kyoku_mismatch=np.int64((cnk != (khi - klo)).sum()),
                n_first_bad=np.int64((~first_ok).sum()), n_pre_mismatch=np.int64(pre_mismatch.sum()))


def b_game_table(year: int, force: bool = False) -> dict:
    p = _bgt_path(year)
    if p.exists() and not force:
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}
    out = build_b_table(year)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(p)
    return out


class B5Year:
    """B 通道一个年份（玉之间）的缓存、特征与对局表的句柄。属性与 luck2.prep.YearData / MsYear 相同。"""

    channel = "B"
    room = "jade"

    def __init__(self, year: int, need_feats: bool = True):
        self.year = int(year)
        self.yc = b_cache(year)
        self.yf = YearFeats(self.year, root=str(C.B_FEATS / "jade"), cache=self.yc) if need_feats else None
        self.gt = b_game_table(year)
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


class A5Year(D4.MsYear):
    """A 通道（MS-4 的 MsYear）加上截断成绩所需的 pre_rank、pre_pts（目录库座位表）与本任务的整局标志。"""

    channel = "A"

    def __init__(self, room: str, year: int, need_feats: bool = True):
        super().__init__(room, year, need_feats)
        ids = list(self.yc.game_ids)
        self.pre_rank, self.pre_pts, seats4 = pre_arrays(room, year, ids)
        self.trunc_ok = trunc_valid(self.pre_rank, self.pre_pts)
        # A 通道的 keep 已含终局名次的核对；截断成绩另要求 pre_* 一致（几乎全部满足）
        self.use = self.gt["keep"] & self.trunc_ok


def open_year(channel: str, room: str, year: int, need_feats: bool = True):
    return A5Year(room, year, need_feats) if channel == "A" else B5Year(year, need_feats)


# ---------------------------------------------------------------------------------------------------------------
# 植入错误“开杠之后的节点照算”的 A 通道对照：把杠宝牌指示牌事件改成内核不认识的事件类型，内核就看不到杠宝牌指示牌（与旧格式一致）：
# 没有杠宝牌指示牌节点，未见牌里仍含杠宝牌指示牌那张牌，宝牌数不含杠宝牌。事件个数、下标都不变，特征缓存照用。
# ---------------------------------------------------------------------------------------------------------------
EV_MASKED = 99


class _MaskedEvents:
    def __init__(self, ev):
        from riichiskill.luck2 import kernel as K
        self._ev = ev
        self._dora = int(K.EV_DORA)

    def __getitem__(self, sl):
        a = np.array(self._ev[sl])
        a[a[:, 0] == self._dora, 0] = EV_MASKED
        return a

    def __len__(self):
        return len(self._ev)

    @property
    def shape(self):
        return self._ev.shape


class _MaskedYc:
    def __init__(self, yc):
        self._yc = yc
        self.events = _MaskedEvents(yc.events)

    def __getattr__(self, name):
        return getattr(self._yc, name)


def mask_dora(yd):
    """A5Year 的浅拷贝，重放缓存 yc 的事件里杠宝牌指示牌事件改成 EV_MASKED。"""
    import copy
    out = copy.copy(yd)
    out.yc = _MaskedYc(yd.yc)
    return out


def game_ids_str(gt: dict) -> np.ndarray:
    return gt["game_id"].astype(str)
