"""DEC-1 第一步：按年份生成座位级打法计数表 ~/riichiskill/runs/dec1/seat_stats/<年>.parquet。

一个年份一个文件（断点续做以年份为单位：已有文件的年份跳过；先写 <年>.parquet.tmp，写完改名）。
每行一个 (game_id, seat)；列 = schema.NAMES 里的计数列 + 第 7 组（rank、dan、rate、final_pts，来自目录库 seats 表，
dan 与 rate 是赛前的值）+ game_status（重放缓存里的对局状态，0 为正常）。不含账号、不含日期。
"""
from __future__ import annotations

import os
import time

import numpy as np
import polars as pl

from riichiskill.feats.reader import YearFeats, _fill_range
from riichiskill.replay import consts as RC
from riichiskill.replay.cache import YearCache

from . import schema as S
from .kernel import seat_stats_chunk

HOME = os.path.expanduser("~/riichiskill")
SEAT_ROOT = os.path.join(HOME, "runs", "dec1", "seat_stats")
CATALOG = os.path.join(HOME, "catalog")
CHUNK_GAMES = 1024

# 计数列之外写进每年文件的列：(列名, 组, 类型, 定义)。组 7 = 名次、赛前段位、R 值（任务单的第 7 组）；组 0 = 对局状态码。
EXTRA_COLUMNS = [
    ("game_status", 0, "i2", "重放缓存里这个半庄的状态码：0 = 重放全部通过，否则为第一个错误码"),
    ("rank", 7, "i1", "本座位这个半庄的最终名次 1–4（目录库 seats.rank）"),
    ("dan", 7, "i1", "赛前段位编号（目录库 seats.dan，开局时牌谱里记的值）"),
    ("rate", 7, "f8", "赛前 R 值（目录库 seats.rate，开局时牌谱里记的值）"),
    ("final_pts", 7, "i4", "本座位这个半庄的终局点数（目录库 seats.final_pts）"),
]


class BuildError(RuntimeError):
    pass


def year_path(year: int, root: str | None = None) -> str:
    return os.path.join(root or SEAT_ROOT, f"{int(year)}.parquet")


def year_done(year: int, root: str | None = None) -> bool:
    return os.path.exists(year_path(year, root))


# 目录库 ryuukyoku.kind（取自牌谱原文的 type 属性）→ 重放缓存的结果码。
# 重放缓存按状态分类：牌山摸完时的流局一律记为荒牌平局。于是“最后一张牌被三家同时和了”（ron3）和
# “第四次开杠后牌山恰好摸完”（kan4）之类的中途流局被记成了荒牌。ry_n / ry_tenpai 以目录库的 kind 为准，这里改回来。
_RY_CODE = {"ron3": RC.RES_SANCHAHOU, "kan4": RC.RES_SUUKAIKAN, "kaze4": RC.RES_SUUFON, "reach4": RC.RES_SUUCHA,
            "yao9": RC.RES_KYUUSHU, "nm": RC.RES_NAGASHI}


def ry_override(year: int, yc: YearCache):
    """目录库里 kind 不是 exhaust 的流局小局：返回 (全年小局下标（升序）, 结果码)。是否真的需要改，在 chunk_arrays 里看缓存的结果码。"""
    ry = pl.read_parquet(os.path.join(CATALOG, "ryuukyoku", f"{year}.parquet"), columns=["game_id", "kyoku", "kind"])
    ry = ry.filter(pl.col("kind") != "exhaust")
    gi = pl.DataFrame({"game_id": pl.Series(yc.game_ids, dtype=pl.String),
                       "k_lo": np.asarray(yc.g["kyoku_lo"], np.int64),
                       "k_hi": np.asarray(yc.g["kyoku_hi"], np.int64)})
    ry = ry.join(gi, on="game_id", how="inner")
    ry = ry.filter(pl.col("kyoku") < (pl.col("k_hi") - pl.col("k_lo")))
    idx = (ry["k_lo"] + ry["kyoku"].cast(pl.Int64)).to_numpy()
    code = np.array([_RY_CODE[k] for k in ry["kind"].to_list()], np.int32)
    o = np.argsort(idx, kind="stable")
    return idx[o].astype(np.int64), code[o]


def chunk_arrays(yc: YearCache, yf: YearFeats, c0: int, c1: int, ovr=None):
    """半庄 [c0, c1) 的内核输入（全部换成这一批自己的下标）。"""
    g = yc.g
    e0, e1 = int(g["ev_lo"][c0]), int(g["ev_hi"][c1 - 1])
    m0, m1 = int(g["meld_lo"][c0]), int(g["meld_hi"][c1 - 1])
    k0, k1 = int(g["kyoku_lo"][c0]), int(g["kyoku_hi"][c1 - 1])
    ev = np.array(yc.events[e0:e1])
    meld = np.array(yc.melds[m0:m1]) if m1 > m0 else np.zeros((0, 8), np.uint8)
    kh = yc.kyoku_headers(k0, k1)
    if ovr is not None:
        oi, oc = ovr
        lo_, hi_ = np.searchsorted(oi, [k0, k1])
        for j in range(int(lo_), int(hi_)):
            r = int(oi[j]) - k0
            if kh[r, RC.KH_RESULT] == RC.RES_EXHAUSTIVE:
                kh[r, RC.KH_RESULT] = int(oc[j])
    kh[:, RC.KH_EV_LO] -= e0
    kh[:, RC.KH_EV_HI] -= e0
    kh[:, RC.KH_MELD_LO] -= m0
    kh[:, RC.KH_MELD_HI] -= m0
    dense = np.array(yf.dense[e0:e1])
    start = np.array(yf.start[k0:k1])
    n = e1 - e0
    mk = np.zeros((n, 4), np.int64)
    dr = np.zeros((n, 4), np.int64)
    _fill_range(np.asarray(yf.side), np.asarray(yf.side_index), np.asarray(yf.kyoku_ev), e0, e1, k0, mk, dr)
    gk_lo = np.asarray(g["kyoku_lo"][c0:c1], np.int64) - k0
    gk_hi = np.asarray(g["kyoku_hi"][c0:c1], np.int64) - k0
    return ev, meld, kh, dense, start, mk, dr, gk_lo, gk_hi


def run_chunk(yc: YearCache, yf: YearFeats, c0: int, c1: int, ovr=None) -> np.ndarray:
    ev, meld, kh, dense, start, mk, dr, gk_lo, gk_hi = chunk_arrays(yc, yf, c0, c1, ovr)
    out = np.zeros((c1 - c0, 4, S.NCOL), np.int32)
    seat_stats_chunk(ev, meld, kh, dense, start, mk, dr, gk_lo, gk_hi, out)
    return out


def _check_contiguous(yc: YearCache) -> None:
    g = yc.g
    for a, b in (("ev_lo", "ev_hi"), ("meld_lo", "meld_hi"), ("kyoku_lo", "kyoku_hi")):
        if not np.array_equal(g[a][1:], g[b][:-1]):
            raise BuildError(f"{yc.year}：半庄的 {a}/{b} 区间不连续")


def seats_frame(year: int) -> pl.DataFrame:
    return pl.read_parquet(os.path.join(CATALOG, "seats", f"{year}.parquet"),
                           columns=["game_id", "seat", "rank", "dan", "rate", "final_pts"])


def build_year(year: int, root: str | None = None, chunk_games: int = CHUNK_GAMES, force: bool = False,
               log=print) -> dict:
    root = root or SEAT_ROOT
    os.makedirs(root, exist_ok=True)
    path = year_path(year, root)
    if os.path.exists(path) and not force:
        return dict(year=year, skipped=True)
    t0 = time.time()
    yc = YearCache(year)
    yf = YearFeats(year, cache=yc)
    _check_contiguous(yc)
    ng = yc.n_games
    nrow = ng * 4
    cols = {}
    for name, dt in zip(S.NAMES, S.DTYPE):
        cols[name] = np.zeros(nrow, S.COL_DTYPE_NP[dt])
    ovr = ry_override(year, yc)
    for c0 in range(0, ng, chunk_games):
        c1 = min(ng, c0 + chunk_games)
        out = run_chunk(yc, yf, c0, c1, ovr)
        r0, r1 = c0 * 4, c1 * 4
        for j, (name, dt) in enumerate(zip(S.NAMES, S.DTYPE)):
            v = out[:, :, j].reshape(-1)
            if dt == "i2":
                if v.max(initial=0) > 32767 or v.min(initial=0) < -32768:
                    raise BuildError(f"{year}：列 {name} 超出 int16")
            cols[name][r0:r1] = v
    gid_unique = pl.Series("game_id", yc.game_ids, dtype=pl.String)
    game_ids = gid_unique.gather(pl.Series(np.repeat(np.arange(ng, dtype=np.int64), 4), dtype=pl.Int64))
    seat = np.tile(np.arange(4, dtype=np.int8), ng)
    status = np.repeat(np.asarray(yc.g["status"], np.int16), 4)
    df = pl.DataFrame({"game_id": game_ids, "seat": pl.Series(seat, dtype=pl.Int8)})
    df = df.with_columns([pl.Series(n, cols[n]) for n in S.NAMES])
    df = df.with_columns(pl.Series("game_status", status))
    sf = seats_frame(year).with_columns(pl.col("seat").cast(pl.Int8))
    n_before = df.height
    df = df.join(sf, on=["game_id", "seat"], how="left", maintain_order="left")
    if df.height != n_before or df["rank"].null_count() > 0:
        raise BuildError(f"{year}：与目录库 seats 表对不上（行数 {df.height}/{n_before}，缺名次 {df['rank'].null_count()}）")
    tmp = path + ".tmp"
    df.write_parquet(tmp, compression="zstd", compression_level=6)
    os.replace(tmp, path)
    dt_ = time.time() - t0
    info = dict(year=year, skipped=False, games=ng, rows=nrow, seconds=round(dt_, 1),
                size_mb=round(os.path.getsize(path) / 2 ** 20, 1), skipped_kyoku=int(cols["n_skip"].sum() // 4),
                events=int(yc.meta["events"]))
    log(f"seat_stats {year} 完成：{info}")
    return info
