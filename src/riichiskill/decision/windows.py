"""DEC-1 第二步：账号的半庄序列、分块累计、窗口。

账号只通过秘密编号 sid 出现：先用 ~/riichiskill/secret/account_key.parquet 把目录库里的 account_id 换成 sid，之后只用 sid；
不读 accounts 表、不碰名字。本文件产生的“每个账号一行”的表只放在 ~/riichiskill/runs/dec1/step2/ 里。

做法：只取规则类型 169（座位级计数表里有的半庄）、去掉 4 个被排除的半庄、半庄数不少于 GMIN 的账号；
每个账号的半庄按 (seats.date, 年份, 计数表行号) 排序，第 k 个半庄（从 0 数）的序号 ord = k（只用前 CAP = 6000 局）；
每 BLOCK = 100 局为一块（块 b 含序号 [100b, 100b+100)），保存每块的各列合计的累计和 cum[账号, 块边界 0..60, 列]。
窗口 = 若干整块：过去窗 = 前 N 局，未来窗 = 第 N+1…N+M 局，滚动窗口（训练用增广）、split-half 窗口都是整块的并，
窗口合计 = cum[结束边界] − cum[起始边界]。
"""
from __future__ import annotations

import os

import numpy as np
import polars as pl

from . import build
from . import schema as S

HOME = os.path.expanduser("~/riichiskill")
KEY_PATH = os.path.join(HOME, "secret", "account_key.parquet")
STEP2_ROOT = os.path.join(HOME, "runs", "dec1", "step2")
SEG_PATH = os.path.join(STEP2_ROOT, "segments.npz")

BLOCK = 100
CAP = 6000
NBLK = CAP // BLOCK
GMIN = 2200
YEARS = list(range(2009, 2025))
EXCLUDED: list[str] = []  # the paper's data excluded four games here; game identifiers are not released
WIN_N = (200, 500, 1000, 2000, 3000)


def _load_rows(years, log=print) -> pl.DataFrame:
    key = pl.read_parquet(KEY_PATH).select(pl.col("account_id").cast(pl.Int64), pl.col("sid").cast(pl.Int64))
    frames = []
    for y in years:
        ss = pl.read_parquet(build.year_path(y), columns=["game_id", "seat"]).with_row_index("row")
        st = pl.read_parquet(os.path.join(build.CATALOG, "seats", f"{y}.parquet"),
                             columns=["game_id", "date", "seat", "account_id", "dan", "rate", "rank"])
        ss = ss.with_columns(pl.col("seat").cast(pl.Int8))
        st = st.with_columns(pl.col("seat").cast(pl.Int8))
        j = ss.join(st, on=["game_id", "seat"], how="inner")
        if j.height != ss.height:
            raise RuntimeError(f"{y}：计数表与目录库 seats 表的座位行对不上（{j.height} vs {ss.height}）")
        j = j.filter(~pl.col("game_id").is_in(EXCLUDED))
        j = j.with_columns(pl.col("account_id").cast(pl.Int64)).join(key, on="account_id", how="left").drop(
            ["account_id", "game_id"])
        nnull = int(j["sid"].null_count())
        if nnull:
            log(f"{y}：{nnull} 个座位行的账号不在秘密编号表里，已丢弃")
            j = j.drop_nulls("sid")
        frames.append(j.with_columns(pl.lit(y, pl.Int16).alias("year")))
    return pl.concat(frames)


def build_segments(years=YEARS, log=print, path: str = SEG_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = _load_rows(years, log)
    log(f"座位行 {df.height}（已去掉排除的对局）")
    cnt = df.group_by("sid").len()
    log(f"账号 {cnt.height}；半庄数 ≥2000：{int((cnt['len'] >= 2000).sum())}，≥3000：{int((cnt['len'] >= 3000).sum())}，"
        f"≥4000：{int((cnt['len'] >= 4000).sum())}，≥5000：{int((cnt['len'] >= 5000).sum())}，≥6000：{int((cnt['len'] >= 6000).sum())}")
    keep = cnt.filter(pl.col("len") >= GMIN).select("sid")
    df = df.join(keep, on="sid", how="semi").sort(["sid", "date", "year", "row"])
    df = df.with_columns(pl.int_range(pl.len(), dtype=pl.Int64).over("sid").alias("ord"))
    sid = df["sid"].to_numpy()
    ordv = df["ord"].to_numpy()
    year = df["year"].to_numpy()
    row = df["row"].to_numpy().astype(np.int64)
    dan = df["dan"].fill_null(-1).to_numpy().astype(np.float64)
    rate = df["rate"].fill_null(float("nan")).to_numpy().astype(np.float64)
    rank = df["rank"].to_numpy().astype(np.int64)
    del df
    sids, inv = np.unique(sid, return_inverse=True)
    na = len(sids)
    G = np.bincount(inv, minlength=na)
    blk = ordv // BLOCK
    inside = blk < NBLK
    key = inv * NBLK + blk
    blk_n = np.bincount(key[inside], minlength=na * NBLK).reshape(na, NBLK)
    rank_cnt = np.zeros((na, NBLK, 4), np.int64)
    for r in range(1, 5):
        m = inside & (rank == r)
        rank_cnt[:, :, r - 1] = np.bincount(key[m], minlength=na * NBLK).reshape(na, NBLK)
    dan_max = np.full(na * NBLK, -1.0)
    np.maximum.at(dan_max, key[inside], dan[inside])
    dan_max = dan_max.reshape(na, NBLK)
    # 块边界 b（1..NBLK）之前的最后一局（序号 100b−1）开局时的段位与 R 值
    dan_at = np.full((na, NBLK + 1), np.nan)
    rate_at = np.full((na, NBLK + 1), np.nan)
    year_at = np.full((na, NBLK + 1), np.nan)      # 同一局的年份（用来看时代差异，不进任何模型）
    for b in range(1, NBLK + 1):
        m = ordv == BLOCK * b - 1
        dan_at[inv[m], b] = dan[m]
        rate_at[inv[m], b] = rate[m]
        year_at[inv[m], b] = year[m]
    m0 = ordv == 0
    year_at[inv[m0], 0] = year[m0]
    # 各列的分块合计
    blk_sum = np.zeros((na * NBLK, S.NCOL), np.float64)
    for y in years:
        my = (year == y) & inside
        if not my.any():
            continue
        rows_y = row[my]
        key_y = key[my]
        cols = pl.read_parquet(build.year_path(y), columns=S.NAMES)
        for ci, name in enumerate(S.NAMES):
            v = cols[name].to_numpy()[rows_y].astype(np.float64)
            blk_sum[:, ci] += np.bincount(key_y, weights=v, minlength=na * NBLK)
        log(f"{y}：分块合计完成")
    blk_sum = blk_sum.reshape(na, NBLK, S.NCOL)
    cum = np.zeros((na, NBLK + 1, S.NCOL), np.float64)
    cum[:, 1:] = np.cumsum(blk_sum, axis=1)
    del blk_sum
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, sids=sids, G=G, blk_n=blk_n, rank_cnt=rank_cnt, dan_max=dan_max, dan_at=dan_at,
                        rate_at=rate_at, year_at=year_at, cum=cum)
    os.replace(tmp, path)
    log(f"分块累计表已写入 {path}：账号 {na}，块 {NBLK}（每块 {BLOCK} 局）")
    return path


class Segments:
    """分块累计表的读取与窗口查询。窗口用“块边界下标”表示：窗口 [b0, b1) = 序号 [100·b0, 100·b1)。"""

    def __init__(self, path: str = SEG_PATH):
        z = np.load(path)
        self.sids = z["sids"]
        self.G = z["G"]
        self.blk_n = z["blk_n"]
        self.rank_cnt = z["rank_cnt"].astype(np.float64)
        self.rcum = np.zeros((len(self.sids), NBLK + 1, 4))
        self.rcum[:, 1:] = np.cumsum(self.rank_cnt, axis=1)
        self.dan_max = z["dan_max"]
        self.dan_at = z["dan_at"]
        self.rate_at = z["rate_at"]
        self.year_at = z["year_at"]
        self.cum = z["cum"]
        self.n_acc = len(self.sids)

    def eligible(self, gmin: int) -> np.ndarray:
        """半庄数 ≥ gmin 的账号下标。"""
        return np.where(self.G >= gmin)[0]

    def counts(self, acc, b0, b1) -> np.ndarray:
        """窗口各计数列的合计。acc、b0、b1 是同长度的数组（b0、b1 也可以是标量）。"""
        return self.cum[acc, b1] - self.cum[acc, b0]

    def rank_counts(self, acc, b0, b1) -> np.ndarray:
        return self.rcum[acc, b1] - self.rcum[acc, b0]

    def rank_moments(self, acc, b0, b1):
        """窗口内名次的平均、单局样本方差、局数。"""
        rc = self.rank_counts(acc, b0, b1)
        n = rc.sum(axis=-1)
        r = np.arange(1, 5, dtype=np.float64)
        mean = (rc * r).sum(axis=-1) / n
        m2 = (rc * r ** 2).sum(axis=-1) / n
        var = (m2 - mean ** 2) * n / np.maximum(n - 1, 1)
        return mean, var, n

    def max_dan(self, acc, b0, b1) -> np.ndarray:
        acc = np.asarray(acc)
        b0 = np.broadcast_to(np.asarray(b0), acc.shape)
        b1 = np.broadcast_to(np.asarray(b1), acc.shape)
        out = np.full(acc.shape, -1.0)
        for l in range(int((b1 - b0).max())):
            ok = b0 + l < b1
            v = self.dan_max[acc, np.minimum(b0 + l, NBLK - 1)]
            out = np.where(ok, np.maximum(out, v), out)
        return out

    def dan_last(self, acc, b1) -> np.ndarray:
        return self.dan_at[acc, b1]

    def rate_last(self, acc, b1) -> np.ndarray:
        return self.rate_at[acc, b1]

    def windows(self, n_past: int, n_future: int, acc=None, step_blocks: int = 1):
        """所有满足 起点 + n_past + n_future ≤ min(G, CAP) 的 (账号下标, 起始块)；起始块从 0 起每 step_blocks 块一个。"""
        accs = np.arange(self.n_acc) if acc is None else np.asarray(acc)
        nb = (n_past + n_future) // BLOCK
        a_out, s_out = [], []
        for a in accs:
            lim = int(min(self.G[a], CAP)) // BLOCK
            smax = lim - nb
            if smax < 0:
                continue
            ss = np.arange(0, smax + 1, step_blocks)
            a_out.append(np.full(len(ss), a))
            s_out.append(ss)
        if not a_out:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(a_out), np.concatenate(s_out)
