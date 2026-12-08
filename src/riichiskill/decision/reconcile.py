"""座位级打法计数表与目录库对账（DEC-1 第一步验收）。

按 (game_id, seat) 逐行比较下面这些量：我们从重放缓存数出来的值 与 目录库 hora / kyoku / ryuukyoku 表独立得出的值。
  n_kyoku        = 目录库 kyoku 表里该对局的行数
  agari          = hora 表里 winner == 座位 的行数
  agari_tsumo / agari_ron  = 其中 is_tsumo 为真 / 为假的行数
  houju          = hora 表里不重复的 (kyoku, loser == 座位) 且 非自摸 的个数
  houju_hora     = hora 表里 loser == 座位 且非自摸的行数
  riichi_ok      = kyoku 表 riichi_seats 列里出现该座位的次数
  ry_n           = ryuukyoku 表里 kind == 'exhaust' 的行数（每个座位相同）
  ry_tenpai      = 上述行里该座位的 tenpai 标志为真的行数
  tsumoed        = 自摸和了的小局里，座位不是和了者的小局数
  agari_val_sum  = hora 表里 winner == 座位 的 points 之和（牌型点数，不含本场与供托）
  houju_val_sum  = hora 表里 loser == 座位（非自摸）的 points 之和
  agari_riichi   = hora 表里 winner == 座位 且 riichi 标志为真的行数
"""
from __future__ import annotations

import os

import polars as pl

from . import schema as S
from .build import CATALOG, SEAT_ROOT, year_path

QUANTITIES = ["n_kyoku", "agari", "agari_tsumo", "agari_ron", "houju", "houju_hora", "riichi_ok", "ry_n", "ry_tenpai",
              "tsumoed", "agari_val_sum", "houju_val_sum", "agari_riichi"]


def catalog_expected(year: int, keys: pl.DataFrame) -> pl.DataFrame:
    """keys：只含 game_id、seat 的表（seat_stats 里的全部座位）。返回 keys 加上 QUANTITIES 各列的期望值。"""
    gids = keys.select("game_id").unique()
    ho = pl.read_parquet(os.path.join(CATALOG, "hora", f"{year}.parquet"),
                         columns=["game_id", "kyoku", "winner", "loser", "is_tsumo", "points", "riichi"])
    ho = ho.join(gids, on="game_id", how="semi")
    ky = pl.read_parquet(os.path.join(CATALOG, "kyoku", f"{year}.parquet"),
                         columns=["game_id", "kyoku", "is_tsumo", "winner_mask", "n_agari", "riichi_seats"])
    ky = ky.join(gids, on="game_id", how="semi")
    ry = pl.read_parquet(os.path.join(CATALOG, "ryuukyoku", f"{year}.parquet"),
                         columns=["game_id", "kyoku", "kind", "tenpai0", "tenpai1", "tenpai2", "tenpai3"])
    ry = ry.join(gids, on="game_id", how="semi").filter(pl.col("kind") == "exhaust")

    base = keys.select(["game_id", "seat"]).with_columns(pl.col("seat").cast(pl.Int64))

    def agg(df: pl.DataFrame, by_seat_col: str, name: str, how) -> pl.DataFrame:
        return df.group_by(["game_id", by_seat_col]).agg(how.alias(name)).rename({by_seat_col: "seat"}).with_columns(
            pl.col("seat").cast(pl.Int64))

    ho = ho.with_columns(pl.col("winner").cast(pl.Int64), pl.col("loser").cast(pl.Int64))
    ron = ho.filter(~pl.col("is_tsumo"))
    parts = [
        agg(ho, "winner", "agari", pl.len()),
        agg(ho.filter(pl.col("is_tsumo")), "winner", "agari_tsumo", pl.len()),
        agg(ron, "winner", "agari_ron", pl.len()),
        agg(ron.unique(subset=["game_id", "kyoku", "loser"]), "loser", "houju", pl.len()),
        agg(ron, "loser", "houju_hora", pl.len()),
        agg(ho, "winner", "agari_val_sum", pl.col("points").sum()),
        agg(ron, "loser", "houju_val_sum", pl.col("points").sum()),
        agg(ho.filter(pl.col("riichi")), "winner", "agari_riichi", pl.len()),
    ]
    # riichi_ok：kyoku.riichi_seats 展开
    rs = ky.select(["game_id", "riichi_seats"]).explode("riichi_seats").drop_nulls("riichi_seats").with_columns(
        pl.col("riichi_seats").cast(pl.Int64))
    parts.append(agg(rs, "riichi_seats", "riichi_ok", pl.len()))
    # n_kyoku：该对局 kyoku 表的行数，四个座位相同
    nk = ky.group_by("game_id").agg(pl.len().alias("n_kyoku"))
    # ry_n、ry_tenpai
    ryn = ry.group_by("game_id").agg(pl.len().alias("ry_n"))
    ryt = []
    for s in range(4):
        ryt.append(ry.group_by("game_id").agg(pl.col(f"tenpai{s}").sum().alias("ry_tenpai")).with_columns(
            pl.lit(s, pl.Int64).alias("seat")))
    ryt = pl.concat(ryt)
    # tsumoed：自摸和了的小局，非和了座位各 +1
    tk = ho.filter(pl.col("is_tsumo")).select(["game_id", "kyoku", "winner"])
    seats4 = pl.DataFrame({"seat": [0, 1, 2, 3]}, schema={"seat": pl.Int64})
    tsu = tk.join(seats4, how="cross").filter(pl.col("seat") != pl.col("winner")).group_by(["game_id", "seat"]).agg(
        pl.len().alias("tsumoed"))

    out = base
    for p in parts:
        out = out.join(p, on=["game_id", "seat"], how="left")
    out = out.join(nk, on="game_id", how="left").join(ryn, on="game_id", how="left")
    out = out.join(ryt, on=["game_id", "seat"], how="left").join(tsu, on=["game_id", "seat"], how="left")
    return out.with_columns([pl.col(q).fill_null(0).cast(pl.Int64) for q in QUANTITIES])


def reconcile_year(year: int, root: str | None = None) -> dict:
    """返回 {量: dict(rows, mismatch_rows, sum_ours, sum_catalog, sum_abs_diff)}。"""
    path = year_path(year, root or SEAT_ROOT)
    mine = pl.read_parquet(path, columns=["game_id", "seat"] + QUANTITIES + ["n_skip"])
    mine = mine.with_columns(pl.col("seat").cast(pl.Int64))
    exp = catalog_expected(year, mine.select(["game_id", "seat"]))
    j = mine.join(exp, on=["game_id", "seat"], how="inner", suffix="_cat")
    if j.height != mine.height:
        raise RuntimeError(f"{year}: 对账时行数对不上 {j.height} vs {mine.height}")
    res = {}
    for q in QUANTITIES:
        d = (pl.col(q).cast(pl.Int64) - pl.col(q + "_cat"))
        r = j.select(
            (d != 0).sum().alias("mismatch_rows"),
            pl.col(q).cast(pl.Int64).sum().alias("sum_ours"),
            pl.col(q + "_cat").sum().alias("sum_catalog"),
            d.abs().sum().alias("sum_abs_diff"),
        ).row(0)
        res[q] = dict(rows=j.height, mismatch_rows=int(r[0]), sum_ours=int(r[1]), sum_catalog=int(r[2]),
                      sum_abs_diff=int(r[3]))
    res["_n_skip_rows"] = int((mine["n_skip"] > 0).sum())
    return res
