# -*- coding: utf-8 -*-
"""Paper figure data (2026-12-07): weekly seat-linkage diagnostic for the Jade room.

Reads only the Jade seat catalogue (game_id, date, seat, account_id). An account is "old" if it
first appears before 2022-01-01. In correctly linked data the share of old accounts is the same
in all four seats; a seat-assignment defect shows up as a seat-specific drop.
Output: results/paper/jade_seat_linkage_weekly.csv (aggregate counts only; every cell
aggregates thousands of seat records; no account identifiers).
"""
import os
import glob
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "paper", "jade_seat_linkage_weekly.csv")
fs = sorted(glob.glob(os.path.expanduser("~/riichiskill/ms/catalog/seats/jade-20*.parquet")))
df = pl.concat([pl.read_parquet(f, columns=["game_id", "date", "seat", "account_id"]) for f in fs])
first = df.group_by("account_id").agg(pl.col("date").min().alias("first"))
df = df.join(first, on="account_id").with_columns((pl.col("first") < pl.date(2022, 1, 1)).alias("old"))
df = df.filter(pl.col("date").is_between(pl.date(2024, 3, 4), pl.date(2024, 12, 29)))
df = df.with_columns(pl.col("date").dt.truncate("1w").alias("week"))
g = df.group_by(["week", "seat"]).agg(pl.len().alias("n"), pl.col("old").sum().alias("n_old")).sort(["week", "seat"])
w = g.pivot(on="seat", index="week", values=["n", "n_old"]).sort("week")
for s in range(4):
    w = w.with_columns((pl.col(f"n_old_{s}") / pl.col(f"n_{s}")).alias(f"share_old_{s}"))
w = w.with_columns((pl.col("share_old_3") / pl.col("share_old_0")).alias("ratio_seat3_seat0"),
                   ((pl.col("share_old_1") + pl.col("share_old_2")) / 2 / pl.col("share_old_0")).alias("ratio_seat12_seat0"))
w = w.select(["week", "n_0", "share_old_0", "share_old_1", "share_old_2", "share_old_3", "ratio_seat3_seat0", "ratio_seat12_seat0"]).rename({"n_0": "games"})
w.write_csv(OUT)
print(w)
