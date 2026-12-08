# -*- coding: utf-8 -*-
"""总控（2026-12-07）：玉之间这批数据是“随机抽对局”，还是“围着一批账号收对局”。
成品把玉之间的记录按“每个对局以同样的概率被收进来”（比例 p ≈ 0.13）换算成完整记录。
如果实际是围着一批账号收（这些账号的对局全收，别人只在和他们同桌时才被收进来），换算就不成立，
而且普通账号被收进来的对局都是“和那批账号同桌”的对局，对手不是他平时的对手。
检验：把账号按抽到的对局数分成“多”（≥ T 个）与“少”。
  q = 座位记录里属于“多”的比例。四个座位若互不相关，一个对局里至少有一个“多”的比例应为 1 − (1 − q)^4，
  “多”的个数应服从二项分布。围着账号收的话，几乎每个对局都至少有一个“多”。
只用 2024-08-19 以前的玉之间座位表，王座之间并排作对照。只输出汇总数。"""
import os
import glob
import numpy as np
import polars as pl
from math import comb

H = os.path.expanduser
for room in ("jade", "throne"):
    s = pl.concat([pl.read_parquet(f, columns=["game_id", "date", "account_id"]) for f in sorted(glob.glob(H(f"~/riichiskill/ms/catalog/seats/{room}-20*.parquet")))])
    if room == "jade":
        s = s.filter(pl.col("date") <= pl.date(2024, 8, 19))
    s = s.with_columns(pl.len().over("account_id").alias("n"))
    ng = s["game_id"].n_unique()
    print(f"\n===== {room}：{ng:,} 个对局，{s['account_id'].n_unique():,} 个账号 =====")
    na = s.group_by("account_id").agg(pl.len().alias("n"))["n"].to_numpy()
    print("每个账号的对局数分位：中位 %d，90%% %d，99%% %d，99.9%% %d，最多 %d；对局数最多的 100 个账号占全部座位记录 %.1f%%，最多的 1,000 个占 %.1f%%" % (
        np.median(na), np.quantile(na, 0.9), np.quantile(na, 0.99), np.quantile(na, 0.999), na.max(), np.sort(na)[-100:].sum() / na.sum() * 100, np.sort(na)[-1000:].sum() / na.sum() * 100))
    for T in (50, 100, 200, 500, 1000):
        g = s.with_columns((pl.col("n") >= T).alias("h")).group_by("game_id").agg(pl.col("h").sum().alias("k"), pl.len().alias("m")).filter(pl.col("m") == 4)
        k = g["k"].to_numpy()
        q = k.sum() / (4 * len(k))
        obs = [np.mean(k == i) for i in range(5)]
        exp = [comb(4, i) * q ** i * (1 - q) ** (4 - i) for i in range(5)]
        print(f"  对局数 ≥ {T} 的账号占座位记录 {q:.1%}；一个对局里这种账号的个数 0 / 1 / 2 / 3 / 4：实际 " + " / ".join(f"{x:.1%}" for x in obs) + "；互不相关时 " + " / ".join(f"{x:.1%}" for x in exp))
