# -*- coding: utf-8 -*-
"""总控（2026-12-07）：独立核对“玉之间 2024-08-20 起昵称与座位对不上”。
只用目录库的座位表（game_id、date、seat、account_id、pre_rank、pre_pts），不用周末那套脚本，不看 2025、2026 年。
一、按时间段、按座位：老账号（2021 年底以前就出现过的账号）所占比例、账号编号的平均值。记法正常时四个座位应当相同。
二、按时间段：同一个账号在这一段里的对局按先后编号，单数位置与双数位置的截断成绩平均值在账号之间的相关（只取这一段里至少 40 个对局的账号）。
    昵称与座位对得上时这个相关是正的（成绩里有实力）；对不上时是 0。
三、跨段：账号在 2023 年的截断成绩平均值，与它在后面各段的平均值的相关。
只输出汇总数。"""
import os
import glob
import numpy as np
import polars as pl

W = np.array([0, 125, 60, -5, -195], float)
fs = sorted(glob.glob(os.path.expanduser("~/riichiskill/ms/catalog/seats/jade-20*.parquet")))
df = pl.concat([pl.read_parquet(f, columns=["game_id", "date", "seat", "account_id", "pre_rank", "pre_pts"]) for f in fs])
df = df.filter(pl.col("pre_rank").is_between(1, 4))
first = df.group_by("account_id").agg(pl.col("date").min().alias("first"))
df = df.join(first, on="account_id")
y = W[df["pre_rank"].to_numpy()] + np.ceil((df["pre_pts"].to_numpy() - 25000) / 1000.0)
df = df.with_columns(pl.Series("y", y), (pl.col("first") < pl.date(2022, 1, 1)).alias("old"))
print(f"玉之间座位表：{len(df):,} 行，日期 {df['date'].min()} 到 {df['date'].max()}")

D = pl.date
periods = [("2023 全年", D(2023, 1, 1), D(2023, 12, 31)), ("2024-01-01 到 04-30", D(2024, 1, 1), D(2024, 4, 30)), ("2024-05-01 到 07-31", D(2024, 5, 1), D(2024, 7, 31)),
           ("2024-08-01 到 08-19", D(2024, 8, 1), D(2024, 8, 19)), ("2024-08-20 到 08-31", D(2024, 8, 20), D(2024, 8, 31)), ("2024-09-01 到 10-31", D(2024, 9, 1), D(2024, 10, 31)),
           ("2024-11-01 到 12-31", D(2024, 11, 1), D(2024, 12, 31)), ("2024-08-20 到 12-31", D(2024, 8, 20), D(2024, 12, 31))]

print("\n一、按座位：老账号比例（%）与账号编号平均值")
print("时间段 | 对局数 | 老账号比例 座位0 / 1 / 2 / 3 | 座位3 ÷ 座位0 | 账号编号平均 座位0 / 1 / 2 / 3")
for name, a, b in periods:
    s = df.filter(pl.col("date").is_between(a, b))
    g = s.group_by("seat").agg(pl.col("old").mean().alias("old"), pl.col("account_id").mean().alias("aid"), pl.len().alias("n")).sort("seat")
    o, i = g["old"].to_numpy(), g["aid"].to_numpy()
    print(f"{name} | {int(g['n'][0]):,} | " + " / ".join(f"{x * 100:.1f}" for x in o) + f" | {o[3] / o[0]:.3f} | " + " / ".join(f"{x:,.0f}" for x in i))

print("\n按天看 2024-08-14 到 08-26：老账号比例 座位3 ÷ 座位0")
s = df.filter(pl.col("date").is_between(D(2024, 8, 14), D(2024, 8, 26)))
g = s.group_by(["date", "seat"]).agg(pl.col("old").mean().alias("old"), pl.len().alias("n")).sort(["date", "seat"])
for d in g["date"].unique().sort():
    r = g.filter(pl.col("date") == d)
    o = r["old"].to_numpy()
    print(f"  {d}：对局 {int(r['n'][0]):,}，座位3 ÷ 座位0 = {o[3] / o[0]:.3f}，四个座位 " + " / ".join(f"{x * 100:.1f}" for x in o))

print("\n二、同一段内单数位置与双数位置的相关（至少 40 个对局的账号）")
rng = np.random.default_rng(7)


def half(s, minn=40):
    s = s.sort(["account_id", "date", "game_id"]).with_columns(pl.int_range(pl.len()).over("account_id").alias("k"))
    a = s.group_by("account_id").agg(pl.len().alias("n"), pl.col("y").filter(pl.col("k") % 2 == 0).mean().alias("e"), pl.col("y").filter(pl.col("k") % 2 == 1).mean().alias("o")).filter(pl.col("n") >= minn)
    e, o = a["e"].to_numpy(), a["o"].to_numpy()
    r = np.corrcoef(e, o)[0, 1]
    bs = []
    for _ in range(400):
        j = rng.integers(0, len(e), len(e))
        bs.append(np.corrcoef(e[j], o[j])[0, 1])
    return len(e), float(a["n"].median()), r, np.quantile(bs, 0.025), np.quantile(bs, 0.975)


for name, a, b in periods:
    s = df.filter(pl.col("date").is_between(a, b))
    n, med, r, lo, hi = half(s)
    if n >= 100:
        print(f"  {name}：账号 {n:,}（对局数中位 {med:.0f}），相关 {r:+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("\n三、2023 年的平均截断成绩（至少 60 个对局）与后面各段平均值（至少 30 个对局）的相关")
base = df.filter(pl.col("date").is_between(D(2023, 1, 1), D(2023, 12, 31))).group_by("account_id").agg(pl.len().alias("n0"), pl.col("y").mean().alias("m0")).filter(pl.col("n0") >= 60)
for name, a, b in periods[1:]:
    s = df.filter(pl.col("date").is_between(a, b)).group_by("account_id").agg(pl.len().alias("n1"), pl.col("y").mean().alias("m1")).filter(pl.col("n1") >= 30)
    j = base.join(s, on="account_id")
    if len(j) < 100:
        continue
    x, z = j["m0"].to_numpy(), j["m1"].to_numpy()
    r = np.corrcoef(x, z)[0, 1]
    bs = [np.corrcoef(x[k], z[k])[0, 1] for k in (rng.integers(0, len(x), len(x)) for _ in range(400))]
    print(f"  {name}：账号 {len(j):,}，相关 {r:+.3f} [{np.quantile(bs, 0.025):+.3f}, {np.quantile(bs, 0.975):+.3f}]")

print("\n四、成品用的玉之间逐半庄表")
g = pl.read_parquet(os.path.expanduser("~/riichiskill/ms/runs/ind1/jade_games.parquet"), columns=["acc", "date"])
print(f"  {len(g):,} 行、{g['acc'].n_unique():,} 个账号，日期列最大值 {g['date'].max()}（19954 = 2024-08-19）")
