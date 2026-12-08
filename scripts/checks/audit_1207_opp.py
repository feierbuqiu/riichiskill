# -*- coding: utf-8 -*-
"""总控（2026-12-07）：两件方法上没有处理过的事，量一下有多大。只用王座之间（记录完整），只输出汇总数。
一、对手强弱。成品把“修正后成绩的平均”当作账号的水平，没有扣掉“他碰到的对手强不强”。
    做法：每个账号在每一个对局里的对手，各取“去掉这一局之后”的修正后平均，按同样记录长度的人群收缩成后验均值；
    三个对手的平均记作这一局的对手水平 O。
    (1) 逐局回归：自己这一局的修正后得分 对 O（同时放进自己去掉这一局后的后验均值）；
    (2) 账号层：至少 500 个半庄的账号，各自全部对局的平均对手水平在账号之间的标准差、与自己水平的相关；
        “斜率 × 平均对手水平”的方差占这批账号真实差距的多少；
    (3) 各年参加对局的人的平均水平（按座位记录加权）。
二、昵称当账号会不会把不同的人并成一个。
    (1) 同一个对局里同一个账号编号出现在两个以上座位的对局数；
    (2) 一个账号一天打的对局数：超过 30、40、50 个的“账号 × 天”有多少（一个半庄约半小时）。"""
import os
import glob
import numpy as np
import polars as pl

H = os.path.expanduser
W = np.array([135, 65, -5, -240], float)
S2 = 12064.0
seats = pl.concat([pl.read_parquet(f, columns=["game_id", "date", "seat", "account_id", "final_pts"]) for f in sorted(glob.glob(H("~/riichiskill/ms/catalog/seats/throne-20*.parquet")))])
cor = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(H("~/riichiskill/ms/runs/ms4/corrections/A1_throne_*.parquet")))])
j = cor.join(seats, on=["game_id", "seat"], how="inner")
rk = j["final_rank"].to_numpy()
y = W[rk - 1] + np.ceil((j["final_pts"].to_numpy() - 25000) / 1000.0)
L = np.zeros(len(j))
for k in ("start", "deal", "ind", "draw", "ura"):
    L += sum(W[i] * j[f"{k}_r{i + 1}"].to_numpy() for i in range(4)) + j[f"{k}_pts"].to_numpy()
j = j.select("game_id", "date", "seat", "account_id").with_columns(pl.Series("c", y - L))
j = j.with_columns(pl.len().over("game_id").alias("ns")).filter(pl.col("ns") == 4)
j = j.with_columns(pl.len().over("account_id").alias("n"), pl.col("c").sum().over("account_id").alias("s"))
print(f"王座之间：{len(j):,} 个座位记录，{j['game_id'].n_unique():,} 个对局，{j['account_id'].n_unique():,} 个账号")

# 人群表：按记录长度分档的均值与真实方差
acc = j.group_by("account_id").agg(pl.len().alias("n"), pl.col("c").mean().alias("m"))
edges = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 100000])
n_a, m_a = acc["n"].to_numpy(), acc["m"].to_numpy()
b_a = np.searchsorted(edges, n_a, side="right") - 1
mu, V = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
for b in range(len(edges) - 1):
    g = b_a == b
    if g.sum() < 20:
        mu[b], V[b] = mu[b - 1], V[b - 1]
        continue
    w = n_a[g]
    mu[b] = np.sum(w * m_a[g]) / w.sum()
    V[b] = max(np.mean((m_a[g] - mu[b]) ** 2 - S2 / n_a[g]), 0.0)
V = np.maximum(V, 1.0)
print("记录长度档（下限）：", edges[:-1].tolist())
print("人群均值：", np.round(mu, 1).tolist())
print("真实方差：", np.round(V, 1).tolist())

n, s, c = j["n"].to_numpy().astype(float), j["s"].to_numpy(), j["c"].to_numpy()
n1 = n - 1
bb = np.clip(np.searchsorted(edges, np.maximum(n1, 1), side="right") - 1, 0, len(mu) - 1)
loo = np.where(n1 > 0, (s - c) / np.maximum(n1, 1), 0.0)
sh = np.where(n1 > 0, V[bb] / (V[bb] + S2 / np.maximum(n1, 1)), 0.0)
post = mu[bb] + sh * (loo - mu[bb])
j = j.with_columns(pl.Series("post", post))
j = j.with_columns(((pl.col("post").sum().over("game_id") - pl.col("post")) / 3.0).alias("O"))
O, P = j["O"].to_numpy(), j["post"].to_numpy()
X = np.column_stack([np.ones(len(c)), O - O.mean(), P - P.mean()])
beta = np.linalg.lstsq(X, c, rcond=None)[0]
gid = j["game_id"].to_numpy()
ug, gi = np.unique(gid, return_inverse=True)
rng = np.random.default_rng(5)
bs = []
order = np.argsort(gi, kind="stable")
Xs, cs = X[order].reshape(-1, 4, 3), c[order].reshape(-1, 4)
for _ in range(200):
    k = rng.integers(0, len(Xs), len(Xs))
    bs.append(np.linalg.lstsq(Xs[k].reshape(-1, 3), cs[k].reshape(-1), rcond=None)[0])
bs = np.array(bs)
print(f"\n一(1) 逐局回归：对手水平的系数 {beta[1]:+.3f} [{np.quantile(bs[:, 1], 0.025):+.3f}, {np.quantile(bs[:, 1], 0.975):+.3f}]；自己水平的系数 {beta[2]:+.3f} [{np.quantile(bs[:, 2], 0.025):+.3f}, {np.quantile(bs[:, 2], 0.975):+.3f}]")
print(f"      对手水平 O 在逐局之间的标准差 {O.std():.2f}")

a2 = j.group_by("account_id").agg(pl.len().alias("n"), pl.col("O").mean().alias("Ob"), pl.col("c").mean().alias("m"), pl.col("date").min().alias("d0"), pl.col("date").max().alias("d1"))
for lo in (200, 500, 1000, 2000):
    g = a2.filter(pl.col("n") >= lo)
    ob, m, nn = g["Ob"].to_numpy(), g["m"].to_numpy(), g["n"].to_numpy()
    Vt = max(np.mean((m - m.mean()) ** 2 - S2 / nn), 1e-9)
    adj = beta[1] * (ob - ob.mean())
    Vadj = max(np.mean((m - adj - (m - adj).mean()) ** 2 - S2 / nn), 1e-9)
    print(f"一(2) 至少 {lo} 个半庄的 {len(g):,} 个账号：平均对手水平的标准差 {ob.std():.2f}，与自己平均成绩的相关 {np.corrcoef(ob, m)[0, 1]:+.3f}；"
          f"系数 × 平均对手水平 的方差 {adj.var():.2f}，这批账号的真实差距方差 {Vt:.2f}（占 {adj.var() / Vt:.1%}）；扣掉对手项之后的真实差距方差 {Vadj:.2f}；"
          f"扣之前与扣之后的账号排序相关 {np.corrcoef(m, m - adj)[0, 1]:.4f}，扣与不扣相差超过 1 分的账号 {np.mean(np.abs(adj) > 1):.1%}，超过 2 分的 {np.mean(np.abs(adj) > 2):.1%}")
yr = j.with_columns(pl.col("date").dt.year().alias("yr")).group_by("yr").agg(pl.len().alias("rows"), pl.col("post").mean().alias("lvl"), pl.col("c").mean().alias("cm")).sort("yr")
print("一(3) 各年参加对局的人的平均水平（后验均值按座位记录平均）与修正后成绩平均：")
for r in yr.iter_rows():
    print(f"      {r[0]}：座位记录 {r[1]:,}，平均水平 {r[2]:+.2f}，修正后成绩平均 {r[3]:+.2f}")

print("\n二(1) 同一个对局里同一个账号编号占两个以上座位：")
for room in ("throne", "jade"):
    s2 = pl.concat([pl.read_parquet(f, columns=["game_id", "date", "account_id"]) for f in sorted(glob.glob(H(f"~/riichiskill/ms/catalog/seats/{room}-20*.parquet")))])
    if room == "jade":
        s2 = s2.filter(pl.col("date") <= pl.date(2024, 8, 19))
    d = s2.group_by("game_id").agg(pl.len().alias("k"), pl.col("account_id").n_unique().alias("u"))
    print(f"      {room}：对局 {len(d):,}，其中有重复账号编号的 {int((d['u'] < d['k']).sum()):,} 个")
    if room == "throne":
        pd_ = s2.group_by(["account_id", "date"]).agg(pl.len().alias("g"))
        gg = pd_["g"].to_numpy()
        print(f"二(2) 王座之间“账号 × 天”共 {len(gg):,} 个；一天超过 30 个对局的 {int((gg > 30).sum()):,}，超过 40 个的 {int((gg > 40).sum()):,}，超过 50 个的 {int((gg > 50).sum()):,}，最多 {int(gg.max())} 个；"
              f"涉及的账号数（超过 40 个的）{pd_.filter(pl.col('g') > 40)['account_id'].n_unique()}")
