# -*- coding: utf-8 -*-
"""总控（2026-12-07）：由封存考试留下的逐（对局，座位）修正表，独立重算两条主结果的方差比。只输出汇总数。
一、王座之间 2026：完整王座规则得分（雀圣二：+135、+65、−5、−240 加素点），修正项 = 五类名次分量加权和 + 五类素点修正。
二、天凤 2025：平均顺位。表的列名先打印出来，再按“<类>_r1..r4”的写法取修正项。"""
import os
import re
import numpy as np
import polars as pl

H = os.path.expanduser
print("=== 王座之间 2026 ===")
c = pl.read_parquet(H("~/riichiskill/ms/sealed_2025_2026/ms4/corrections/A1_throne_2026.parquet"))
s = pl.read_parquet(H("~/riichiskill/ms/sealed_2025_2026/catalog/seats/throne-2026.parquet"), columns=["game_id", "seat", "rank", "final_pts"])
print("修正表列：", c.columns[:12], "… 共", len(c.columns), "列；行数", len(c))
j = c.join(s, on=["game_id", "seat"], how="inner")
W = np.array([135, 65, -5, -240], float)
rk = j["final_rank"].to_numpy()
y = W[rk - 1] + np.ceil((j["final_pts"].to_numpy() - 25000) / 1000.0)
L = np.zeros(len(j))
for k in ("start", "deal", "ind", "draw", "ura"):
    L += sum(W[i] * j[f"{k}_r{i + 1}"].to_numpy() for i in range(4)) + j[f"{k}_pts"].to_numpy()
g = j["game_id"].to_numpy()
print(f"座位记录 {len(j):,}，对局 {len(np.unique(g)):,}；名次与目录库不同的 {int((rk != j['rank'].to_numpy()).sum())} 行")
print(f"原始方差 {y.var():.1f}，修正后方差 {(y - L).var():.1f}，方差比 {(y - L).var() / y.var():.4f}；修正项均值 {L.mean():+.3f}（标准误 {L.std() / np.sqrt(len(L) / 4):.3f}）")
yr = W[rk - 1]
Lr = np.zeros(len(j))
for k in ("start", "deal", "ind", "draw", "ura"):
    Lr += sum(W[i] * j[f"{k}_r{i + 1}"].to_numpy() for i in range(4))
print(f"只取名次部分：方差比 {(yr - Lr).var() / yr.var():.4f}")

print("\n=== 天凤 2025 ===")
p = H("~/riichiskill/sealed_2025_2026/luck/L5_sealed_2025.parquet")
t = pl.read_parquet(p)
print("列：", t.columns, "；行数", len(t))
cls = sorted({m.group(1) for col in t.columns for m in [re.match(r"(.+)_r1$", col)] if m})
print("修正类别：", cls)
rcol = next((x for x in ("final_rank", "rank", "place") if x in t.columns), None)
if rcol and cls:
    r = t[rcol].to_numpy().astype(float)
    if r.min() == 0:
        r = r + 1
    Wr = np.array([1, 2, 3, 4], float)
    L = np.zeros(len(t))
    for k in cls:
        L += sum(Wr[i] * t[f"{k}_r{i + 1}"].to_numpy() for i in range(4))
    print(f"平均顺位：原始方差 {r.var():.4f}，修正后方差 {(r - L).var():.4f}，方差比 {(r - L).var() / r.var():.4f}；修正项均值 {L.mean():+.5f}")
