# -*- coding: utf-8 -*-
"""MS-FINAL 第四步：终局成绩与截断成绩所量的真实水平之间的关系（同一批账号、同一批半庄，单双号局拆半）。
对至少 Nmin 个半庄的账号，各取单号局与双号局的修正后成绩平均（终局 cf = ŷ − L_final，截断 ct = 截断成绩 − 系数 C 的修正项）。
两半的噪声互相独立，所以跨账号的协方差只含真实水平（含记录期内的慢变化）：
  r = Cov(cf 单, cf 双) / Cov(ct 单, ct 双)            终局尺度与截断尺度的真实水平方差之比（V 的换算系数）
  β = Cov(cf, ct 交叉) / Cov(ct 单, ct 双)              终局水平对截断水平的斜率
  ρ = Cov(cf, ct 交叉) / √(Cov_ff · Cov_tt)              两种成绩所量真实水平的相关
区间 = 按账号重抽样 500 次的 95% 区间。只输出人群层面的数：results/ms_final/jade_level_scale.csv。"""
import csv
import os

import numpy as np
import polars as pl

from riichiskill.ms.ind import data as ID

RUN = os.path.expanduser("~/riichiskill/ms/runs/final")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "ms_final")


def main():
    seats, _ = ID.order_accounts(ID.read_seats("jade"))
    fr = pl.read_parquet(os.path.join(RUN, "jade_final_rows.parquet"), columns=["game_id", "seat", "yf", "L_final", "ytr", "L_trunc_C"])
    j = seats.select(["game_id", "seat", "account_id", "date", "game_no"]).join(fr, on=["game_id", "seat"], how="inner")
    j = j.sort(["account_id", "date", "game_no", "game_id", "seat"])
    j = j.with_columns(pl.int_range(pl.len()).over("account_id").alias("pos"), pl.len().over("account_id").alias("G"))
    j = j.with_columns((pl.col("yf") - pl.col("L_final")).alias("cf"), (pl.col("ytr") - pl.col("L_trunc_C")).alias("ct"),
                       (pl.col("pos") % 2).alias("half"))
    agg = j.group_by(["account_id", "half"]).agg(pl.col("cf").mean(), pl.col("ct").mean(), pl.col("yf").mean().alias("rf"),
                                                 pl.col("ytr").mean().alias("rt"), pl.col("G").first())
    a0 = agg.filter(pl.col("half") == 0).sort("account_id")
    a1 = agg.filter(pl.col("half") == 1).sort("account_id")
    common = a0.join(a1, on="account_id", suffix="_1")
    rng = np.random.default_rng(20261207)
    rows = []
    for nmin in (50, 100, 200, 500, 1000):
        c = common.filter(pl.col("G") >= nmin)
        n = c.height
        if n < 30:
            continue
        for kind, f0, f1, t0, t1 in (("corrected", "cf", "cf_1", "ct", "ct_1"), ("raw", "rf", "rf_1", "rt", "rt_1")):
            F0, F1, T0, T1 = (c[k].to_numpy().astype(np.float64) for k in (f0, f1, t0, t1))

            def stats(idx):
                cff = np.cov(F0[idx], F1[idx])[0, 1]
                ctt = np.cov(T0[idx], T1[idx])[0, 1]
                cft = 0.5 * (np.cov(F0[idx], T1[idx])[0, 1] + np.cov(T0[idx], F1[idx])[0, 1])
                return cff, ctt, cft

            cff, ctt, cft = stats(np.arange(n))
            boots = np.array([stats(rng.integers(0, n, n)) for _ in range(500)])
            r_b = boots[:, 0] / boots[:, 1]
            b_b = boots[:, 2] / boots[:, 1]
            rho_b = boots[:, 2] / np.sqrt(np.clip(boots[:, 0] * boots[:, 1], 1e-12, None))
            rows.append(dict(min_games=nmin, accounts=n, score=kind, cov_final=cff, cov_trunc=ctt, cov_cross=cft,
                             r=cff / ctt, r_lo=np.quantile(r_b, 0.025), r_hi=np.quantile(r_b, 0.975),
                             beta=cft / ctt, beta_lo=np.quantile(b_b, 0.025), beta_hi=np.quantile(b_b, 0.975),
                             rho=cft / np.sqrt(cff * ctt), rho_lo=np.quantile(rho_b, 0.025), rho_hi=np.quantile(rho_b, 0.975)))
    with open(os.path.join(OUT, "jade_level_scale.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    for r in rows:
        print({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
