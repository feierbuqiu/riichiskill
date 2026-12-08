# -*- coding: utf-8 -*-
"""外部审阅（2026-12-07）后的复核：把天凤 2025 封存检验里三处不是严格事前的做法改成严格事前，重算。
这是开封以后的复核，不是新的盲测；冻结脚本 scripts/checks/th_sealed_eval.py 一字不动，这里只读它当时写出的修正表与目录库。

  1. 预测区间覆盖（检验三 A）与两人把握（检验三 B）：未来单局噪声 s² 原来用 2025 年本身估计，这里改用 2023–2024 年（预测时已知）。
  2. 定理 6 的两条鞅恒等式：原来先要求 2025 年打满 60 局（入选依赖未来），这里从打满 50 局的全部账号出发，第 51 局起求和，
     没有后续局的账号贡献 0。
  3. 赛前不可预测：原来只用 2025 年内此前的修正均分、原始均分、局数与段位，这里按方案（docs/验证方案_v1.md 第 121 行）
     用 2023–2024 年的历史（原始均分、修正均分、局数、有无历史）与 2025 年每局的赛前段位、R 值预测每局修正项。
两种做法并列输出，便于对照。输入（WSL）：~/riichiskill/sealed_2025_2026/luck/L5_sealed_2025.parquet、~/riichiskill/catalog_sealed/seats/2025.parquet、
~/riichiskill/runs/luck_big/corrections/L5_main_{2023,2024}.parquet、~/riichiskill/catalog/seats/{2023,2024}.parquet。
输出 results/sealed_th/recheck_20261207_*.csv：只有汇总，每格至少 20 个账号，没有任何账号或对局编号。"""
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from riichiskill.account.basic import segment_moments
from riichiskill.account.checks import group_z, identity_statistics, predictability_test
from riichiskill.account.hier import fit_hier_normal

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home() / "riichiskill"
OUT = ROOT / "results" / "sealed_th"
CATS = ("start", "deal", "ind", "draw", "ura")
METRICS = {"7dan_pt": ("七段配分净PT", np.array([90.0, 45.0, 0.0, -135.0]), True),
           "avg_rank": ("平均顺位", np.array([1.0, 2.0, 3.0, 4.0]), False)}
Z80 = float(stats.norm.ppf(0.90))
Z95 = float(stats.norm.ppf(0.975))
THRESH = ((100, 50), (200, 100), (500, 100), (500, 200))


def extract_csr(df: pl.DataFrame, w: np.ndarray):
    aids = df["account_id"].to_numpy().astype(np.int64)
    rk = df["final_rank"].to_numpy().astype(np.int64)
    L4 = np.column_stack([df[f"L_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
    y = w[rk - 1]
    L = L4 @ w
    chg = np.flatnonzero(np.r_[True, aids[1:] != aids[:-1], True])
    return aids[chg[:-1]], chg.astype(np.int64), y, L, y - L, df["dan"].to_numpy().astype(np.float64), df["rate"].to_numpy().astype(np.float64)


def load():
    cols = ["game_id", "date", "seat", "account_id", "dan", "rate"]
    j25 = pl.read_parquet(DATA / "sealed_2025_2026" / "luck" / "L5_sealed_2025.parquet").join(
        pl.read_parquet(DATA / "catalog_sealed" / "seats" / "2025.parquet", columns=cols), on=["game_id", "seat"], how="inner")
    dfs = [pl.read_parquet(DATA / "runs" / "luck_big" / "corrections" / f"L5_main_{yr}.parquet").join(
        pl.read_parquet(DATA / "catalog" / "seats" / f"{yr}.parquet", columns=cols), on=["game_id", "seat"], how="inner") for yr in (2023, 2024)]
    r_exprs = [sum(pl.col(f"{c}_r{r}") for c in CATS).alias(f"L_r{r}") for r in range(1, 5)]
    keep = ["account_id", "date", "game_id", "final_rank", "dan", "rate"]
    df2324 = pl.concat(dfs).sort(["account_id", "date", "game_id"]).select(keep + r_exprs)
    df25 = j25.sort(["account_id", "date", "game_id"]).select(keep + r_exprs)
    return df2324, df25


def pooled_s2(n, ss):
    m = n >= 2
    return float(ss[m].sum() / (n[m] - 1).sum())


def main():
    df2324, df25 = load()
    cov_rows, pair_rows, thm_rows, unp_rows = [], [], [], []
    for mkey, (mcn, w, higher) in METRICS.items():
        u1, off1, y1, L1, c1, _, _ = extract_csr(df2324, w)
        u2, off2, y2, L2, c2, dan2, rate2 = extract_csr(df25, w)
        n1, my1, ssy1 = segment_moments(y1, off1)
        _, mc1, ssc1 = segment_moments(c1, off1)
        n2, my2, ssy2 = segment_moments(y2, off2)
        _, mc2, ssc2 = segment_moments(c2, off2)
        hy1, hc1 = fit_hier_normal(n1, my1, ssy1), fit_hier_normal(n1, mc1, ssc1)
        s2 = {"2025": (pooled_s2(n2, ssy2), pooled_s2(n2, ssc2)), "2023-2024": (pooled_s2(n1, ssy1), pooled_s2(n1, ssc1))}
        t1 = pl.DataFrame({"account_id": u1, "n_hist": n1, "raw_eb": hy1.post_mean, "raw_eb_sd": hy1.post_sd,
                           "corr_eb": hc1.post_mean, "corr_eb_sd": hc1.post_sd})
        t2 = pl.DataFrame({"account_id": u2, "n_fut": n2, "fut_raw": my2, "fut_corr": mc2})
        joined = t1.join(t2, on="account_id", how="inner")
        rng = np.random.default_rng(20261207)
        for min_h, min_f in THRESH:
            sub = joined.filter((pl.col("n_hist") >= min_h) & (pl.col("n_fut") >= min_f))
            if sub.height < 20:
                continue
            nf = sub["n_fut"].to_numpy().astype(np.float64)
            yr, yc = sub["fut_raw"].to_numpy(), sub["fut_corr"].to_numpy()
            # 检验三 A：区间覆盖
            for model in ("raw_eb", "corr_eb"):
                x, sd = sub[model].to_numpy(), sub[f"{model}_sd"].to_numpy()
                for tname, yy, k in (("uncorrected_real", yr, 0), ("corrected_referee", yc, 1)):
                    for src in ("2025", "2023-2024"):
                        tot = np.sqrt(sd ** 2 + s2[src][k] / nf)
                        c80 = float(np.mean(np.abs(yy - x) <= Z80 * tot))
                        c95 = float(np.mean(np.abs(yy - x) <= Z95 * tot))
                        cov_rows.append(dict(metric=mkey, min_hist=min_h, min_fut=min_f, n_acc=sub.height, model=model, target=tname,
                                             noise_from=src, s2_future=round(s2[src][k], 3), cov80=round(c80, 4), cov95=round(c95, 4),
                                             pass_cov80=(0.75 <= c80 <= 0.85), pass_cov95=(0.90 <= c95 <= 0.98)))
            # 检验三 B：两人把握（修正后层级后验），同一批随机配对，两种噪声来源并列
            pm, psd = sub["corr_eb"].to_numpy(), sub["corr_eb_sd"].to_numpy()
            sgn = 1.0 if higher else -1.0
            n_s = len(pm)
            n_pairs = min(60000, n_s * (n_s - 1) // 2)
            ia, ib = rng.integers(0, n_s, n_pairs), rng.integers(0, n_s, n_pairs)
            m = ia != ib
            ia, ib = ia[m], ib[m]
            sw = sgn * (pm[ia] - pm[ib]) < 0
            ia, ib = np.where(sw, ib, ia), np.where(sw, ia, ib)
            dm = sgn * (pm[ia] - pm[ib])
            f20 = np.arange(n_s) % 20
            for tname, yy, k in (("uncorrected_real", yr, 0), ("corrected_referee", yc, 1)):
                won = (sgn * (yy[ia] - yy[ib]) > 0).astype(float) + 0.5 * (yy[ia] == yy[ib])
                for src in ("2025", "2023-2024"):
                    sdp = np.sqrt(psd[ia] ** 2 + psd[ib] ** 2 + s2[src][k] / nf[ia] + s2[src][k] / nf[ib])
                    pp = stats.norm.cdf(dm / np.maximum(sdp, 1e-9))
                    for bname, mask in (("pred_ge_0.70", pp >= 0.70), ("pred_ge_0.60", pp >= 0.60), ("all_pairs", np.ones(len(pp), bool))):
                        if mask.sum() < 100:
                            continue
                        jk = [float(won[mask & (f20[ia] != ff) & (f20[ib] != ff)].mean() - pp[mask & (f20[ia] != ff) & (f20[ib] != ff)].mean())
                              for ff in range(20) if (mask & (f20[ia] != ff) & (f20[ib] != ff)).sum() >= 20]
                        se = math.sqrt(19.0 / 20.0 * sum((v - np.mean(jk)) ** 2 for v in jk))
                        d = float(won[mask].mean() - pp[mask].mean())
                        pair_rows.append(dict(metric=mkey, min_hist=min_h, min_fut=min_f, n_acc=n_s, target=tname, noise_from=src, bin=bname,
                                              n_pairs=int(mask.sum()), pred_prob=round(float(pp[mask].mean()), 4),
                                              actual_win=round(float(won[mask].mean()), 4), diff=round(d, 4), se_jackknife=round(se, 4),
                                              z=round(d / max(se, 1e-9), 2), pass_within_2se=(abs(d / max(se, 1e-9)) <= 2.0)))
        # 定理 6：两种入选规则
        n25 = np.diff(off2)
        for rule, need in (("至少 60 局（原做法）", 60), ("至少 50 局（事前）", 50)):
            elig = np.flatnonzero(n25 >= need)
            first50 = np.array([y2[off2[i]:off2[i] + 50].mean() for i in elig])
            med = float(np.median(first50))
            for gname, sel in (("first50_low", elig[first50 <= med]), ("first50_high", elig[first50 > med])):
                sl = np.concatenate([L2[off2[i] + 50:off2[i + 1]] for i in sel])
                so = np.r_[0, np.cumsum(n25[sel] - 50)].astype(np.int64)
                S, Q = identity_statistics(sl, so)
                zs, zq = group_z(S, np.ones(len(S), bool)), group_z(Q, np.ones(len(Q), bool))
                thm_rows.append(dict(metric=mkey, rule=rule, group=gname, n_acc=len(sel), n_seats=len(sl), z_sumL=round(zs["z"], 3),
                                     z_quad=round(zq["z"], 3), pass_flag=(abs(zs["z"]) < 2.5 and abs(zq["z"]) < 2.5)))
        # 赛前不可预测：按方案的特征
        hist = pl.DataFrame({"account_id": u1, "h_n": n1.astype(np.float64), "h_raw": my1, "h_cor": mc1})
        acc = pl.DataFrame({"account_id": np.repeat(u2, n25)}).join(hist, on="account_id", how="left")
        has = acc["h_n"].is_not_null().to_numpy()
        X = np.column_stack([acc["h_raw"].fill_null(0.0).to_numpy(), acc["h_cor"].fill_null(0.0).to_numpy(),
                             acc["h_n"].fill_null(0.0).to_numpy(), has.astype(np.float64), dan2, rate2])
        valid = np.isfinite(X).all(axis=1)
        pr = predictability_test(L2, X, valid, off2, seed=2026)
        unp_rows.append(dict(metric=mkey, features="2023–2024 原始均分、修正均分、局数、有无历史；2025 赛前段位、R 值（方案）",
                             n_seats=int(pr["n_test_rows"]), n_acc=int(len(np.unique(np.repeat(u2, n25)[valid]))),
                             share_with_history=round(float(has.mean()), 4), r2_oos=round(pr["r2_oos"], 7), z_improve=round(pr["z_improve"], 3),
                             pass_flag=(pr["r2_oos"] <= 0.0005 and abs(pr["z_improve"]) < 2.5)))
    for name, rows in (("coverage", cov_rows), ("pairwise", pair_rows), ("thm6", thm_rows), ("unpred", unp_rows)):
        assert all(r["n_acc"] >= 20 for r in rows), name
        pl.DataFrame(rows).write_csv(OUT / f"recheck_20261207_{name}.csv")
    with pl.Config(tbl_rows=80, tbl_cols=20, fmt_str_lengths=60, tbl_width_chars=260):
        for name in ("thm6", "unpred"):
            print(pl.read_csv(OUT / f"recheck_20261207_{name}.csv"))
        cv = pl.read_csv(OUT / "recheck_20261207_coverage.csv")
        print(cv.group_by(["noise_from", "model"]).agg(pl.len().alias("cells"), pl.col("pass_cov80").sum(), pl.col("pass_cov95").sum(),
                                                       pl.col("cov80").min().alias("cov80_min"), pl.col("cov80").max().alias("cov80_max"),
                                                       pl.col("cov95").min().alias("cov95_min"), pl.col("cov95").max().alias("cov95_max")).sort(["model", "noise_from"]))
        pw = pl.read_csv(OUT / "recheck_20261207_pairwise.csv").filter(pl.col("bin") == "pred_ge_0.70")
        print(pw.select(["metric", "min_hist", "min_fut", "target", "noise_from", "pred_prob", "actual_win", "z"]))


if __name__ == "__main__":
    main()
