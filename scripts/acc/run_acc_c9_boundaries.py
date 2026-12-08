# -*- coding: utf-8 -*-
"""ACC-C9：命题 C9（边界在哪里）全量实证脚本。

基于天凤凤凰桌 2021–2025 全部牌运修正对局（L4F_rep_2021..2022 + L5_main_2023..2024 + L5_sealed_2025）
以及 2021–2024 DEC-1 打法统计表，产出四张完全匿名、每格 n_acc >= 20 的汇总实证表：
  1. results/acc/c9_within_account_dan_shift.csv
     同一账号跨段位（七/八/九/十段）的配对去牌运顺位变化与 DEC-1 打法统计变化（附剔除段位转换边界前后 10 局的纯净对照，隔离升降段停手截断偏差）。
  2. results/acc/c9_scoring_rule_inversion.csv
     三种公开配分尺子（平均顺位 / 七段 PT / 十段 PT）排序的 Spearman/Kendall 相关、两两反转率（全体及高把握配对）与一阶随机占优（FOSD）比例。
  3. results/acc/c9_dan_distribution_overlap.csv
     各最高段位组内真实实力的散布、分位数及跨段重叠率（如低段位玩家实际强于高段位玩家的概率）。
  4. results/acc/c9_tenhou_resolution_table.csv
     天凤凤凰桌真实人群参数下的分辨率表（200 至 10,000 局下的可靠度、平均把握、≥80/90/95% 可分比例与固定差距所需局数）。

严格遵守隐私红线：绝不读取 accounts 昵称表，输出表不含任何 account_id/sid/名字，每格 n_acc >= 20。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from riichiskill.account.basic import segment_moments
from riichiskill.account.hier import fit_hier_normal

ROOT = Path.home() / "riichiskill"
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "acc"

CATS = ("start", "deal", "ind", "draw", "ura")
W_RANK = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
W_7DAN = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
W_10DAN = np.array([90.0, 45.0, 0.0, -180.0], dtype=np.float64)
DAN_NAME = {16: "七段", 17: "八段", 18: "九段", 19: "十段", 20: "天凤位"}


def load_2125_table() -> pl.DataFrame:
    """加载 2021–2025 全量凤凰桌对局×座位牌运修正表（不含任何昵称）。"""
    cdir = ROOT / "runs" / "luck_big" / "corrections"
    sdir = ROOT / "catalog" / "seats"
    dfs = []
    for yr, cp, sp in (
        (2021, cdir / "L4F_rep_2021.parquet", sdir / "2021.parquet"),
        (2022, cdir / "L4F_rep_2022.parquet", sdir / "2022.parquet"),
        (2023, cdir / "L5_main_2023.parquet", sdir / "2023.parquet"),
        (2024, cdir / "L5_main_2024.parquet", sdir / "2024.parquet"),
        (2025, ROOT / "sealed_2025_2026" / "luck" / "L5_sealed_2025.parquet", ROOT / "catalog_sealed" / "seats" / "2025.parquet"),
    ):
        dc = pl.read_parquet(cp)
        ds = pl.read_parquet(sp, columns=["game_id", "date", "seat", "account_id", "dan"])
        j = dc.join(ds, on=["game_id", "seat"], how="inner")
        L_exprs = [sum(pl.col(f"{c}_r{r}") for c in CATS).cast(pl.Float64).alias(f"L_r{r}") for r in range(1, 5)]
        dfs.append(
            j.select([
                pl.lit(yr).cast(pl.Int32).alias("year"),
                pl.col("game_id").cast(pl.Utf8),
                pl.col("date").cast(pl.Utf8).str.slice(0, 10).alias("date"),
                pl.col("account_id").cast(pl.Int64),
                pl.col("seat").cast(pl.Int8),
                pl.col("dan").cast(pl.Int8),
                pl.col("final_rank").cast(pl.Int8),
            ] + L_exprs)
        )
    df = pl.concat(dfs).sort(["account_id", "date", "game_id"])
    return df


def load_2124_dec1() -> pl.DataFrame:
    """加载 2021–2024 DEC-1 座位级打法统计（用于同一账号跨段位打法行为变化核验）。"""
    ddir = ROOT / "runs" / "dec1" / "seat_stats"
    sdir = ROOT / "catalog" / "seats"
    cols = [
        "game_id", "seat", "n_kyoku", "agari", "houju", "riichi_ok", "fuuro_kyoku",
        "agari_dama", "rdec1_n", "rdec1_do", "vsr_kyoku", "houju_vsr",
        "dg_c1_m_s2_n", "dg_c1_m_s2_ns",
    ]
    dfs = []
    for yr in (2021, 2022, 2023, 2024):
        dp, sp = ddir / f"{yr}.parquet", sdir / f"{yr}.parquet"
        if not (dp.exists() and sp.exists()):
            continue
        dd = pl.read_parquet(dp, columns=cols)
        ds = pl.read_parquet(sp, columns=["game_id", "date", "seat", "account_id", "dan"])
        dfs.append(
            dd.join(ds, on=["game_id", "seat"], how="inner").with_columns(
                pl.col("date").cast(pl.Utf8).str.slice(0, 10)
            )
        )
    return pl.concat(dfs).sort(["account_id", "date", "game_id"])


def run_within_account_dan_shift(df: pl.DataFrame, dec: pl.DataFrame) -> pl.DataFrame:
    """同一账号在不同段位（7/8/9/10段）下的配对顺位与打法变化。"""
    # 为每条记录标记：是否处于段位转换前后 trim 局的内部局（消除升降段停手截断偏差！）
    df_seq = df.with_columns([
        (pl.col("dan") != pl.col("dan").shift(1).over("account_id")).fill_null(True).cum_sum().over("account_id").alias("seg_id"),
    ]).with_columns([
        pl.len().over(["account_id", "seg_id"]).alias("seg_len"),
        pl.int_range(0, pl.len()).over(["account_id", "seg_id"]).alias("seg_pos"),
    ]).with_columns([
        ((pl.col("seg_pos") >= 10) & (pl.col("seg_pos") < pl.col("seg_len") - 10)).alias("is_interior"),
        (pl.col("final_rank") == 1).cast(pl.Float64).alias("y_r1"),
        (pl.col("final_rank") == 2).cast(pl.Float64).alias("y_r2"),
        (pl.col("final_rank") == 3).cast(pl.Float64).alias("y_r3"),
        (pl.col("final_rank") == 4).cast(pl.Float64).alias("y_r4"),
        ((pl.col("final_rank") == 1).cast(pl.Float64) - pl.col("L_r1")).alias("c_r1"),
        ((pl.col("final_rank") == 2).cast(pl.Float64) - pl.col("L_r2")).alias("c_r2"),
        ((pl.col("final_rank") == 3).cast(pl.Float64) - pl.col("L_r3")).alias("c_r3"),
        ((pl.col("final_rank") == 4).cast(pl.Float64) - pl.col("L_r4")).alias("c_r4"),
    ]).with_columns([
        (pl.col("final_rank").cast(pl.Float64) - (pl.col("L_r1") + 2 * pl.col("L_r2") + 3 * pl.col("L_r3") + 4 * pl.col("L_r4"))).alias("c_rank"),
    ])

    pairs = [(16, 17), (17, 18), (18, 19), (16, 18), (16, 19), (17, 19)]
    rows = []

    for mode_name, sub_df, min_g in (
        ("全量配对(每段≥50局)", df_seq, 50),
        ("全量配对(每段≥100局)", df_seq, 100),
        ("剔除升降段前后10局内部段(每段≥50局)", df_seq.filter(pl.col("is_interior")), 50),
    ):
        agg = sub_df.filter(pl.col("dan").is_in([16, 17, 18, 19])).group_by(["account_id", "dan"]).agg([
            pl.len().alias("n"),
            pl.col("y_r1").mean().alias("y_r1"), pl.col("y_r4").mean().alias("y_r4"),
            pl.col("c_r1").mean().alias("c_r1"), pl.col("c_r2").mean().alias("c_r2"),
            pl.col("c_r3").mean().alias("c_r3"), pl.col("c_r4").mean().alias("c_r4"),
            pl.col("final_rank").mean().alias("y_rank"),
            pl.col("c_rank").mean().alias("c_rank"),
        ])

        for d_lo, d_hi in pairs:
            a_lo = agg.filter((pl.col("dan") == d_lo) & (pl.col("n") >= min_g))
            a_hi = agg.filter((pl.col("dan") == d_hi) & (pl.col("n") >= min_g))
            j = a_lo.join(a_hi, on="account_id", how="inner", suffix="_hi")
            if j.height < 20:
                continue

            # 配对差（高段 - 低段）：等权账号均值 & 调和局数加权均值
            n_lo = j["n"].to_numpy().astype(float)
            n_hi = j["n_hi"].to_numpy().astype(float)
            w = (n_lo * n_hi) / (n_lo + n_hi)
            w_norm = w / w.sum()
            neff = float(1.0 / np.sum(w_norm ** 2))

            def _wstats(col):
                diff = j[f"{col}_hi"].to_numpy() - j[col].to_numpy()
                mu = float(np.sum(w_norm * diff))
                var = float(np.sum(w_norm * (diff - mu) ** 2))
                se = float(np.sqrt(var / max(neff - 1.0, 1.0)))
                z = mu / max(se, 1e-12)
                return mu, se, z

            dr1, ser1, zr1 = _wstats("c_r1")
            dr2, ser2, _ = _wstats("c_r2")
            dr3, ser3, _ = _wstats("c_r3")
            dr4, ser4, zr4 = _wstats("c_r4")
            drk, serk, zrk = _wstats("c_rank")
            dy4, _, _ = _wstats("y_r4")
            dyrk, _, _ = _wstats("y_rank")

            rows.append(dict(
                mode=mode_name,
                dan_pair=f"{DAN_NAME[d_lo]}→{DAN_NAME[d_hi]}",
                n_acc=int(j.height),
                mean_games_lo=round(float(n_lo.mean()), 1),
                mean_games_hi=round(float(n_hi.mean()), 1),
                raw_diff_r4_pp=round(dy4 * 100, 3),
                cor_diff_r1_pp=round(dr1 * 100, 3),
                cor_se_r1_pp=round(ser1 * 100, 3),
                cor_z_r1=round(zr1, 2),
                cor_diff_r2_pp=round(dr2 * 100, 3),
                cor_diff_r3_pp=round(dr3 * 100, 3),
                cor_diff_r4_pp=round(dr4 * 100, 3),
                cor_se_r4_pp=round(ser4 * 100, 3),
                cor_z_r4=round(zr4, 2),
                raw_diff_rank=round(dyrk, 4),
                cor_diff_rank=round(drk, 4),
                cor_se_rank=round(serk, 4),
                cor_z_rank=round(zrk, 2),
            ))

    # 补充 DEC-1 同一账号跨段位打法行为变化（2021–2024，不受升降段结果停手偏见污染！）
    dec_agg = dec.filter(pl.col("dan").is_in([16, 17, 18, 19])).group_by(["account_id", "dan"]).agg([
        pl.len().alias("n"),
        pl.col("n_kyoku").sum().alias("n_kyoku"),
        pl.col("agari").sum().alias("agari"),
        pl.col("houju").sum().alias("houju"),
        pl.col("riichi_ok").sum().alias("riichi_ok"),
        pl.col("fuuro_kyoku").sum().alias("fuuro_kyoku"),
        pl.col("rdec1_do").sum().alias("rdec1_do"),
        pl.col("rdec1_n").sum().alias("rdec1_n"),
        pl.col("houju_vsr").sum().alias("houju_vsr"),
        pl.col("vsr_kyoku").sum().alias("vsr_kyoku"),
        pl.col("dg_c1_m_s2_ns").sum().alias("ns_s2"),
        pl.col("dg_c1_m_s2_n").sum().alias("ns_s2_n"),
    ]).with_columns([
        (pl.col("agari") / pl.col("n_kyoku")).alias("agari_r"),
        (pl.col("houju") / pl.col("n_kyoku")).alias("houju_r"),
        (pl.col("fuuro_kyoku") / pl.col("n_kyoku")).alias("fuuro_r"),
        (pl.col("riichi_ok") / pl.col("n_kyoku")).alias("riichi_r"),
        (pl.col("rdec1_do") / pl.col("rdec1_n").clip(lower_bound=1)).alias("rdec1_r"),
        (pl.col("houju_vsr") / pl.col("vsr_kyoku").clip(lower_bound=1)).alias("vsr_houju_r"),
        (pl.col("ns_s2") / pl.col("ns_s2_n").clip(lower_bound=1)).alias("ns_s2_r"),
    ])

    style_rows = []
    for d_lo, d_hi in pairs:
        a_lo = dec_agg.filter((pl.col("dan") == d_lo) & (pl.col("n") >= 50))
        a_hi = dec_agg.filter((pl.col("dan") == d_hi) & (pl.col("n") >= 50))
        j = a_lo.join(a_hi, on="account_id", how="inner", suffix="_hi")
        if j.height < 20:
            continue
        n_lo, n_hi = j["n"].to_numpy().astype(float), j["n_hi"].to_numpy().astype(float)
        w = (n_lo * n_hi) / (n_lo + n_hi)
        wn = w / w.sum()
        neff = float(1.0 / np.sum(wn ** 2))
        rec = dict(dan_pair=f"{DAN_NAME[d_lo]}→{DAN_NAME[d_hi]}", n_acc=int(j.height))
        for col in ("agari_r", "houju_r", "fuuro_r", "riichi_r", "rdec1_r", "vsr_houju_r", "ns_s2_r"):
            diff = (j[f"{col}_hi"].to_numpy() - j[col].to_numpy()) * 100.0
            mu = float(np.sum(wn * diff))
            se = float(np.sqrt(np.sum(wn * (diff - mu) ** 2) / max(neff - 1.0, 1.0)))
            rec[f"diff_{col}_pp"] = round(mu, 3)
            rec[f"z_{col}"] = round(mu / max(se, 1e-12), 2)
        style_rows.append(rec)

    pl.DataFrame(style_rows).write_csv(OUT_DIR / "c9_within_account_style_shift.csv")
    return pl.DataFrame(rows)


def run_scoring_inversion_and_overlap(df: pl.DataFrame):
    """不同配分尺子排序互换率 + 一阶随机占优比例 + 段位组分布重叠度 + 天凤分辨率表。"""
    aids_all = df["account_id"].to_numpy().astype(np.int64)
    rk = df["final_rank"].to_numpy().astype(np.int64)
    L4 = np.column_stack([df[f"L_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
    chg = np.flatnonzero(np.r_[True, aids_all[1:] != aids_all[:-1], True]).astype(np.int64)
    uniq_aids = aids_all[chg[:-1]]

    # 拟合全人群 2021-2025 层级正态后验（平均顺位、七段 PT、十段 PT，以及四维顺位概率）
    fits = {}
    for k, w in (("rank", W_RANK), ("pt7", W_7DAN), ("pt10", W_10DAN)):
        y = w[rk - 1]
        c = y - (L4 @ w)
        n, my, ssy = segment_moments(y, chg)
        _, mc, ssc = segment_moments(c, chg)
        fits[k] = dict(
            n=n,
            raw=fit_hier_normal(n, my, ssy),
            cor=fit_hier_normal(n, mc, ssc),
            s2_raw=float(np.sum(ssy) / np.sum(np.maximum(n - 1, 0))),
            s2_cor=float(np.sum(ssc) / np.sum(np.maximum(n - 1, 0))),
        )

    # 四维顺位概率后验 (p1, p2, p3, p4) 并归一化到和为 1
    p_eb = np.zeros((len(uniq_aids), 4), dtype=np.float64)
    for r in range(4):
        cr = (rk == (r + 1)).astype(np.float64) - L4[:, r]
        n_r, m_r, ss_r = segment_moments(cr, chg)
        p_eb[:, r] = fit_hier_normal(n_r, m_r, ss_r).post_mean
    p_eb = np.clip(p_eb, 1e-4, 0.99)
    p_eb = p_eb / p_eb.sum(axis=1, keepdims=True)
    # 累积分布：q1 = p1, q2 = p1+p2, q3 = p1+p2+p3（越大越强！）
    Q = np.column_stack([p_eb[:, 0], p_eb[:, 0] + p_eb[:, 1], p_eb[:, 0] + p_eb[:, 1] + p_eb[:, 2]])

    # --- 表 2：不同配分排序互换率与随机占优比例 ---
    inv_rows = []
    # 注意统一方向为“越大越强”：score_rank = -eb_rank, score_pt7 = eb_pt7, score_pt10 = eb_pt10
    scores = {
        "avg_rank": (-fits["rank"]["cor"].post_mean, fits["rank"]["cor"].post_sd),
        "7dan_pt":  (fits["pt7"]["cor"].post_mean,   fits["pt7"]["cor"].post_sd),
        "10dan_pt": (fits["pt10"]["cor"].post_mean,  fits["pt10"]["cor"].post_sd),
    }
    rule_pairs = [("avg_rank", "7dan_pt"), ("avg_rank", "10dan_pt"), ("7dan_pt", "10dan_pt")]
    n_vec = fits["rank"]["n"]

    for min_g in (200, 500, 1000):
        idx = np.flatnonzero(n_vec >= min_g)
        m = len(idx)
        if m < 20:
            continue
        # 计算全部无序配对 (i < j) 的随机占优（FOSD）比例
        qi = Q[idx]
        iu, ju = np.triu_indices(m, k=1)
        dq = qi[iu] - qi[ju]  # (n_pairs, 3)
        fosd_a = np.all(dq >= 0, axis=1) & np.any(dq > 0, axis=1)
        fosd_b = np.all(dq <= 0, axis=1) & np.any(dq < 0, axis=1)
        fosd_rate = float(np.mean(fosd_a | fosd_b))

        for ra, rb in rule_pairs:
            ma, sa = scores[ra][0][idx], scores[ra][1][idx]
            mb, sb = scores[rb][0][idx], scores[rb][1][idx]
            rho = float(stats.spearmanr(ma, mb).statistic)
            tau = float(stats.kendalltau(ma, mb).statistic)

            da = ma[iu] - ma[ju]
            db = mb[iu] - mb[ju]
            pa = stats.norm.cdf(np.abs(da) / np.hypot(sa[iu], sa[ju]))
            pb = stats.norm.cdf(np.abs(db) / np.hypot(sb[iu], sb[ju]))
            flip = (da * db) < 0

            def _flip_at(thr):
                mask = pa >= thr
                if mask.sum() == 0:
                    return 0.0, 0
                return float(flip[mask].mean() * 100.0), int(mask.sum())

            f_all = float(flip.mean() * 100.0)
            f70, _ = _flip_at(0.70)
            f80, _ = _flip_at(0.80)
            f90, _ = _flip_at(0.90)
            # 强反相：A 给出 >=70% 认为甲强，B 却给出 >=70% 认为乙强
            hard_flip = float(np.mean(flip & (pa >= 0.70) & (pb >= 0.70)) * 100.0)

            inv_rows.append(dict(
                min_games=min_g,
                n_acc=m,
                n_pairs=len(iu),
                rule_a=ra,
                rule_b=rb,
                spearman_r=round(rho, 4),
                kendall_tau=round(tau, 4),
                all_pairs_flip_pct=round(f_all, 2),
                flip_given_ruleA_p70_pct=round(f70, 2),
                flip_given_ruleA_p80_pct=round(f80, 2),
                flip_given_ruleA_p90_pct=round(f90, 2),
                strong_opposite_p70_pct=round(hard_flip, 4),
                fosd_all_monotonic_pct=round(fosd_rate * 100.0, 2),
            ))
    pl.DataFrame(inv_rows).write_csv(OUT_DIR / "c9_scoring_rule_inversion.csv")

    # --- 表 3：段位组内真实实力分布与跨段重叠度（使用 2021-2025 最高段位，每组 >= 20 人） ---
    peak_df = df.group_by("account_id").agg([
        pl.len().alias("n"),
        pl.col("dan").max().alias("max_dan"),
    ])
    aid_to_idx = {int(a): i for i, a in enumerate(uniq_aids)}
    max_dan_arr = np.full(len(uniq_aids), -1, dtype=np.int8)
    for r in peak_df.iter_rows(named=True):
        max_dan_arr[aid_to_idx[int(r["account_id"])]] = int(r["max_dan"])

    ov_rows = []
    groups = [
        ("仅七段(16)", lambda d: d == 16),
        ("最高八段(17)", lambda d: d == 17),
        ("最高九段(18)", lambda d: d == 18),
        ("最高十段/天凤位(≥19)", lambda d: d >= 19),
    ]
    for min_g in (200, 500):
        elig = n_vec >= min_g
        for sk, lab_sk in (("rank", "平均顺位"), ("pt7", "七段配分净PT")):
            vals = fits[sk]["cor"].post_mean
            lb = (sk == "rank")
            # 缓存各组数值以便计算跨段重叠
            g_vals = {}
            for gname, gfn in groups:
                m_g = elig & gfn(max_dan_arr)
                g_vals[gname] = vals[m_g]

            top_g = g_vals["最高十段/天凤位(≥19)"]
            med_10 = float(np.median(top_g))
            for gname, gfn in groups:
                v = g_vals[gname]
                if len(v) < 20:
                    continue
                # 该组随机一人强于十段组随机一人的概率（Mann-Whitney U / 交叉概率）
                if lb:
                    p_beat_10 = float(np.mean(v[:, None] < top_g[None, :]))
                    pct_beat_10_med = float(np.mean(v < med_10))
                else:
                    p_beat_10 = float(np.mean(v[:, None] > top_g[None, :]))
                    pct_beat_10_med = float(np.mean(v > med_10))
                ov_rows.append(dict(
                    min_games=min_g,
                    metric=sk,
                    metric_cn=lab_sk,
                    peak_dan_group=gname,
                    n_acc=int(len(v)),
                    mean_eb=round(float(np.mean(v)), 4),
                    sd_eb=round(float(np.std(v, ddof=1)), 4),
                    p10=round(float(np.quantile(v, 0.10)), 4),
                    p25=round(float(np.quantile(v, 0.25)), 4),
                    p50=round(float(np.quantile(v, 0.50)), 4),
                    p75=round(float(np.quantile(v, 0.75)), 4),
                    p90=round(float(np.quantile(v, 0.90)), 4),
                    prob_beat_random_10dan_pct=round(p_beat_10 * 100.0, 2),
                    share_above_10dan_median_pct=round(pct_beat_10_med * 100.0, 2),
                ))
    pl.DataFrame(ov_rows).write_csv(OUT_DIR / "c9_dan_distribution_overlap.csv")

    # --- 表 4：天凤凤凰桌真实人群分辨率表（基于 2021–2025 实测 s2 与 tau） ---
    res_rows = []
    # 使用全人群 (all) 与长记录人群 (≥500局) 两档真实方差 tau2
    for pop_tag, mask in (("2021-2025全体(≥50局)", n_vec >= 50), ("2021-2025常驻(≥500局)", n_vec >= 500)):
        idx = np.flatnonzero(mask)
        n_sub = n_vec[idx]
        for sk, lab_sk in (("rank", "平均顺位"), ("pt7", "七段配分净PT"), ("pt10", "十段配分净PT")):
            # 在该子群上重估 REML tau2（使用修正后数据避免幸存偏差压扁）
            w = W_RANK if sk == "rank" else (W_7DAN if sk == "pt7" else W_10DAN)
            c = w[rk - 1] - (L4 @ w)
            n_all, mc_all, ssc_all = segment_moments(c, chg)
            fit_sub = fit_hier_normal(n_all[idx], mc_all[idx], ssc_all[idx])
            tau2 = float(fit_sub.tau2)
            tau = float(np.sqrt(max(tau2, 1e-12)))
            s2_raw = fits[sk]["s2_raw"]
            s2_cor = fits[sk]["s2_cor"]

            for N in (200, 500, 1000, 2000, 3000, 5000, 10000):
                for kind, s2 in (("原始战绩", s2_raw), ("L5牌运修正", s2_cor)):
                    se = float(np.sqrt(s2 / N))
                    R = float(tau2 / (tau2 + s2 / N))
                    # 随机两人后验比较的理论精确平均把握与可分比例：
                    # 给定两人真实水平差 D ~ N(0, 2*tau2)，估计差 d_hat 的信噪比 kappa = sqrt(R / (1 - R))
                    # 把握 P = Phi(|Z| * sqrt(R / (1 - R)))，其中 Z ~ N(0, 1)
                    # 数学恒等式：E[P] = 1/2 + (1/pi) * arcsin(sqrt(R))
                    avg_cert = 0.5 + np.arcsin(np.sqrt(R)) / np.pi
                    # P >= q <=> |Z| >= z_q * sqrt((1 - R) / R)
                    def _sep(q):
                        thr = stats.norm.ppf(q) * np.sqrt((1.0 - R) / max(R, 1e-12))
                        return float(2.0 * (1.0 - stats.norm.cdf(thr)) * 100.0)

                    res_rows.append(dict(
                        population=pop_tag,
                        n_acc=int(len(idx)),
                        metric=sk,
                        metric_cn=lab_sk,
                        method=kind,
                        N_games=N,
                        tau_true=round(tau, 4),
                        single_game_sd=round(float(np.sqrt(s2)), 4),
                        se_at_N=round(se, 4),
                        diff_95_halfwidth=round(1.95996 * np.sqrt(2.0) * se, 4),
                        reliability_R_pct=round(R * 100.0, 2),
                        avg_pairwise_certainty_pct=round(avg_cert * 100.0, 2),
                        sep_p80_pct=round(_sep(0.80), 2),
                        sep_p90_pct=round(_sep(0.90), 2),
                        sep_p95_pct=round(_sep(0.95), 2),
                    ))
    pl.DataFrame(res_rows).write_csv(OUT_DIR / "c9_tenhou_resolution_table.csv")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 2021–2025 Tenhou luck-corrected table...", flush=True)
    df = load_2125_table()
    print(f"Loaded {df.height:,} seat rows, {df['account_id'].n_unique():,} accounts.", flush=True)

    print("Loading 2021–2024 DEC-1 table...", flush=True)
    dec = load_2124_dec1()

    print("1/3 Running within-account cross-dan shift analysis...", flush=True)
    df_shift = run_within_account_dan_shift(df, dec)
    df_shift.write_csv(OUT_DIR / "c9_within_account_dan_shift.csv")

    print("2/3 Running scoring-rule inversion, FOSD, dan overlap & resolution table...", flush=True)
    run_scoring_inversion_and_overlap(df)

    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_sec=round(time.time() - t0, 2),
        rows_2125=int(df.height),
        n_accounts_2125=int(df["account_id"].n_unique()),
        outputs=[
            "c9_within_account_dan_shift.csv",
            "c9_within_account_style_shift.csv",
            "c9_scoring_rule_inversion.csv",
            "c9_dan_distribution_overlap.csv",
            "c9_tenhou_resolution_table.csv",
        ],
    )
    (OUT_DIR / "c9_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ACC-C9 DONE in {meta['elapsed_sec']}s ===", flush=True)

    pl.Config.set_tbl_rows(50)
    pl.Config.set_tbl_cols(20)
    print("\n--- Within-account dan shift ---")
    print(df_shift)
    print("\n--- Within-account style shift (DEC-1) ---")
    print(pl.read_csv(OUT_DIR / "c9_within_account_style_shift.csv"))
    print("\n--- Scoring rule inversion & FOSD ---")
    print(pl.read_csv(OUT_DIR / "c9_scoring_rule_inversion.csv"))
    print("\n--- Dan distribution overlap (min_games=500) ---")
    print(pl.read_csv(OUT_DIR / "c9_dan_distribution_overlap.csv").filter(pl.col("min_games") == 500))


if __name__ == "__main__":
    main()
