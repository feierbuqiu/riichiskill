"""ACC-1 / ACC-2 / ACC-3：天凤凤凰桌 2021–2024 年账号层可靠度、方差分量、赛前不可预测与定理六恒等式、层级后验与随时有效区间检验。

合规硬约束：
  - 只使用 2021–2024 年未封存数据（VAL-3a L4F_rep_{2021,2022} 与 L5_main_{2023,2024}，以及 2009–2022 赛前段位史）；严禁触碰 2025 年数据；
  - 绝不读取玩家名字（不打开 accounts.parquet）；
  - 账号层明细表仅写入 WSL 本机 ~/riichiskill/runs/acc/tenhou_accounts_2021_2024.parquet（权限 600），且账号列一律改用 ACC-0 保密随机编号 sid；
  - 项目文件夹 results/acc/ 仅写入每格不少于 20 个账号的聚合汇总表（含《证明包设计_v2.md》第八节“验群体，不验人”的分段位群体汇总）。
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from riichiskill.account.basic import sample_mean_ci, segment_moments
from riichiskill.account.checks import group_z, identity_statistics, pregame_features, predictability_test
from riichiskill.account.cs import asymp_cs_scan, asymp_rho
from riichiskill.account.hier import fit_hier_normal

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "acc"
DATA_ROOT = Path.home() / "riichiskill"
PRIV_OUT = DATA_ROOT / "runs" / "acc" / "tenhou_accounts_2021_2024.parquet"

CATS = ("start", "deal", "ind", "draw", "ura")
METRICS = {
    "7dan_pt": ("七段配分净PT", np.array([90.0, 45.0, 0.0, -135.0]), True),
    "10dan_pt": ("十段配分净PT", np.array([90.0, 45.0, 0.0, -180.0]), True),
    "avg_rank": ("平均顺位", np.array([1.0, 2.0, 3.0, 4.0]), False),
}
Z80 = float(stats.norm.ppf(0.90))
Z95 = float(stats.norm.ppf(0.975))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def load_period(years: tuple[int, ...], prefix: str) -> pl.DataFrame:
    cdir = DATA_ROOT / "runs" / "luck_big" / "corrections"
    sdir = DATA_ROOT / "catalog" / "seats"
    key = pl.read_parquet(DATA_ROOT / "secret" / "account_key.parquet")
    dfs = []
    for yr in years:
        dc = pl.read_parquet(cdir / f"{prefix}_{yr}.parquet")
        ds = pl.read_parquet(sdir / f"{yr}.parquet", columns=["game_id", "date", "seat", "account_id", "dan", "rate"])
        j = dc.join(ds, on=["game_id", "seat"], how="inner").join(key, on="account_id", how="inner").drop("account_id")
        dfs.append(j)
    df = pl.concat(dfs).sort(["sid", "date", "game_id"])
    # 合并五类修正项的 4 名次分量
    r_exprs = [sum(pl.col(f"{c}_r{r}") for c in CATS).alias(f"L_r{r}") for r in range(1, 5)]
    return df.select(["sid", "date", "game_id", "final_rank", "dan", "rate"] + r_exprs)


def load_pre2023_max_dan() -> pl.DataFrame:
    """读取 2009–2022 年各账号的历史最高段位（严格赛前公开事实，仅映射至 sid）。"""
    sdir = DATA_ROOT / "catalog" / "seats"
    key = pl.read_parquet(DATA_ROOT / "secret" / "account_key.parquet")
    lfs = [pl.scan_parquet(sdir / f"{yr}.parquet").select(["account_id", "dan"]) for yr in range(2009, 2023)]
    mx = pl.concat(lfs).group_by("account_id").agg([
        pl.col("dan").max().alias("pre_max_dan"),
        pl.len().alias("pre_games"),
    ]).collect()
    return mx.join(key, on="account_id", how="inner").drop("account_id")


def _extract_csr(df: pl.DataFrame, w: np.ndarray):
    sids = df["sid"].to_numpy().astype(np.int64)
    rk = df["final_rank"].to_numpy().astype(np.int64)
    L4 = np.column_stack([df[f"L_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
    y = w[rk - 1]
    L = L4 @ w
    c = y - L
    dan = df["dan"].to_numpy().astype(np.float64)
    rate = df["rate"].to_numpy().astype(np.float64)
    chg = np.flatnonzero(np.r_[True, sids[1:] != sids[:-1], True])
    u_sids = sids[chg[:-1]]
    return u_sids, chg.astype(np.int64), y, L, c, dan, rate, rk


def run_acc1_and_groups(df2324: pl.DataFrame, df2122: pl.DataFrame, pre_dan: pl.DataFrame) -> tuple[list[dict], list[dict]]:
    rel_rows: list[dict] = []
    grp_rows: list[dict] = []

    for pname, df in (("2023_2024_L5", df2324), ("2021_2022_L4F", df2122)):
        for mkey, (mcn, w, _) in METRICS.items():
            u_sids, off, y, L, c, dan, rate, _ = _extract_csr(df, w)
            ny, my, ssy = segment_moments(y, off)
            nc, mc, ssc = segment_moments(c, off)

            # 按奇偶场拆半算样本内相关与可靠度
            pos_in = np.arange(len(y)) - np.repeat(off[:-1], ny)
            even = (pos_in & 1) == 0

            for min_g in (200, 500, 1000):
                m = ny >= min_g
                na = int(m.sum())
                if na < 20:
                    continue
                hy = fit_hier_normal(ny[m], my[m], ssy[m])
                hc = fit_hier_normal(nc[m], mc[m], ssc[m])
                s2_raw = float(ssy[m].sum() / (ny[m] - 1).sum())
                s2_cor = float(ssc[m].sum() / (nc[m] - 1).sum())

                # 奇偶拆半相关（只用恰好打满 min_g 局的前 min_g 局）
                m_idx = np.flatnonzero(m)
                ey, oy, ec, oc = np.empty(na), np.empty(na), np.empty(na), np.empty(na)
                for ii, aidx in enumerate(m_idx):
                    a = int(off[aidx])
                    b = a + min_g
                    ya_, ca_ = y[a:b], c[a:b]
                    ey[ii], oy[ii] = ya_[0::2].mean(), ya_[1::2].mean()
                    ec[ii], oc[ii] = ca_[0::2].mean(), ca_[1::2].mean()
                r_half_raw = float(np.corrcoef(ey, oy)[0, 1])
                r_half_cor = float(np.corrcoef(ec, oc)[0, 1])
                sb_raw = 2.0 * r_half_raw / (1.0 + r_half_raw) if r_half_raw > 0 else 0.0
                sb_cor = 2.0 * r_half_cor / (1.0 + r_half_cor) if r_half_cor > 0 else 0.0
                rel_reml_raw = float(hy.tau2 / (hy.tau2 + s2_raw / min_g)) if hy.tau2 > 0 else 0.0
                rel_reml_cor = float(hc.tau2 / (hc.tau2 + s2_cor / min_g)) if hc.tau2 > 0 else 0.0

                rel_rows.append(dict(
                    period=pname, metric=mkey, metric_cn=mcn, min_games=min_g, n_acc=na,
                    s2_raw=round(s2_raw, 4), s2_corr=round(s2_cor, 4),
                    within_var_ratio=round(s2_cor / s2_raw, 4),
                    tau_sd_raw_reml=round(float(np.sqrt(hy.tau2)), 4),
                    tau_sd_corr_reml=round(float(np.sqrt(hc.tau2)), 4),
                    split_half_r_raw=round(r_half_raw, 4),
                    split_half_r_corr=round(r_half_cor, 4),
                    sb_reliability_raw=round(sb_raw, 4),
                    sb_reliability_corr=round(sb_cor, 4),
                    reml_reliability_at_N_raw=round(rel_reml_raw, 4),
                    reml_reliability_at_N_corr=round(rel_reml_cor, 4),
                ))

            # 验群体不验人（仅 2023–2024 主评价期 + 严格赛前 2009–2022 最高段位分组，每组 ≥ 20 账号）
            if pname == "2023_2024_L5" and mkey in ("7dan_pt", "avg_rank"):
                hc_all = fit_hier_normal(nc, mc, ssc)
                hy_all = fit_hier_normal(ny, my, ssy)
                acc_df = pl.DataFrame({
                    "sid": u_sids, "n": nc, "raw_mean": my, "corr_mean": mc,
                    "raw_eb": hy_all.post_mean, "corr_eb": hc_all.post_mean,
                }).join(pre_dan, on="sid", how="left").filter(pl.col("n") >= 100)
                for glab, cond in (
                    ("赛前仅七段(max=16)", pl.col("pre_max_dan") == 16),
                    ("赛前到过八段(max=17)", pl.col("pre_max_dan") == 17),
                    ("赛前到过九段(max=18)", pl.col("pre_max_dan") == 18),
                    ("赛前到过十段/天凤位(max≥19)", pl.col("pre_max_dan") >= 19),
                    ("2023后新进凤凰桌(无赛前记录)", pl.col("pre_max_dan").is_null()),
                ):
                    sub = acc_df.filter(cond)
                    if sub.height < 20:
                        continue
                    ce = sub["corr_eb"].to_numpy()
                    cm = sub["corr_mean"].to_numpy()
                    rm = sub["raw_mean"].to_numpy()
                    q10, q50, q90 = np.quantile(ce, [0.10, 0.50, 0.90])
                    grp_rows.append(dict(
                        period=pname, metric=mkey, metric_cn=mcn, pregame_group=glab, n_acc=int(sub.height),
                        mean_games=round(float(sub["n"].mean()), 1),
                        raw_mean_avg=round(float(rm.mean()), 4),
                        corr_mean_avg=round(float(cm.mean()), 4),
                        corr_eb_mean=round(float(ce.mean()), 4),
                        corr_eb_sd=round(float(ce.std(ddof=1)), 4),
                        corr_eb_p10=round(float(q10), 4),
                        corr_eb_p50=round(float(q50), 4),
                        corr_eb_p90=round(float(q90), 4),
                    ))
    return rel_rows, grp_rows


def run_acc2(df2324: pl.DataFrame, df2122: pl.DataFrame) -> list[dict]:
    """ACC-2：赛前不可预测检验 + 定理六两条恒等式（按严格赛前分组）。"""
    rows: list[dict] = []
    for pname, df in (("2023_2024_L5", df2324), ("2021_2022_L4F", df2122)):
        for mkey in ("7dan_pt", "avg_rank"):
            mcn, w, _ = METRICS[mkey]
            u_sids, off, y, L, c, dan, rate, _ = _extract_csr(df, w)
            # 1. 赛前不可预测检验（加 rate 列）
            X4, valid = pregame_features(y, c, dan, off, n_min=20)
            X5 = np.column_stack([X4, rate])
            pt = predictability_test(L, X5, valid, off, seed=20261205)
            rows.append(dict(
                period=pname, metric=mkey, metric_cn=mcn, check_type="pregame_predictability",
                group="all_valid_ge20_prior", n_obs_or_acc=pt["n_test_rows"],
                stat1_name="r2_oos", stat1_val=round(pt["r2_oos"], 6),
                stat2_name="z_improve", stat2_val=round(pt["z_improve"], 3),
                pass_flag=(pt["r2_oos"] <= 0.0005 and abs(pt["z_improve"]) < 2.5),
            ))

            # 2. 定理六两条恒等式：取 >= 100 局账号，按前 50 局修正均分中位数分高低两组，检验第 51 局起的后半段 S_i 与 Q_i
            ny = np.diff(off)
            ge100 = np.flatnonzero(ny >= 100)
            pre50 = np.array([c[off[i]:off[i] + 50].mean() for i in ge100])
            med = float(np.median(pre50))
            L_post_list, post_lens = [], []
            for i in ge100:
                L_post_list.append(L[off[i] + 50:off[i + 1]])
                post_lens.append(int(off[i + 1] - off[i] - 50))
            off_p = np.r_[0, np.cumsum(post_lens)].astype(np.int64)
            S_i, Q_i = identity_statistics(np.concatenate(L_post_list), off_p)
            for glab, mk in (("pre50_top_half", pre50 >= med), ("pre50_bot_half", pre50 < med)):
                zs = group_z(S_i, mk)
                zq = group_z(Q_i, mk)
                rows.append(dict(
                    period=pname, metric=mkey, metric_cn=mcn, check_type="thm6_identities_post50",
                    group=glab, n_obs_or_acc=zs["n"],
                    stat1_name="z_sumL", stat1_val=round(zs["z"], 3),
                    stat2_name="z_quad", stat2_val=round(zq["z"], 3),
                    pass_flag=(abs(zs["z"]) < 2.5 and abs(zq["z"]) < 2.5),
                ))
    return rows


def run_acc3_out_of_time(df2122: pl.DataFrame, df2324: pl.DataFrame) -> tuple[list[dict], pl.DataFrame]:
    """ACC-3：用 2021–2022 历史（L4F）做层级后验与随时有效区间，向前预测 2023–2024 未修正真实成绩与修正成绩（同场赛马）。"""
    rows: list[dict] = []
    # 只在七段净 PT 与平均顺位两主口径上做完整前瞻赛马
    priv_tables = []

    for mkey in ("7dan_pt", "avg_rank"):
        mcn, w, higher_better = METRICS[mkey]
        s1, off1, y1, L1, c1, dan1, rate1, rk1 = _extract_csr(df2122, w)
        s2, off2, y2, L2, c2, dan2, rate2, rk2 = _extract_csr(df2324, w)

        n1, my1, ssy1 = segment_moments(y1, off1)
        _, mc1, ssc1 = segment_moments(c1, off1)
        hy1 = fit_hier_normal(n1, my1, ssy1)
        hc1 = fit_hier_normal(n1, mc1, ssc1)
        lo_hc80, hi_hc80 = hc1.interval(0.80)
        lo_hc95, hi_hc95 = hc1.interval(0.95)

        # 2021–2022 末局段位、末局 R 值、安定段位
        last_idx = off1[1:] - 1
        end_dan1 = dan1[last_idx]
        end_rate1 = rate1[last_idx]
        sdan1 = np.full(len(s1), np.nan)
        for i in range(len(s1)):
            rseg = rk1[off1[i]:off1[i + 1]]
            n4 = int(np.sum(rseg == 4))
            if n4 > 0:
                sdan1[i] = (6.0 * int(np.sum(rseg == 1)) + 3.0 * int(np.sum(rseg == 2))) / n4 - 2.0

        # 随时有效区间半宽对比（2021–2022 终点）
        sd_y1 = float(y1.std(ddof=0))
        sd_c1 = float(c1.std(ddof=0))
        lo_cs_y, hi_cs_y, _ = asymp_cs_scan(y1, off1, asymp_rho(500.0, sd_y1, 0.05), 0.05, 30, np.zeros(len(y1)))
        lo_cs_c, hi_cs_c, _ = asymp_cs_scan(c1, off1, asymp_rho(500.0, sd_c1, 0.05), 0.05, 30, np.zeros(len(c1)))
        cs_w_y = hi_cs_y - lo_cs_y
        cs_w_c = hi_cs_c - lo_cs_c

        # 2023–2024 真实结果
        n2, my2, ssy2 = segment_moments(y2, off2)
        _, mc2, ssc2 = segment_moments(c2, off2)
        s2_fut_raw = float(ssy2[n2 >= 2].sum() / (n2[n2 >= 2] - 1).sum())
        s2_fut_cor = float(ssc2[n2 >= 2].sum() / (n2[n2 >= 2] - 1).sum())

        t1 = pl.DataFrame({
            "sid": s1, "n_hist": n1, "end_dan": end_dan1, "end_rate": end_rate1, "stable_dan": sdan1,
            "raw_mean": my1, "corr_mean": mc1,
            "raw_eb": hy1.post_mean, "raw_eb_sd": hy1.post_sd,
            "corr_eb": hc1.post_mean, "corr_eb_sd": hc1.post_sd,
            "cs_width_raw": cs_w_y, "cs_width_corr": cs_w_c,
        })
        t2 = pl.DataFrame({"sid": s2, "n_fut": n2, "fut_raw": my2, "fut_corr": mc2})
        joined = t1.join(t2, on="sid", how="inner")

        if mkey == "7dan_pt":
            priv_tables.append(t1.with_columns(pl.lit("2021_2022_7dan_pt").alias("tag")))

        for min_h, min_f in ((100, 100), (300, 100), (500, 200)):
            sub = joined.filter((pl.col("n_hist") >= min_h) & (pl.col("n_fut") >= min_f))
            if sub.height < 20:
                continue
            nf = sub["n_fut"].to_numpy().astype(np.float64)
            wt = nf / nf.sum()
            yr = sub["fut_raw"].to_numpy()
            yc_ = sub["fut_corr"].to_numpy()
            cs_ratio = float(np.nanmedian(sub["cs_width_corr"].to_numpy() / sub["cs_width_raw"].to_numpy()))

            for mname, col, sd_col, same_scale in (
                ("2022末段位(线性校准)", "end_dan", None, False),
                ("2022末R值(线性校准)", "end_rate", None, False),
                ("2021-22安定段位(线性校准)", "stable_dan", None, False),
                ("2021-22原始均分", "raw_mean", None, True),
                ("2021-22修正均分(L4F)", "corr_mean", None, True),
                ("2021-22原始层级后验", "raw_eb", "raw_eb_sd", True),
                ("2021-22修正层级后验(L4F)", "corr_eb", "corr_eb_sd", True),
            ):
                x = sub[col].to_numpy().astype(np.float64)
                ok = np.isfinite(x)
                xv, yrv, ycv, wv, nfv = x[ok], yr[ok], yc_[ok], wt[ok], nf[ok]
                wv = wv / wv.sum()
                # 线性相关（按方向统一为正相关 = 越强越准）
                r_raw = float(np.corrcoef(xv, yrv)[0, 1])
                r_cor = float(np.corrcoef(xv, ycv)[0, 1])
                if (not same_scale) and (not higher_better):
                    r_raw, r_cor = -r_raw, -r_cor

                # 同尺度指标直接算无改装 MSE 与预测区间覆盖；非同尺度指标用 2 折交叉线性校准算公平 MSE
                if same_scale:
                    mse_raw = float(np.sum(wv * (yrv - xv) ** 2))
                    mse_cor = float(np.sum(wv * (ycv - xv) ** 2))
                    slp_cor = float(np.cov(xv, ycv, ddof=1)[0, 1] / np.var(xv, ddof=1))
                else:
                    # 2 折按行奇偶交叉线性映射到目标尺度
                    pred_r = np.empty_like(xv)
                    pred_c = np.empty_like(xv)
                    for fo in (0, 1):
                        tr_m = (np.arange(len(xv)) & 1) != fo
                        te_m = ~tr_m
                        A_tr = np.column_stack([np.ones(tr_m.sum()), xv[tr_m]])
                        A_te = np.column_stack([np.ones(te_m.sum()), xv[te_m]])
                        b_r, *_ = np.linalg.lstsq(A_tr * np.sqrt(wv[tr_m])[:, None], yrv[tr_m] * np.sqrt(wv[tr_m]), rcond=None)
                        b_c, *_ = np.linalg.lstsq(A_tr * np.sqrt(wv[tr_m])[:, None], ycv[tr_m] * np.sqrt(wv[tr_m]), rcond=None)
                        pred_r[te_m] = A_te @ b_r
                        pred_c[te_m] = A_te @ b_c
                    mse_raw = float(np.sum(wv * (yrv - pred_r) ** 2))
                    mse_cor = float(np.sum(wv * (ycv - pred_c) ** 2))
                    slp_cor = float("nan")

                cov80_r = cov95_r = cov80_c = cov95_c = float("nan")
                if sd_col is not None:
                    sdv = sub[sd_col].to_numpy()[ok]
                    tot_sd_r = np.sqrt(sdv ** 2 + s2_fut_raw / nfv)
                    tot_sd_c = np.sqrt(sdv ** 2 + s2_fut_cor / nfv)
                    cov80_r = float(np.mean(np.abs(yrv - xv) <= Z80 * tot_sd_r))
                    cov95_r = float(np.mean(np.abs(yrv - xv) <= Z95 * tot_sd_r))
                    cov80_c = float(np.mean(np.abs(ycv - xv) <= Z80 * tot_sd_c))
                    cov95_c = float(np.mean(np.abs(ycv - xv) <= Z95 * tot_sd_c))

                rows.append(dict(
                    metric=mkey, metric_cn=mcn, min_hist=min_h, min_fut=min_f, n_acc=int(ok.sum()),
                    method=mname,
                    corr_with_fut_raw=round(r_raw, 4),
                    corr_with_fut_corr=round(r_cor, 4),
                    wmse_fut_raw=round(mse_raw, 4),
                    wmse_fut_corr=round(mse_cor, 4),
                    slope_fut_corr=(round(slp_cor, 3) if np.isfinite(slp_cor) else ""),
                    cov80_fut_raw=(round(cov80_r, 4) if np.isfinite(cov80_r) else ""),
                    cov95_fut_raw=(round(cov95_r, 4) if np.isfinite(cov95_r) else ""),
                    cov80_fut_corr=(round(cov80_c, 4) if np.isfinite(cov80_c) else ""),
                    cov95_fut_corr=(round(cov95_c, 4) if np.isfinite(cov95_c) else ""),
                    cs_width_ratio_corr_vs_raw=(round(cs_ratio, 4) if mname == "2021-22修正层级后验(L4F)" else ""),
                ))
    return rows, priv_tables[0]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] 加载天凤 2021–2024 年 VAL-3a 修正表并映射至 ACC-0 保密随机编号 sid...", flush=True)
    df2122 = load_period((2021, 2022), "L4F_rep")
    df2324 = load_period((2023, 2024), "L5_main")
    pre_dan = load_pre2023_max_dan()

    print("[2/4] 运行 ACC-1（可靠度、方差分量与赛前段位群体对照）...", flush=True)
    rel_rows, grp_rows = run_acc1_and_groups(df2324, df2122, pre_dan)
    write_csv(OUT_DIR / "acc1_reliability_and_variance.csv", rel_rows)
    write_csv(OUT_DIR / "acc1_pregame_dan_groups.csv", grp_rows)

    print("[3/4] 运行 ACC-2（赛前不可预测检验与定理六两条恒等式）...", flush=True)
    acc2_rows = run_acc2(df2324, df2122)
    write_csv(OUT_DIR / "acc2_unpredictability_and_thm6.csv", acc2_rows)

    print("[4/4] 运行 ACC-3（2021–2022 → 2023–2024 跨期前瞻赛马、层级后验与随时有效区间）...", flush=True)
    acc3_rows, priv_df = run_acc3_out_of_time(df2122, df2324)
    write_csv(OUT_DIR / "acc3_out_of_time_race.csv", acc3_rows)

    # 账号层明细仅存本机 WSL（权限 600，仅含 sid）
    PRIV_OUT.parent.mkdir(parents=True, exist_ok=True)
    priv_df.write_parquet(PRIV_OUT)
    os.chmod(PRIV_OUT, 0o600)

    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_sec=round(time.time() - t0, 1),
        rows_2122=int(df2122.height), rows_2324=int(df2324.height),
        private_sid_table_mode=oct(os.stat(PRIV_OUT).st_mode & 0o777),
        note="仅用 2009–2024 年未封存数据；项目文件夹 results/acc/ 仅含每格 ≥ 20 账号的汇总表，不含账号名或编号。",
    )
    (OUT_DIR / "summary_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ACC-1/2/3 完成（{time.time() - t0:.1f} 秒），输出至 {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
