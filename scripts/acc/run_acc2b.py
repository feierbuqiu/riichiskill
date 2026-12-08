"""ACC-2b：合成账号检验（不含个人结果的已知真值检验，对应《证明包设计_v2.md》第三、四节）。

把真实对局的座位打散重拼成合成账号，噪声是真实对局的原样噪声、真值严格已知、不对应任何真实账号。
在两套数据上独立运行：
  1. 天凤凤凰桌 2023–2024 年（VAL-3a L5 修正项，141 万个真实座位；七段配分净 PT [+90, +45, 0, -135] 与平均顺位两口径）；
  2. 雀魂王座之间 2019–2024 年（MS-4 A1 修正项，267 万个真实座位；王座规则雀圣二完整得分口径）。

绝不打开 accounts.parquet、绝不触碰 2025/2026 年封存数据、不输出任何合成或真实单个账号记录，只向 results/acc2b/ 写入汇总表（每格不少于 1,000 个合成账号）。

三种拼法：
  A. 随机拼假账号（Construction A）：真值 = 池子精确均值；核对无偏性、方差降幅、95% 普通区间与随时有效区间覆盖率。
  B. 按赛前信息的高低池按比例混合（Construction B）：池子只按赛前信息划分（天凤用赛前段位与赛前 R 值；王座之间用此前 ≥ 100 局的赛前修正均分，严格不含本局及之后信息）；
     先核对高低池各自修正项均值 ≈ 0 且高低池真差距在原始与修正后一致（证明修正不吃实力）；再按混合权重 w_i ~ Uniform(0,1) 拼出真值已知的合成账号，
     对比原始均值、修正均值、原始层级后验、修正层级后验的偏差、RMSE、相关、校准斜率、两两排序准确率及区间覆盖。
  C. 带停手规则的假账号（Construction C）：按累计原始得分设降段下限与目标上限停手（依赖战绩的有界停时）；
     核对停手下的样本均值偏差（原始 vs 修正）、定理六两条鞅恒等式（累计修正项和、平方差）、普通 95% 区间覆盖崩塌与随时有效区间 / 层级后验的覆盖保持。
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from riichiskill.account.basic import sample_mean_ci, segment_moments
from riichiskill.account.checks import identity_statistics
from riichiskill.account.cs import asymp_cs_scan, asymp_rho
from riichiskill.account.hier import fit_hier_normal

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "acc2b"
DATA_ROOT = Path.home() / "riichiskill"

Z95 = float(stats.norm.ppf(0.975))
W_7DAN = np.array([90.0, 45.0, 0.0, -135.0])
W_RANK = np.array([1.0, 2.0, 3.0, 4.0])


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def load_tenhou_pool() -> dict:
    """加载天凤 2023–2024 年 VAL-3a L5 修正表并按 (game_id, seat) 拼入赛前段位与赛前 R 值（不读账号名）。"""
    cdir = DATA_ROOT / "runs" / "luck_big" / "corrections"
    sdir = DATA_ROOT / "catalog" / "seats"
    dfs = []
    for yr in (2023, 2024):
        dc = pl.read_parquet(cdir / f"L5_main_{yr}.parquet")
        ds = pl.read_parquet(sdir / f"{yr}.parquet", columns=["game_id", "seat", "dan", "rate"])
        dfs.append(dc.join(ds, on=["game_id", "seat"], how="inner"))
    df = pl.concat(dfs)
    rk = df["final_rank"].to_numpy().astype(np.int64)  # 1..4
    L4 = np.zeros((df.height, 4), dtype=np.float64)
    for cat in ("start", "deal", "ind", "draw", "ura"):
        for r in range(1, 5):
            L4[:, r - 1] += df[f"{cat}_r{r}"].to_numpy().astype(np.float64)
    dan = df["dan"].to_numpy().astype(np.int64)
    rate = df["rate"].to_numpy().astype(np.float64)

    # 七段配分（主量）与平均顺位（对照）
    y_pt = W_7DAN[rk - 1]
    L_pt = L4 @ W_7DAN
    c_pt = y_pt - L_pt

    y_rk = W_RANK[rk - 1]
    L_rk = L4 @ W_RANK
    c_rk = y_rk - L_rk

    # 符号与方差降幅硬断言
    vr_pt = float(np.var(c_pt) / np.var(y_pt))
    vr_rk = float(np.var(c_rk) / np.var(y_rk))
    assert 0.45 < vr_pt < 0.56, f"天凤七段配分方差比异常：{vr_pt:.4f}"
    assert 0.45 < vr_rk < 0.55, f"天凤平均顺位方差比异常：{vr_rk:.4f}"

    # 严格赛前高低池：高池 = 赛前段位 ≥ 18（九段以上）且 R 值在前 35%；低池 = 赛前段位 == 16（七段）且 R 值在后 35%
    q65 = float(np.quantile(rate, 0.65))
    q35 = float(np.quantile(rate, 0.35))
    hi_m = (dan >= 18) & (rate >= q65)
    lo_m = (dan == 16) & (rate <= q35)
    assert hi_m.sum() >= 50_000 and lo_m.sum() >= 50_000, f"天凤高低池样本不足：{hi_m.sum()}, {lo_m.sum()}"

    return {
        "tenhou_7dan": dict(
            dataset="天凤凤凰桌 2023–2024（VAL-3a L5，七段配分净 PT）",
            short="tenhou_7dan",
            higher_better=True,
            y=y_pt, L=L_pt, c=c_pt, hi=hi_m, lo=lo_m,
            var_ratio=vr_pt, stop_floor=-1800.0, stop_ceil=2400.0,
        ),
        "tenhou_rank": dict(
            dataset="天凤凤凰桌 2023–2024（VAL-3a L5，平均顺位）",
            short="tenhou_rank",
            higher_better=False,
            y=y_rk, L=L_rk, c=c_rk, hi=hi_m, lo=lo_m,
            var_ratio=vr_rk, stop_floor=-22.0, stop_ceil=22.0,  # 累计 (2.5 - rank)
        ),
    }


def load_majsoul_pool() -> dict:
    """加载雀魂王座之间 2019–2024 年 MS-4 A1 修正表，只用此前 ≥ 100 局的严格赛前修正均分划高低池，随后丢弃账号编号。"""
    p = DATA_ROOT / "ms" / "runs" / "ind1" / "throne_games.parquet"
    df = pl.read_parquet(p, columns=["acc", "pos", "y", "L"]).sort(["acc", "pos"])
    acc = df["acc"].to_numpy().astype(np.int64)
    pos = df["pos"].to_numpy().astype(np.int64)
    y = df["y"].to_numpy().astype(np.float64)
    L = df["L"].to_numpy().astype(np.float64)
    ok = np.isfinite(y) & np.isfinite(L)
    acc, pos, y, L = acc[ok], pos[ok], y[ok], L[ok]
    c = y - L

    # 严格赛前累计均值（仅用 0..pos-1，不含本局）
    chg = np.flatnonzero(np.r_[True, acc[1:] != acc[:-1], True])
    prior_cnt = np.zeros(len(c), dtype=np.int64)
    prior_mean = np.full(len(c), np.nan, dtype=np.float64)
    for k in range(len(chg) - 1):
        a, b = int(chg[k]), int(chg[k + 1])
        m = b - a
        if m <= 100:
            continue
        cs = np.cumsum(c[a:b - 1])
        cnt = np.arange(1, m, dtype=np.int64)
        prior_cnt[a + 1:b] = cnt
        prior_mean[a + 1:b] = cs / cnt

    # 丢弃 acc，不再保留任何账号标识
    del acc

    vr = float(np.var(c) / np.var(y))
    assert 0.45 < vr < 0.58, f"王座之间方差比异常：{vr:.4f}"

    elig = prior_cnt >= 100
    pm_e = prior_mean[elig]
    q75 = float(np.quantile(pm_e, 0.75))
    q25 = float(np.quantile(pm_e, 0.25))
    hi_m = elig & (prior_mean >= q75)
    lo_m = elig & (prior_mean <= q25)
    assert hi_m.sum() >= 100_000 and lo_m.sum() >= 100_000, f"王座高低池样本不足：{hi_m.sum()}, {lo_m.sum()}"

    return {
        "ms_throne": dict(
            dataset="雀魂王座之间 2019–2024（MS-4 A1，雀圣二完整得分）",
            short="ms_throne",
            higher_better=True,
            y=y, L=L, c=c, hi=hi_m, lo=lo_m,
            var_ratio=vr, stop_floor=-2500.0, stop_ceil=3500.0,
        )
    }


def _pairwise_acc(pred: np.ndarray, truth: np.ndarray, higher_better: bool) -> float:
    """随机抽 200,000 对真值不同的合成账号，判对先后的比例（预测相等计 0.5）。"""
    rng = np.random.default_rng(777)
    n = len(pred)
    i = rng.integers(0, n, size=200_000)
    j = rng.integers(0, n, size=200_000)
    ok = truth[i] != truth[j]
    i, j = i[ok], j[ok]
    tie = pred[i] == pred[j]
    if higher_better:
        strict_good = (~tie) & ((pred[i] > pred[j]) == (truth[i] > truth[j]))
    else:
        strict_good = (~tie) & ((pred[i] < pred[j]) == (truth[i] < truth[j]))
    return float((strict_good.sum() + 0.5 * tie.sum()) / len(i))


def run_construction_A(pool: dict, rng: np.random.Generator) -> list[dict]:
    """拼法 A：随机拼假账号（真值 = 池子精确均值）。"""
    y, c, L = pool["y"], pool["c"], pool["L"]
    n_pool = len(y)
    truth_y = float(y.mean())
    truth_c = float(c.mean())
    sd_y = float(y.std(ddof=0))
    sd_c = float(c.std(ddof=0))
    rho_y = asymp_rho(500.0, sd_y, 0.05)
    rho_c = asymp_rho(500.0, sd_c, 0.05)

    M = 1_000
    rows = []
    for N in (50, 200, 500, 1000, 2000):
        idx = rng.integers(0, n_pool, size=(M, N))
        Y = y[idx]
        C = c[idx]
        mY, mC = Y.mean(1), C.mean(1)
        sY = Y.std(1, ddof=1)
        sC = C.std(1, ddof=1)
        cov_clt_y = float(np.mean(np.abs(mY - truth_y) <= Z95 * sY / np.sqrt(N)))
        cov_clt_c = float(np.mean(np.abs(mC - truth_c) <= Z95 * sC / np.sqrt(N)))

        offsets = np.arange(0, (M + 1) * N, N, dtype=np.int64)
        _, _, miss_y = asymp_cs_scan(Y.ravel(), offsets, rho_y, 0.05, 20, np.full(M * N, truth_y))
        _, _, miss_c = asymp_cs_scan(C.ravel(), offsets, rho_c, 0.05, 20, np.full(M * N, truth_c))
        cov_cs_y = float(np.mean(miss_y == 0))
        cov_cs_c = float(np.mean(miss_c == 0))

        vY, vC = float(np.var(mY, ddof=1)), float(np.var(mC, ddof=1))
        rows.append(dict(
            dataset=pool["short"], M_synth=M, N_games=N,
            pool_mean_raw=round(truth_y, 4), pool_mean_corr=round(truth_c, 4),
            bias_raw=round(float(mY.mean() - truth_y), 4),
            bias_corr=round(float(mC.mean() - truth_c), 4),
            emp_sd_raw=round(float(np.sqrt(vY)), 4),
            theo_sd_raw=round(sd_y / np.sqrt(N), 4),
            emp_sd_corr=round(float(np.sqrt(vC)), 4),
            theo_sd_corr=round(sd_c / np.sqrt(N), 4),
            var_ratio_emp=round(vC / vY, 4),
            equiv_mult=round(vY / vC, 3),
            clt95_cov_raw=round(cov_clt_y, 4),
            clt95_cov_corr=round(cov_clt_c, 4),
            cs95_cov_raw=round(cov_cs_y, 4),
            cs95_cov_corr=round(cov_cs_c, 4),
        ))
    return rows


def run_construction_B(pool: dict, rng: np.random.Generator) -> tuple[dict, list[dict]]:
    """拼法 B：按赛前信息的高低池按比例混合（真值严格已知）。"""
    hi, lo = pool["hi"], pool["lo"]
    y_hi, c_hi, L_hi = pool["y"][hi], pool["c"][hi], pool["L"][hi]
    y_lo, c_lo, L_lo = pool["y"][lo], pool["c"][lo], pool["L"][lo]

    # 1. 高低池无泄漏核对：L 在高池与低池均值均应接近 0，且真差距一致
    se_L_hi = float(L_hi.std(ddof=1) / np.sqrt(len(L_hi)))
    se_L_lo = float(L_lo.std(ddof=1) / np.sqrt(len(L_lo)))
    gap_raw = float(y_hi.mean() - y_lo.mean())
    gap_corr = float(c_hi.mean() - c_lo.mean())
    gap_diff = gap_corr - gap_raw
    se_gap_diff = float(np.hypot(se_L_hi, se_L_lo))
    pool_check = dict(
        dataset=pool["short"],
        n_hi=int(len(y_hi)), n_lo=int(len(y_lo)),
        mean_raw_hi=round(float(y_hi.mean()), 4), mean_raw_lo=round(float(y_lo.mean()), 4),
        mean_corr_hi=round(float(c_hi.mean()), 4), mean_corr_lo=round(float(c_lo.mean()), 4),
        mean_L_hi=round(float(L_hi.mean()), 4), z_L_hi=round(float(L_hi.mean() / se_L_hi), 2),
        mean_L_lo=round(float(L_lo.mean()), 4), z_L_lo=round(float(L_lo.mean() / se_L_lo), 2),
        gap_raw=round(gap_raw, 4), gap_corr=round(gap_corr, 4),
        gap_diff=round(gap_diff, 4), z_gap_diff=round(float(gap_diff / se_gap_diff), 2),
    )

    mu_hi_true = float(y_hi.mean())
    mu_lo_true = float(y_lo.mean())
    sd_y = float(pool["y"].std(ddof=0))
    sd_c = float(pool["c"].std(ddof=0))
    rho_y = asymp_rho(500.0, sd_y, 0.05)
    rho_c = asymp_rho(500.0, sd_c, 0.05)

    M = 1_000
    rows = []
    for N in (100, 200, 500, 1000, 2000):
        # 混合比例 w_i ~ Uniform(0, 1)，每账号恰好 n_hi_i 局高池 + (N - n_hi_i) 局低池并随机打乱顺序
        w = rng.uniform(0.0, 1.0, size=M)
        n_h = np.rint(w * N).astype(np.int64)
        w_exact = n_h / float(N)
        truth = w_exact * mu_hi_true + (1.0 - w_exact) * mu_lo_true

        Y = np.empty((M, N), dtype=np.float64)
        C = np.empty((M, N), dtype=np.float64)
        nh_pool, nl_pool = len(y_hi), len(y_lo)
        for i in range(M):
            kh = int(n_h[i])
            kl = N - kh
            ih = rng.integers(0, nh_pool, size=kh)
            il = rng.integers(0, nl_pool, size=kl)
            yi = np.concatenate([y_hi[ih], y_lo[il]])
            ci = np.concatenate([c_hi[ih], c_lo[il]])
            perm = rng.permutation(N)
            Y[i] = yi[perm]
            C[i] = ci[perm]

        offsets = np.arange(0, (M + 1) * N, N, dtype=np.int64)
        ny, my, ssy = segment_moments(Y.ravel(), offsets)
        nc, mc, ssc = segment_moments(C.ravel(), offsets)
        hy = fit_hier_normal(ny, my, ssy)
        hc = fit_hier_normal(nc, mc, ssc)
        lo_hy, hi_hy = hy.interval(0.95)
        lo_hc, hi_hc = hc.interval(0.95)
        lo_hy80, hi_hy80 = hy.interval(0.80)
        lo_hc80, hi_hc80 = hc.interval(0.80)

        # 随时有效区间（真值 = 每账号固定混合真值）
        tr_path = np.repeat(truth, N)
        _, _, miss_y = asymp_cs_scan(Y.ravel(), offsets, rho_y, 0.05, 20, tr_path)
        _, _, miss_c = asymp_cs_scan(C.ravel(), offsets, rho_c, 0.05, 20, tr_path)

        for method, est, lo95, hi95, lo80, hi80, cs_cov in (
            ("raw_mean", my, my - Z95 * np.sqrt(ssy / (N - 1) / N), my + Z95 * np.sqrt(ssy / (N - 1) / N), None, None, float(np.mean(miss_y == 0))),
            ("corr_mean", mc, mc - Z95 * np.sqrt(ssc / (N - 1) / N), mc + Z95 * np.sqrt(ssc / (N - 1) / N), None, None, float(np.mean(miss_c == 0))),
            ("raw_hier", hy.post_mean, lo_hy, hi_hy, lo_hy80, hi_hy80, None),
            ("corr_hier", hc.post_mean, lo_hc, hi_hc, lo_hc80, hi_hc80, None),
        ):
            err = est - truth
            bias = float(err.mean())
            rmse = float(np.sqrt(np.mean(err ** 2)))
            r = float(np.corrcoef(est, truth)[0, 1]) if np.std(est) > 1e-12 else 0.0
            slp = float(np.cov(est, truth, ddof=1)[0, 1] / np.var(est, ddof=1)) if np.var(est, ddof=1) > 1e-12 else float("nan")
            cov95 = float(np.mean((truth >= lo95) & (truth <= hi95)))
            cov80 = float(np.mean((truth >= lo80) & (truth <= hi80))) if lo80 is not None else float("nan")
            pair = _pairwise_acc(est, truth, pool["higher_better"])
            rows.append(dict(
                dataset=pool["short"], M_synth=M, N_games=N, method=method,
                true_tau_sd=round(float(np.std(truth, ddof=1)), 4),
                est_tau_sd=round(float(np.sqrt(hy.tau2 if method == "raw_hier" else hc.tau2)), 4) if "hier" in method else "",
                bias=round(bias, 4), rmse=round(rmse, 4),
                corr_truth=round(r, 4), slope_truth_on_est=round(slp, 4),
                pairwise_acc=round(pair, 4),
                cov80=(round(cov80, 4) if np.isfinite(cov80) else ""),
                cov95=round(cov95, 4),
                cs95_anytime=(round(cs_cov, 4) if cs_cov is not None else ""),
            ))
    return pool_check, rows


def run_construction_C(pool: dict, rng: np.random.Generator) -> list[dict]:
    """拼法 C：带停手规则的假账号（验证停手偏差、定理六恒等式、普通区间崩塌与随时有效区间/层级后验覆盖）。"""
    hi, lo = pool["hi"], pool["lo"]
    y_hi, c_hi, L_hi = pool["y"][hi], pool["c"][hi], pool["L"][hi]
    y_lo, c_lo, L_lo = pool["y"][lo], pool["c"][lo], pool["L"][lo]
    mu_hi_true, mu_lo_true = float(y_hi.mean()), float(y_lo.mean())
    base_mid = 0.5 * (mu_hi_true + mu_lo_true)

    M = 2_000
    N_max = 1_000
    n_min = 20
    floor_v, ceil_v = pool["stop_floor"], pool["stop_ceil"]
    sgn = 1.0 if pool["higher_better"] else -1.0

    w = rng.uniform(0.0, 1.0, size=M)
    truth = w * mu_hi_true + (1.0 - w) * mu_lo_true

    nh_pool, nl_pool = len(y_hi), len(y_lo)
    ys_list, cs_list, Ls_list = [], [], []
    lens = np.empty(M, dtype=np.int64)
    status = np.empty(M, dtype=np.int8)  # -1=停于低阈值(降段), +1=停于高阈值(达标), 0=打满

    for i in range(M):
        is_h = rng.random(N_max) < w[i]
        ih = rng.integers(0, nh_pool, size=N_max)
        il = rng.integers(0, nl_pool, size=N_max)
        yi = np.where(is_h, y_hi[ih], y_lo[il])
        ci = np.where(is_h, c_hi[ih], c_lo[il])
        Li = np.where(is_h, L_hi[ih], L_lo[il])

        # 按累计中心化原始得分触发停手（纯粹依赖已有战绩的停时）
        cum = np.cumsum(sgn * (yi - base_mid))
        hit_lo = np.flatnonzero((np.arange(N_max) >= n_min - 1) & (cum <= floor_v))
        hit_hi = np.flatnonzero((np.arange(N_max) >= n_min - 1) & (cum >= ceil_v))
        t_lo = int(hit_lo[0]) + 1 if len(hit_lo) else N_max + 1
        t_hi = int(hit_hi[0]) + 1 if len(hit_hi) else N_max + 1
        if t_lo <= N_max and t_lo <= t_hi:
            t_stop, st = t_lo, -1
        elif t_hi <= N_max:
            t_stop, st = t_hi, 1
        else:
            t_stop, st = N_max, 0
        lens[i] = t_stop
        status[i] = st
        ys_list.append(yi[:t_stop])
        cs_list.append(ci[:t_stop])
        Ls_list.append(Li[:t_stop])

    offsets = np.r_[0, np.cumsum(lens)].astype(np.int64)
    Y_all = np.concatenate(ys_list)
    C_all = np.concatenate(cs_list)
    L_all = np.concatenate(Ls_list)

    # 定理六两条鞅恒等式（任意由战绩决定的有界停时下成立）
    S_i, Q_i = identity_statistics(L_all, offsets)
    z_S = float(S_i.mean() / (S_i.std(ddof=1) / np.sqrt(M)))
    z_Q = float(Q_i.mean() / (Q_i.std(ddof=1) / np.sqrt(M)))

    # 估计器与区间
    ny, my, ssy = segment_moments(Y_all, offsets)
    nc, mc, ssc = segment_moments(C_all, offsets)
    _, _, lo_clt_y, hi_clt_y = sample_mean_ci(ny, my, ssy, 0.95)
    _, _, lo_clt_c, hi_clt_c = sample_mean_ci(nc, mc, ssc, 0.95)
    hy = fit_hier_normal(ny, my, ssy)
    hc = fit_hier_normal(nc, mc, ssc)
    lo_hy, hi_hy = hy.interval(0.95)
    lo_hc, hi_hc = hc.interval(0.95)

    sd_y = float(pool["y"].std(ddof=0))
    sd_c = float(pool["c"].std(ddof=0))
    tr_path = np.repeat(truth, lens)
    lo_cs_y, hi_cs_y, miss_y = asymp_cs_scan(Y_all, offsets, asymp_rho(500.0, sd_y, 0.05), 0.05, n_min, tr_path)
    lo_cs_c, hi_cs_c, miss_c = asymp_cs_scan(C_all, offsets, asymp_rho(500.0, sd_c, 0.05), 0.05, n_min, tr_path)

    rows = []
    for grp_name, mask in (
        ("all", np.ones(M, bool)),
        ("stopped_low_demoted", status == -1),
        ("stopped_high_target", status == 1),
        ("survived_full", status == 0),
    ):
        n_g = int(mask.sum())
        if n_g < 20:
            continue
        tr_g = truth[mask]
        rows.append(dict(
            dataset=pool["short"], group=grp_name, n_synth=n_g,
            mean_N=round(float(lens[mask].mean()), 1),
            median_N=round(float(np.median(lens[mask])), 1),
            bias_raw_mean=round(float((my[mask] - tr_g).mean()), 4),
            bias_corr_mean=round(float((mc[mask] - tr_g).mean()), 4),
            bias_raw_hier=round(float((hy.post_mean[mask] - tr_g).mean()), 4),
            bias_corr_hier=round(float((hc.post_mean[mask] - tr_g).mean()), 4),
            rmse_raw_mean=round(float(np.sqrt(np.mean((my[mask] - tr_g) ** 2))), 4),
            rmse_corr_mean=round(float(np.sqrt(np.mean((mc[mask] - tr_g) ** 2))), 4),
            rmse_raw_hier=round(float(np.sqrt(np.mean((hy.post_mean[mask] - tr_g) ** 2))), 4),
            rmse_corr_hier=round(float(np.sqrt(np.mean((hc.post_mean[mask] - tr_g) ** 2))), 4),
            clt95_cov_raw=round(float(np.mean((tr_g >= lo_clt_y[mask]) & (tr_g <= hi_clt_y[mask]))), 4),
            clt95_cov_corr=round(float(np.mean((tr_g >= lo_clt_c[mask]) & (tr_g <= hi_clt_c[mask]))), 4),
            cs95_stop_cov_raw=round(float(np.mean((tr_g >= lo_cs_y[mask]) & (tr_g <= hi_cs_y[mask]))), 4),
            cs95_stop_cov_corr=round(float(np.mean((tr_g >= lo_cs_c[mask]) & (tr_g <= hi_cs_c[mask]))), 4),
            cs95_anytime_cov_corr=round(float(np.mean(miss_c[mask] == 0)), 4),
            hier95_cov_raw=round(float(np.mean((tr_g >= lo_hy[mask]) & (tr_g <= hi_hy[mask]))), 4),
            hier95_cov_corr=round(float(np.mean((tr_g >= lo_hc[mask]) & (tr_g <= hi_hc[mask]))), 4),
            thm6_z_sumL=(round(z_S, 3) if grp_name == "all" else ""),
            thm6_z_quad=(round(z_Q, 3) if grp_name == "all" else ""),
        ))
    return rows


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261205)

    pools = {}
    pools.update(load_tenhou_pool())
    pools.update(load_majsoul_pool())

    rows_A, checks_B, rows_B, rows_C = [], [], [], []
    for name, pool in pools.items():
        print(f"=== ACC-2b：{pool['dataset']}（座位 {len(pool['y']):,}，单局方差比 {pool['var_ratio']:.4f}）===", flush=True)
        rA = run_construction_A(pool, rng)
        pB, rB = run_construction_B(pool, rng)
        rC = run_construction_C(pool, rng)
        rows_A.extend(rA)
        checks_B.append(pB)
        rows_B.extend(rB)
        rows_C.extend(rC)
        print(f"  高低池核对：gap_raw={pB['gap_raw']}, gap_corr={pB['gap_corr']}, z(gap_diff)={pB['z_gap_diff']}, z(L_hi)={pB['z_L_hi']}, z(L_lo)={pB['z_L_lo']}", flush=True)
        c_all = [x for x in rC if x["group"] == "all"][0]
        print(f"  停手规则（all, n={c_all['n_synth']}）：bias_raw={c_all['bias_raw_mean']} -> bias_corr={c_all['bias_corr_mean']}, "
              f"clt95={c_all['clt95_cov_raw']}/{c_all['clt95_cov_corr']}, cs95_stop={c_all['cs95_stop_cov_corr']}, hier95={c_all['hier95_cov_corr']}, "
              f"Thm6 z_S={c_all['thm6_z_sumL']}, z_Q={c_all['thm6_z_quad']}", flush=True)

    write_csv(OUT_DIR / "acc2b_random_accounts.csv", rows_A)
    write_csv(OUT_DIR / "acc2b_pool_unbiased_check.csv", checks_B)
    write_csv(OUT_DIR / "acc2b_skill_mixed.csv", rows_B)
    write_csv(OUT_DIR / "acc2b_stopping_rule.csv", rows_C)

    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_sec=round(time.time() - t0, 1),
        datasets={k: dict(desc=v["dataset"], n_seats=int(len(v["y"])), var_ratio=round(v["var_ratio"], 4)) for k, v in pools.items()},
        note="全部结果为合成账号汇总表（每格 ≥ 20，主格 1,000–2,000 个合成账号），不含任何真实账号标识或个人数值，未触碰 2025/2026 封存数据。",
    )
    (OUT_DIR / "summary_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ACC-2b 完成（{time.time() - t0:.1f} 秒），输出至 {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
