"""SIM-1 实验 3：两条恒等式与赛前不可预测检验（停手规则下），以及植入错误后能抓到多小的 λ。

做法
- 世界：带升降段、掉段出局、自愿停手的规则世界（world.py）。停时 N_i = 账号第一段在桌记录的局数，
  由账号自己的战绩决定（掉段出局、到目标段位停手、成绩差退出），这正是定理十一节所说的“由战绩决定的停时”。
- 修正项 D = β·d（ŷ = y - D）。逐账号统计量 S_i = Σ_{g≤N} D_g，Q_i = S_i² - Σ D_g²（两条恒等式要求其均值为零）。
- 全体账号的 ΣS 在封闭世界里恒为零（同桌四人的 d 之和为零），所以除“全体均值”外，主检验用“只含赛前信息的分组”：
  取每个账号第一段记录的头 N0=100 局的原始平均顺位，在局数 ≥ N0 的账号里分成三等份，检验这之后（第 N0+1 局起到停时）
  的 S_late、Q_late 的均值；另做斜率检验（S_late 对头 N0 局平均顺位回归，稳健标准误）。
  按“结局”分组（掉段出局、打满、自愿停手）不是赛前信息，其均值不为零，作为对照一并报告。
- 赛前不可预测检验：对账号的全部对局（含掉段后回来的），用赛前信息（此前修正后均值、此前原始均值、此前局数、赛前段位）
  回归这一局的修正项，账号随机二分，报告测试集上的样本外 R² 与账号聚类 z（checks.predictability_test）。
- 植入错误：D' = β·(d + λ·p)，p 是该账号的水平 θ 减去同桌四人 θ 的平均（保持同桌之和为零），θ 的单位是模型的 z 单位。
  于是修正后成绩 ŷ' = ŷ - β·λ·p 的平均顺位对水平的斜率由 -0.846 变成 -0.846 + |β|·λ（吸收掉水平信号的比例约 |β|λ/0.846）。
  λ 取 {0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2}（λ=1 时修正项把水平信号吸收约 100%，更大的 λ 是过度吸收；
  默认档 0.02 与 0.015 档信号很小，需要这么大的网格才看得到检出）。

用法
  22_exp3_identities.py --run --sd 0.02 --reps 24 --procs 3     # 生成世界并算统计量（每个世界一个 csv，可续跑）
  22_exp3_identities.py --aggregate                              # 汇总成 results/sim/exp3_*.csv
"""
import argparse
import csv
import math
import multiprocessing as mp
import pathlib
import time

import numpy as np

from riichiskill.account import basic, checks
from riichiskill.sim import calibrate
from riichiskill.sim.evaluate import prefix_mask
from riichiskill.sim.world import WorldParams, generate_world

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW_DIR = pathlib.Path.home() / "riichiskill" / "sim" / "exp3"
RES = ROOT / "results" / "sim"
LAMS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
NULL_ONLY = False      # --null-only：只算 λ=0 的恒等式统计量（不做赛前不可预测检验），用来多补一批零假设世界
LEVELS = ["c30", "c45", "c60"]
N0 = 100


def gstat(v, m):
    x = v[m]
    n = len(x)
    if n < 3:
        return n, float("nan"), float("nan")
    return n, float(x.mean()), float(x.std(ddof=1) / math.sqrt(n))


def run_world(job):
    sd, rep, accounts = job
    out_path = RAW_DIR / f"{calibrate.sd_tag(sd)}_rep{rep:02d}.csv"
    if out_path.exists():
        return str(out_path), 0.0
    t0 = time.time()
    p = WorldParams(rank_sd=sd, n_accounts=accounts, seed=3_000_000 + int(round(sd * 1000)) * 100 + rep)
    w = generate_world(p)
    rec = w.records()
    A = p.n_accounts
    off = rec.offsets
    n_first = w.n_first.astype(np.int64)
    mask = prefix_mask(off, n_first)
    off_f = np.zeros(A + 1, np.int64)
    np.cumsum(n_first, out=off_f[1:])
    pos = np.arange(off_f[-1]) - np.repeat(off_f[:-1], n_first)
    early = pos < N0
    grp = n_first >= N0
    first_out = w.first_outcome()
    played = first_out >= 0
    y_all = rec.y.astype(np.float64)
    y_first = y_all[mask]
    s_ye, _ = basic.segment_sums(np.where(early, y_first, 0.0), off_f)
    early_mean = s_ye / N0
    q1, q2 = np.quantile(early_mean[grp], [1 / 3, 2 / 3])
    terc = np.where(early_mean <= q1, 0, np.where(early_mean <= q2, 1, 2))
    # 植入项 p：水平 θ 减同桌四人平均（表面数组 -> 账号序列）
    a_tab = w.theta0[w.acc.astype(np.int64)]
    p_tab = (a_tab - a_tab.mean(axis=1, keepdims=True)).reshape(-1)
    p_rec = p_tab[rec.row.astype(np.int64)]
    del a_tab, p_tab
    p_first = p_rec[mask]
    xc = early_mean[grp] - early_mean[grp].mean()
    rows = []
    for k, beta in enumerate(rec.betas):
        d_all = rec.d[k].astype(np.float64)
        d_first = d_all[mask]
        for lam in ([0.0] if NULL_ONLY else LAMS):
            D_first = beta * (d_first + lam * p_first)
            S, Q = checks.identity_statistics(D_first, off_f)
            S_l, sq_l = basic.segment_sums(np.where(early, 0.0, D_first), off_f)
            Q_l = S_l * S_l - sq_l
            row = {"sd": sd, "rep": rep, "level": LEVELS[k], "lam": lam, "beta": float(beta), "accounts": A}
            n, m, se = gstat(S, played)
            row.update(S_all_n=n, S_all_mean=m, S_all_se=se, S_all_sd=float(S[played].std(ddof=1)))
            n, m, se = gstat(Q, played)
            row.update(Q_all_n=n, Q_all_mean=m, Q_all_se=se)
            for o, nm in ((0, "full"), (1, "demoted"), (2, "voluntary")):
                n, m, se = gstat(S, first_out == o)
                row.update({f"S_{nm}_n": n, f"S_{nm}_mean": m, f"S_{nm}_se": se})
            for t in range(3):
                n, m, se = gstat(S_l, grp & (terc == t))
                row.update({f"Sl_t{t + 1}_n": n, f"Sl_t{t + 1}_mean": m, f"Sl_t{t + 1}_se": se})
                n, m, se = gstat(Q_l, grp & (terc == t))
                row.update({f"Ql_t{t + 1}_n": n, f"Ql_t{t + 1}_mean": m, f"Ql_t{t + 1}_se": se})
            n, m, se = gstat(Q_l, grp)
            row.update(Ql_all_n=n, Ql_all_mean=m, Ql_all_se=se, Ql_all_z=m / se if se > 0 else float("nan"))
            s = S_l[grp]
            row["slope_z"] = float((xc * s).sum() / math.sqrt(((xc * s) ** 2).sum()))
            row["slope_b"] = float((xc * s).sum() / (xc ** 2).sum())
            # 赛前不可预测检验（全部对局）
            if NULL_ONLY:
                row.update(pred_r2=float("nan"), pred_z=float("nan"), pred_rows=float("nan"))
            else:
                D_all = beta * (d_all + lam * p_rec)
                X, valid = checks.pregame_features(y_all, y_all - D_all, rec.dan, off)
                pt = checks.predictability_test(D_all, X, valid, off, seed=rep * 7 + k)
                row.update(pred_r2=pt["r2_oos"], pred_z=pt["z_improve"], pred_rows=pt["n_test_rows"])
            rows.append(row)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(out_path)
    return str(out_path), time.time() - t0


# ---------------------------------------------------------------- 汇总
# ---------------------------------------------------------------- 汇总
def _pool(g, col):
    """把各世界的 (n, mean, se) 合并：均值按账号数加权，标准误按独立世界合成。
    返回 (账号数, 均值, 标准误, z, 世界数, 世界 z 的均值, 世界 z 的标准差, 世界 |z|>1.96 的比例)。"""
    n, m, se = g[f"{col}_n"], g[f"{col}_mean"], g[f"{col}_se"]
    ok = np.isfinite(m) & np.isfinite(se) & (se > 0)
    n, m, se = n[ok], m[ok], se[ok]
    N = n.sum()
    mean = (n * m).sum() / N
    sep = math.sqrt(((n * se) ** 2).sum()) / N
    z = m / se
    return int(N), mean, sep, mean / sep, len(z), float(z.mean()), float(z.std(ddof=1)) if len(z) > 1 else float("nan"), float(np.mean(np.abs(z) > 1.96))


def aggregate():
    from tabutil import Table, table_from_rows
    df = Table.concat([Table.read(f) for f in sorted(RAW_DIR.glob("sd*_rep*.csv"))])
    RES.mkdir(parents=True, exist_ok=True)
    null = df.where(df["lam"] == 0.0)
    rows = []
    stats_def = [("S_all", "全体账号的 ΣD（第一段记录）"), ("Q_all", "全体账号的 (ΣD)²-ΣD²"),
                 ("Sl_t1", "头100局平均顺位最好三分之一：之后的 ΣD"), ("Sl_t2", "中间三分之一：之后的 ΣD"),
                 ("Sl_t3", "最差三分之一：之后的 ΣD"),
                 ("Ql_t1", "最好三分之一：之后的 (ΣD)²-ΣD²"), ("Ql_t2", "中间三分之一：之后的 (ΣD)²-ΣD²"),
                 ("Ql_t3", "最差三分之一：之后的 (ΣD)²-ΣD²"), ("Ql_all", "头100局之后（全体≥100局账号）的 (ΣD)²-ΣD²"),
                 ("S_full", "对照：结局=打满的账号的 ΣD（按结局分组，不是赛前信息）"),
                 ("S_demoted", "对照：结局=掉段出局的账号的 ΣD"), ("S_voluntary", "对照：结局=自愿停手的账号的 ΣD")]
    for (sd, level), g in null.groups("sd", "level"):
        for col, label in stats_def:
            N, mean, se, z, nrep, zm, zs, share = _pool(g, col)
            rows.append([sd, level, col, label, N, mean, se, z, nrep, zm, zs, share])
        z = g["slope_z"]
        nacc = float(g["Sl_t1_n"].sum() + g["Sl_t2_n"].sum() + g["Sl_t3_n"].sum())
        rows.append([sd, level, "slope", "斜率检验：之后的 ΣD 对头100局平均顺位的回归（稳健 z）", nacc,
                     float(g["slope_b"].mean()), float(g["slope_b"].std(ddof=1) / math.sqrt(len(g))) if len(g) > 1 else float("nan"),
                     float(z.mean() * math.sqrt(len(z))), len(z), float(z.mean()), float(z.std(ddof=1)) if len(z) > 1 else float("nan"),
                     float(np.mean(np.abs(z) > 1.96))])
    cols = ["rank_sd", "level", "statistic", "meaning", "accounts", "mean", "se", "z_pooled", "worlds",
            "mean_of_world_z", "sd_of_world_z(expect 1)", "share_world_abs_z_gt_1.96(expect 0.05)"]
    table_from_rows(cols, rows).write(RES / "exp3_identities_null.csv")

    pr = []
    for (sd, level), g in null.groups("sd", "level"):
        g = g.where(np.isfinite(g["pred_z"]))
        z = g["pred_z"]
        pr.append([sd, level, len(g), float(g["pred_r2"].mean()), float(g["pred_r2"].min()), float(g["pred_r2"].max()),
                   float(z.mean()), float(z.std(ddof=1)) if len(z) > 1 else float("nan"), float(np.mean(z > 1.96)), float(g["pred_rows"].mean())])
    table_from_rows(["rank_sd", "level", "worlds", "R2_oos_mean", "R2_oos_min", "R2_oos_max", "cluster_z_mean",
                     "cluster_z_sd(expect ~1)", "share_z_gt_1.96(expect<=0.025)", "test_rows_per_world"], pr).write(RES / "exp3_predictability_null.csv")

    tests = {"slope": ("slope_z", "abs"), "Q_after_100": ("Ql_all_z", "pos"), "predictability": ("pred_z", "pos")}
    pw = []
    for (sd, level, lam), g in df.groups("sd", "level", "lam"):
        row = [sd, level, lam, float(abs(g["beta"][0]) * lam / 0.846), len(g)]
        for nm, (col, kind) in tests.items():
            z = g[col]
            z = z[np.isfinite(z)]
            rej = np.abs(z) > 1.96 if kind == "abs" else z > 1.96
            row += [float(z.mean()), float(rej.mean())]
        row += [float(np.nanmean(g["pred_r2"])), float(g["slope_b"].mean())]
        pw.append(row)
    cols = ["rank_sd", "level", "lambda", "share_of_level_signal_absorbed", "worlds"]
    for nm in tests:
        cols += [f"{nm}_mean_z", f"{nm}_power"]
    cols += ["pred_R2_oos_mean", "slope_b_mean"]
    pwd = table_from_rows(cols, pw)
    pwd.write(RES / "exp3_planted_power.csv")

    md = []
    for (sd, level), g in pwd.groups("rank_sd", "level"):
        order = np.argsort(g["lambda"])
        lam_a = g["lambda"][order]
        beta = abs(float(df.where((df["sd"] == sd) & (df["level"] == level))["beta"][0]))
        for nm in tests:
            pw_a = g[f"{nm}_power"][order]
            z_a = g[f"{nm}_mean_z"][order]
            pos = lam_a > 0
            hit = pos & (pw_a >= 0.8)
            lam_grid = float(lam_a[hit].min()) if hit.any() else float("nan")
            lam80 = float("nan")
            lp, zp = lam_a[pos], z_a[pos]
            for a, b, za, zb in zip(lp[:-1], lp[1:], zp[:-1], zp[1:]):
                if 0 < za < 2.8 <= zb:
                    t = (math.log(2.8) - math.log(za)) / (math.log(zb) - math.log(za))
                    lam80 = math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
                    break
            md.append([sd, level, nm, lam_grid, lam80, lam80 * beta / 0.846 if lam80 == lam80 else float("nan"),
                       float(pw_a[lam_a == 0.0][0])])
    table_from_rows(["rank_sd", "level", "test", "smallest_grid_lambda_with_power>=0.8", "lambda_at_mean_z_2.8",
                     "share_of_level_signal_absorbed_at_that_lambda", "false_alarm_rate_at_lambda0"], md).write(RES / "exp3_min_detectable_lambda.csv")
    print("written", sorted(p.name for p in RES.glob("exp3_*.csv")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--sd", type=float, default=calibrate.DEFAULT_RANK_SD)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--rep0", type=int, default=1)
    ap.add_argument("--accounts", type=int, default=10000)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--null-only", action="store_true")
    a = ap.parse_args()
    NULL_ONLY = a.null_only
    if a.run:
        jobs = [(a.sd, r, a.accounts) for r in range(a.rep0, a.rep0 + a.reps)]
        with mp.Pool(a.procs) as pool:
            for path, dt in pool.imap_unordered(run_world, jobs):
                print(pathlib.Path(path).name, f"{dt:.0f}s", flush=True)
    if a.aggregate:
        aggregate()
