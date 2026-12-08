"""SIM-1 实验 7 补充：带升降段与停手规则的世界里，赛马的参赛人群、后段缺席、与前段牌运的关系。

时间切成三段（世界共 12000 步）：前一个时期 [0,4000)，前段 [4000,8000)，后段 [8000,12000)。
参赛人群：按“前一个时期的活跃情况”圈定——前一个时期对局数最多的 n 个账号（n = 500、1000、2000、4000；对局数相同的随机排序）。
对每个参赛账号：前段局数 L_i、后段局数 M_i 都是世界里的实际数（不再固定）。
报告：
- 前段没有对局的比例、后段没有对局（缺席）的比例；
- 缺席与前段牌运的相关：缺席指示（0/1）与前段 (a) 真实牌运（局内表现偏差 u 的均值，模拟里才看得到）、
  (b) 观察到的“名次减事前期望名次”的均值、(c) 修正项均值（c45 档）的相关系数；
  以及前段真实牌运最差四分之一与最好四分之一两组的缺席比例；
- 在“前段与后段都有对局”的参赛账号里，修正后（c45）相对原始的预测误差改善（后段原始均值为目标，层级后验，两者各走同一程序），
  改善、配对标准误、z；另给“对后段事前期望名次均值”的改善（目标不含后段牌运与停手造成的噪声，模拟里才看得到）。
用法: 27_exp7_realistic.py [--sds 0.015,0.02,0.03,0.04,0.06] [--reps 1,2,3,4]
"""
import argparse
import math
import os
import pathlib

import numpy as np

from riichiskill.account import hier
from riichiskill.sim import calibrate
from riichiskill.sim.world import World
from tabutil import table_from_rows

HOME = pathlib.Path(os.path.expanduser("~/riichiskill/sim"))
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "sim"
T1, T2 = 4000, 8000
NPARTS = (500, 1000, 2000, 4000)


def one_world(sd, rep, rng):
    w = World.load(HOME / "worlds" / f"{calibrate.sd_tag(sd)}_base_r{rep}.npz")
    rec = w.records()
    A = w.params.n_accounts
    T = w.params.n_steps
    acc = np.repeat(np.arange(A), rec.n_games)
    step = rec.step
    pm, fm, lm = step < T1, (step >= T1) & (step < T2), step >= T2
    cnt = lambda m: np.bincount(acc[m], minlength=A).astype(np.float64)
    bsum = lambda x, m: np.bincount(acc[m], weights=x[m], minlength=A)
    pn, fn, ln = cnt(pm), cnt(fm), cnt(lm)
    y = rec.y.astype(np.float64)
    e = rec.e.astype(np.float64)
    u = w.u.reshape(-1)[rec.row.astype(np.int64)].astype(np.float64)
    k45 = 1
    d45 = rec.betas[k45] * rec.d[k45].astype(np.float64)
    yc = y - d45
    with np.errstate(invalid="ignore", divide="ignore"):
        f_u = bsum(u, fm) / fn
        f_ye = (bsum(y, fm) - bsum(e, fm)) / fn
        f_d45 = bsum(d45, fm) / fn
        fy_m = bsum(y, fm) / fn
        fy_ss = np.maximum(bsum(y * y, fm) - fn * fy_m ** 2, 0.0)
        fc_m = bsum(yc, fm) / fn
        fc_ss = np.maximum(bsum(yc * yc, fm) - fn * fc_m ** 2, 0.0)
        l_m = bsum(y, lm) / ln
        l_e = bsum(e, lm) / ln          # 后段事前期望名次的均值（后段真实水平加对手组成，模拟里才看得到）
    out = []
    order = np.argsort(-(pn + rng.random(A) * 0.5))
    for n_part in NPARTS:
        part = order[:n_part]
        part = part[pn[part] >= 1]
        absent = (ln[part] == 0)
        nofront = (fn[part] == 0)
        has_f = ~nofront
        pf = part[has_f]
        ab_f = absent[has_f].astype(float)
        row = {"sd": sd, "rep": rep, "nominal": n_part, "n_part": len(part), "share_no_front": float(nofront.mean()),
               "share_no_later": float(absent.mean()), "share_no_later_given_front": float(ab_f.mean()),
               "mean_front_games": float(fn[pf].mean()), "mean_later_games_present": float(ln[part][~absent].mean())}
        if ab_f.std() > 0:
            row["corr_absent_true_luck"] = float(np.corrcoef(ab_f, f_u[pf])[0, 1])
            row["corr_absent_y_minus_e"] = float(np.corrcoef(ab_f, f_ye[pf])[0, 1])
            row["corr_absent_correction_c45"] = float(np.corrcoef(ab_f, f_d45[pf])[0, 1])
            q1, q3 = np.quantile(f_u[pf], [0.25, 0.75])
            row["absent_share_worst_luck_quartile"] = float(ab_f[f_u[pf] <= q1].mean())
            row["absent_share_best_luck_quartile"] = float(ab_f[f_u[pf] >= q3].mean())
        # 修正后相对原始的预测误差改善（前后两段都有对局的）
        ok = (fn[part] >= 1) & (ln[part] >= 1)
        pp = part[ok]
        nn = fn[pp].astype(np.int64)
        fr = hier.fit_hier_normal(nn, fy_m[pp], fy_ss[pp])
        fc = hier.fit_hier_normal(nn, fc_m[pp], fc_ss[pp])
        dd = (l_m[pp] - fr.post_mean) ** 2 - (l_m[pp] - fc.post_mean) ** 2
        se = dd.std(ddof=1) / math.sqrt(len(dd))
        dt = (l_e[pp] - fr.post_mean) ** 2 - (l_e[pp] - fc.post_mean) ** 2
        row.update(improvement=float(dd.mean()), improvement_se=float(se), improvement_z=float(dd.mean() / se),
                   mse_raw=float(((l_m[pp] - fr.post_mean) ** 2).mean()), evaluated=len(pp),
                   improvement_vs_expected=float(dt.mean()), improvement_vs_expected_z=float(dt.mean() / (dt.std(ddof=1) / math.sqrt(len(dt)))),
                   mse_raw_vs_expected=float(((l_e[pp] - fr.post_mean) ** 2).mean()))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sds", default="0.015,0.02,0.03,0.04,0.06")
    ap.add_argument("--reps", default="1,2,3,4")
    a = ap.parse_args()
    allrows = []
    for sd in [float(x) for x in a.sds.split(",")]:
        for rep in [int(x) for x in a.reps.split(",")]:
            if (HOME / "worlds" / f"{calibrate.sd_tag(sd)}_base_r{rep}.npz").exists():
                allrows += one_world(sd, rep, np.random.default_rng(777 + int(round(sd * 1000)) * 10 + rep))
                print("done", sd, rep, flush=True)
    keys = ["share_no_front", "share_no_later", "share_no_later_given_front", "mean_front_games", "mean_later_games_present",
            "corr_absent_true_luck", "corr_absent_y_minus_e", "corr_absent_correction_c45",
            "absent_share_worst_luck_quartile", "absent_share_best_luck_quartile",
            "improvement", "improvement_se", "improvement_z", "mse_raw", "evaluated",
            "improvement_vs_expected", "improvement_vs_expected_z", "mse_raw_vs_expected"]
    rows = []
    for sd in sorted({r["sd"] for r in allrows}):
        for n_part in NPARTS:
            g = [r for r in allrows if r["sd"] == sd and r["nominal"] == n_part]
            if not g:
                continue
            rows.append([sd, n_part, len(g)] + [float(np.nanmean([r.get(k, np.nan) for r in g])) for k in keys])
    table_from_rows(["rank_sd", "participants_nominal", "worlds"] + keys, rows).write(OUT / "exp7_realistic.csv")
    print("written", len(rows))


if __name__ == "__main__":
    main()
