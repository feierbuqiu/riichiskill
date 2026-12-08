"""SIM-1 实验 7：赛马的功效分析（均衡世界上的设计格子）。

设定
- 池子：均衡世界（无升降段、无停手，每个账号恰好打 N 个半庄，随机配桌）里的 A 个账号。
  每个账号的前 L 个半庄是“前段”，紧接着的 M 个半庄是“后段”。
- 做法：参赛账号从池子里随机抽 n 个；前段估计 = 层级正态（REML）的后验均值；
  “原始”用前段原始成绩，“修正后”用前段修正后成绩，两者走完全相同的程序（各自估计先验均值、先验方差与噪声方差）。
  预测目标是后段未经修正的原始平均顺位（实验 7 的规定：用前段的估计预测后段未经修正的成绩）。
- 误差：单个账号的平方误差 (后段原始均值 - 前段估计)²；修正后相对原始的改善 = mean(误差_原始 - 误差_修正后)，
  配对标准误 = sd(差)/√n，区间 = 改善 ± 1.96·标准误；“检出”= 改善 / 标准误 > 1.96（单侧 2.5%）。
- 格子：账号间标准差 {0.015,0.02,0.03,0.04,0.06} × 方差降幅 {30,45,60}% × 参赛账号数 {500,1000,2000,4000} × 前段场数 L {100,200,500,1000,2000}。
  后段场数 M：主设定 M = L（把每人的记录对半切）；灵敏度设定 M = 500（只做解析功效，不抽样）。
- 功效两种算法：
  (a) 抽样：从池子里无放回随机抽 n 个参赛账号，重复 draws 次，数“检出”的比例；每次都重新估计先验方差等；
      n = 2000、4000 时池子有限（抽到池子的 1/8、1/4），改善估计的抽样波动被略微低估。
  (b) 解析：用整个池子的配对差的均值 μ 与标准差 s，功效 = Φ(μ√n/s - 1.96)（无限总体近似）；
      并给出 80% 功效所需的参赛账号数 ((1.96+0.8416)·s/μ)²。
- “完全相同的收缩”还有一种更严的读法：修正后成绩沿用原始成绩的收缩系数（同一个 B_i），
  列 imp_sameweight 与 power_sameweight 给出这种读法下的结果。
- 另给“对真实水平的误差改善”（真实平均顺位已知时才算得出，真实赛事里观察不到）。

用法：26_exp7_race.py --sd 0.02   (每个标准差一个 csv，写到 ~/riichiskill/sim/exp7/；--aggregate 汇总)
"""
import argparse
import csv
import math
import pathlib
import time

import numpy as np
from scipy import stats

from riichiskill.account import hier
from riichiskill.sim import calibrate, generate_balanced

ROOT = pathlib.Path(__file__).resolve().parents[2]
RAW = pathlib.Path.home() / "riichiskill" / "sim" / "exp7"
RES = ROOT / "results" / "sim"
LEVELS = ["c30", "c45", "c60"]
Z = 1.959964
Z80 = 0.841621


def pool_sums(bw, cuts, chunk=2000):
    """各账号在每个切点（前 c 局）的成绩和与平方和；第 0 行是原始成绩，1..R 是修正后成绩。"""
    A = bw.y.shape[0]
    R = bw.d.shape[0]
    T = 1 + R
    s1 = np.zeros((T, len(cuts), A))
    s2 = np.zeros((T, len(cuts), A))
    acc1 = np.zeros((T, A))
    acc2 = np.zeros((T, A))
    prev = 0
    for j, c in enumerate(cuts):
        for r0 in range(0, A, chunk):
            r1 = min(A, r0 + chunk)
            y = bw.y[r0:r1, prev:c].astype(np.float64)
            acc1[0, r0:r1] += y.sum(axis=1)
            acc2[0, r0:r1] += (y * y).sum(axis=1)
            for k in range(R):
                cs = y - bw.betas[k] * bw.d[k, r0:r1, prev:c].astype(np.float64)
                acc1[1 + k, r0:r1] += cs.sum(axis=1)
                acc2[1 + k, r0:r1] += (cs * cs).sum(axis=1)
        s1[:, j, :] = acc1
        s2[:, j, :] = acc2
        prev = c
    return s1, s2


def paired_diffs(fm, fss, ml, t_level, idx, k, L):
    """参赛集合 idx 上的各账号平方误差差（原始 - 修正后）：对后段原始均值、同权重读法、对真实水平。"""
    n = np.full(len(idx), L, dtype=np.int64)
    fr = hier.fit_hier_normal(n, fm[0, idx], fss[0, idx])
    fc = hier.fit_hier_normal(n, fm[1 + k, idx], fss[1 + k, idx])
    e_r = (ml[idx] - fr.post_mean) ** 2
    e_c = (ml[idx] - fc.post_mean) ** 2
    est_same = (1.0 - fr.B) * fm[1 + k, idx] + fr.B * fc.m
    e_s = (ml[idx] - est_same) ** 2
    t_r = (t_level[idx] - fr.post_mean) ** 2
    t_c = (t_level[idx] - fc.post_mean) ** 2
    return e_r - e_c, e_r - e_s, t_r - t_c, e_r


def run_sd(sd, accounts, draws, Ls, nparts, seed):
    t0 = time.time()
    scen = {"equal": lambda L: L, "fixed500": lambda L: 500}
    cuts = sorted({c for L in Ls for M in (L, 500) for c in (L, L + M)})
    N = cuts[-1]
    bw = generate_balanced(accounts, N, sd, seed=seed)
    s1, s2 = pool_sums(bw, cuts)
    cidx = {c: j for j, c in enumerate(cuts)}
    t_level = bw.t_level
    rng = np.random.default_rng(seed + 1)
    rows = []
    A = accounts
    for sname, mf in scen.items():
        for L in Ls:
            M = mf(L)
            jL, jE = cidx[L], cidx[L + M]
            fm = s1[:, jL, :] / L
            fss = np.maximum(s2[:, jL, :] - L * fm * fm, 0.0)
            ml = (s1[0, jE] - s1[0, jL]) / M
            ssl = (s2[0, jE] - s2[0, jL]) - M * ml * ml
            floor = ssl / (M - 1) / M
            for k, lv in enumerate(LEVELS):
                allidx = np.arange(A)
                d_all, ds_all, dt_all, er_all = paired_diffs(fm, fss, ml, t_level, allidx, k, L)
                mu, sdv = float(d_all.mean()), float(d_all.std(ddof=1))
                mus, sds_ = float(ds_all.mean()), float(ds_all.std(ddof=1))
                mut = float(dt_all.mean())
                for n_part in nparts:
                    if n_part > A:
                        continue
                    power_an = float(stats.norm.cdf(mu * math.sqrt(n_part) / sdv - Z))
                    power_an_s = float(stats.norm.cdf(mus * math.sqrt(n_part) / sds_ - Z))
                    row = {"sd": sd, "level": lv, "scenario": sname, "L_front": L, "M_later": M, "n_part": n_part,
                           "pool_imp": mu, "pool_sd_of_diff": sdv, "pool_mse_raw": float(er_all.mean()),
                           "pool_floor": float(floor.mean()),
                           "power_analytic": power_an, "power_analytic_sameweight": power_an_s,
                           "n_for_80pct_power_analytic": ((Z + Z80) * sdv / mu) ** 2 if mu > 0 else float("nan"),
                           "imp_vs_truth_pool": mut}
                    if sname == "equal":
                        imps, ses, impss, rejs, rejss, impt, mser = [], [], [], [], [], [], []
                        for _ in range(draws):
                            idx = rng.choice(A, n_part, replace=False)
                            d, ds, dt, er = paired_diffs(fm, fss, ml, t_level, idx, k, L)
                            se = d.std(ddof=1) / math.sqrt(n_part)
                            ses_ = ds.std(ddof=1) / math.sqrt(n_part)
                            imps.append(d.mean())
                            ses.append(se)
                            rejs.append(d.mean() / se > Z)
                            impss.append(ds.mean())
                            rejss.append(ds.mean() / ses_ > Z)
                            impt.append(dt.mean())
                            mser.append(er.mean())
                        imps = np.array(imps)
                        row.update(imp_mean=float(imps.mean()), imp_lo95_draws=float(np.quantile(imps, 0.025)),
                                   imp_hi95_draws=float(np.quantile(imps, 0.975)), ci_half_within=float(Z * np.mean(ses)),
                                   mse_raw=float(np.mean(mser)), rel_total=float(imps.mean() / np.mean(mser)),
                                   rel_reducible=float(imps.mean() / (np.mean(mser) - floor.mean())),
                                   power_emp=float(np.mean(rejs)), imp_sameweight=float(np.mean(impss)),
                                   power_sameweight=float(np.mean(rejss)), imp_vs_truth=float(np.mean(impt)), draws=draws)
                    rows.append(row)
    RAW.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for kk in r:
            if kk not in keys:
                keys.append(kk)
    out = RAW / f"{calibrate.sd_tag(sd)}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    print(out.name, f"{time.time() - t0:.0f}s", flush=True)


def aggregate():
    from tabutil import Table, table_from_rows
    df = Table.concat([Table.read(f) for f in sorted(RAW.glob("sd*.csv"))])
    RES.mkdir(parents=True, exist_ok=True)
    eq = df.where(df["scenario"] == "equal")
    cols = ["sd", "level", "L_front", "M_later", "n_part", "imp_mean", "imp_lo95_draws", "imp_hi95_draws", "ci_half_within",
            "mse_raw", "rel_total", "rel_reducible", "power_emp", "power_analytic",
            "n_for_80pct_power_analytic", "imp_sameweight", "power_sameweight", "imp_vs_truth"]
    out = {("rank_sd" if c == "sd" else c): eq[c] for c in cols}
    out["detectable_80"] = (eq["power_emp"] >= 0.8).astype(float)
    Table(out).write(RES / "exp7_race_grid.csv")
    fx = df.where(df["scenario"] == "fixed500")
    cols2 = ["sd", "level", "L_front", "M_later", "n_part", "pool_imp", "pool_sd_of_diff", "power_analytic", "n_for_80pct_power_analytic"]
    Table({("rank_sd" if c == "sd" else c): fx[c] for c in cols2}).write(RES / "exp7_race_grid_M500_analytic.csv")
    rows = []
    for (sd, lv), g in eq.groups("sd", "level"):
        ok = g["power_emp"] >= 0.8
        cells = ", ".join(f"L{int(a)}/n{int(b)}" for a, b in zip(g["L_front"][ok], g["n_part"][ok]))
        rows.append([sd, lv, int(ok.sum()), len(g), cells])
    table_from_rows(["rank_sd", "level", "cells_detectable", "cells_total", "detectable_cells(L=front games, n=participants)"],
                    rows).write(RES / "exp7_race_detectable_cells.csv")
    print("written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", type=float, default=None)
    ap.add_argument("--accounts", type=int, default=16000)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--ls", type=str, default="100,200,500,1000,2000")
    ap.add_argument("--nparts", type=str, default="500,1000,2000,4000")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.sd is not None:
        run_sd(a.sd, a.accounts, a.draws, [int(x) for x in a.ls.split(",")], [int(x) for x in a.nparts.split(",")],
               seed=7_000_000 + int(round(a.sd * 1000)))
    if a.aggregate:
        aggregate()
