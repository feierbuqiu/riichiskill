"""SIM-1：生成模型的标定与核对表。

输出（results/sim/）:
  calib_rho_beta.csv      三档方差降幅对应的 ρ、β（闭式与 500 万桌模拟）、四维名次系数
  calib_level_units.csv   五档“账号间平均顺位标准差”对应的 σ_θ（z 单位）与换算斜率，闭式 SD 与模拟（单双号协方差）核对
  calib_world_checks.csv  在不停手的均衡世界里：实际方差降幅、修正后成绩逐账号无偏、修正项与账号水平无关
"""
import math
import pathlib

import numpy as np

from riichiskill.account import basic
from riichiskill.sim import calibrate as C
from riichiskill.sim import generate_balanced

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "sim"


def w(path, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6g}" if isinstance(x, (float, np.floating)) else str(x) for x in r) + "\n")


def rho_beta():
    rows = []
    for r2 in C.REDUCTION_LEVELS:
        rho = C.rho_for_reduction(r2)
        mc = C.mc_check_reduction(rho, n_tables=5_000_000, seed=101)
        bv = C.beta_vector_for_rho(rho)
        rows.append([r2, rho, C.beta_for_rho(rho), mc["beta_mc"], C.reduction_for_rho(rho), mc["reduction_mc"],
                     mc["var_rank_mc"], mc["var_d_mc"], *bv])
    w(OUT / "calib_rho_beta.csv",
      ["target_reduction", "rho", "beta_closed", "beta_mc_5M_tables", "reduction_closed", "reduction_mc",
       "var_rank_mc", "var_d_mc", "B1", "B2", "B3", "B4"], rows)
    return rows


def level_units():
    rows = []
    for sd in C.RANK_SD_LEVELS:
        s = C.sigma_theta_for_rank_sd(sd)
        bw = generate_balanced(4000, 4000, sd, seed=55)
        y = bw.y.astype(np.float64)
        odd, even = y[:, 0::2].mean(axis=1), y[:, 1::2].mean(axis=1)
        cov = np.cov(odd, even)[0, 1]                      # = Var(账号真实平均顺位 + 同桌组合噪声的共同部分)
        slope = np.polyfit(bw.theta, y.mean(axis=1), 1)[0]
        e_sd = float(np.std(bw.e.astype(np.float64).mean(axis=1)))      # 事前期望名次（含同桌差异）的账号间标准差
        rows.append([sd, s, C.local_slope(s), slope, math.sqrt(max(cov, 0)), e_sd, float(np.std(bw.t_level))])
    w(OUT / "calib_level_units.csv",
      ["rank_sd_target", "sigma_theta_z_units", "slope_closed(-dRank/dtheta)", "slope_sim_regression",
       "sd_from_odd_even_cov_sim", "sd_of_mean_expected_rank_sim", "sd_of_t_level_sim"], rows)
    return rows


def world_checks():
    rows = []
    for sd in (0.015, 0.02, 0.04, 0.06):
        bw = generate_balanced(2000, 2000, sd, seed=77)
        rec = bw.records()
        y0 = bw.y.astype(np.float64)
        e = bw.e.astype(np.float64)
        within0 = y0 - y0.mean(axis=1, keepdims=True)
        for k, red in enumerate(C.REDUCTION_LEVELS):
            yc = rec.corrected(k).reshape(2000, 2000)
            withinc = yc - yc.mean(axis=1, keepdims=True)
            realized = 1 - withinc.var() / within0.var()
            # 逐账号：修正后成绩减事前期望名次，取均值，再除以自己的标准误，得 z_i；无偏则 z_i 近似标准正态
            r_c = yc - e
            r_0 = y0 - e
            zc = r_c.mean(axis=1) / (r_c.std(axis=1, ddof=1) / math.sqrt(2000))
            z0 = r_0.mean(axis=1) / (r_0.std(axis=1, ddof=1) / math.sqrt(2000))
            dsum = bw.d[k].astype(np.float64).sum(axis=1) * bw.betas[k]      # 每个账号的修正项合计 Σ D
            r_theta = float(np.corrcoef(dsum, bw.theta)[0, 1])
            z_r = r_theta * math.sqrt(2000)
            rows.append([sd, red, realized, zc.mean(), float(np.mean(zc ** 2)), float(np.mean(np.abs(zc) > 1.96)),
                         z0.mean(), float(np.mean(z0 ** 2)), float(np.mean(np.abs(z0) > 1.96)), r_theta, z_r])
    w(OUT / "calib_world_checks.csv",
      ["rank_sd", "target_reduction", "realized_reduction",
       "corrected: mean of per-account z (expect 0, se 0.022)", "corrected: mean z^2 (expect 1)", "corrected: share |z|>1.96 (expect 0.05)",
       "raw: mean z", "raw: mean z^2", "raw: share |z|>1.96", "corr(sum_D, theta)", "z of that corr (expect N(0,1))"], rows)
    return rows


if __name__ == "__main__":
    print(rho_beta())
    print(level_units())
    print(world_checks())
