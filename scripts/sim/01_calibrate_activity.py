"""SIM-1：标定活跃度分布参数，使模拟的“各账号对局数分位数”大致像真实情况。

只读 results/catalog_stats/account_games_distribution.csv（汇总文件，不含名字）。
用法: python 01_calibrate_activity.py [--accounts 4000] [--iters 80]
输出: results/sim/calibration_games_distribution.csv（真实分位数、模拟分位数、比值）
      并在标准输出打印找到的 (activity_median, activity_sigma, entry_frac)。
这些参数是“假设”：只保证对局数分位数大致像，不保证别的方面像真实情况。
"""
import argparse
import dataclasses
import pathlib

import numpy as np
from scipy import optimize

from riichiskill.sim import world

ROOT = pathlib.Path(__file__).resolve().parents[2]
REAL = ROOT / "results" / "catalog_stats" / "account_games_distribution.csv"
OUT = ROOT / "results" / "sim" / "calibration_games_distribution.csv"
QS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def read_real():
    d = {}
    for line in REAL.read_text(encoding="utf-8").splitlines()[1:]:
        k, v = line.split(",")
        d[k] = float(v)
    return d


def simulate(params, seed_shift=0):
    p = dataclasses.replace(params, seed=params.seed + seed_shift)
    w = world.generate_world(p)
    return world.games_quantiles(w.n_games), w


def objective(x, base, real):
    am, sg, ef = np.exp(x[0]), base.activity_sigma, 1.0 / (1.0 + np.exp(-x[1]))
    p = dataclasses.replace(base, activity_median=am, activity_sigma=sg, entry_frac=ef)
    q, _ = simulate(p)
    r = [np.log(max(q[f"quantile_{x_}"], 1.0)) - np.log(real[f"quantile_{x_}"]) for x_ in QS]
    r.append(np.log(q["mean_games"]) - np.log(real["mean_games"]))
    return float(np.sum(np.square(r)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounts", type=int, default=4000)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--sigma", type=float, default=1.8, help="活跃度对数正态的 sigma（固定，不参与寻优，避免寻优跑到饱和的极端）")
    ap.add_argument("--rank-sd", type=float, default=world.calibrate.DEFAULT_RANK_SD, help="账号间平均顺位标准差档（默认 0.02）")
    args = ap.parse_args()
    real = read_real()
    base = world.WorldParams(n_accounts=args.accounts, activity_sigma=args.sigma, rank_sd=args.rank_sd)
    x0 = np.array([np.log(0.05), 0.0])
    res = optimize.minimize(objective, x0, args=(base, real), method="Nelder-Mead",
                            options={"maxfev": args.iters, "xatol": 1e-3, "fatol": 1e-4})
    am, sg, ef = float(np.exp(res.x[0])), args.sigma, float(1.0 / (1.0 + np.exp(-res.x[1])))
    print(f"best: activity_median={am:.5f} activity_sigma={sg:.4f} entry_frac={ef:.4f} objective={res.fun:.4f}")
    # 用大一点的世界复核
    best = dataclasses.replace(base, n_accounts=10_000, activity_median=am, activity_sigma=sg, entry_frac=ef)
    q, w = simulate(best)
    rows = ["item,real,sim,sim_over_real"]
    for k in [f"quantile_{x}" for x in QS] + ["mean_games", "max_games"]:
        rows.append(f"{k},{real[k]:.1f},{q[k]:.1f},{q[k] / real[k]:.3f}")
    for thr in (10, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
        n_sim = int((w.n_games >= thr).sum()) / 10_000
        n_real = real[f"accounts_with_games_ge_{thr}"] / real["accounts"]
        rows.append(f"share_games_ge_{thr},{n_real:.4f},{n_sim:.4f},{n_sim / n_real:.3f}")
    oc = w.outcome()
    for k, nm in enumerate(("survived", "demoted_out", "voluntary")):
        rows.append(f"outcome_share_{nm},,{(oc == k).sum() / (oc >= 0).sum():.4f},")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
