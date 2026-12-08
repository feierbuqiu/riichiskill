"""SIM-1：实验所用的规则世界（base，每个标准差档 4 个重复世界，每个世界 1 万个账号）的“每账号对局数分布”与真实分布的对照，
以及三类结局的占比。

真实分布只读 results/catalog_stats/account_games_distribution.csv（汇总文件，不含名字）。
模拟的对局数取自 ~/riichiskill/sim/detail/ 里明细的 n_games（全部对局，只统计打过至少 1 局的账号）。
输出 results/sim/calibration_games_distribution_worlds.csv。
"""
import csv
import os
import pathlib

import numpy as np

from riichiskill.sim import calibrate, evaluate

HOME = pathlib.Path(os.path.expanduser("~/riichiskill/sim"))
ROOT = pathlib.Path(__file__).resolve().parents[2]
REAL = ROOT / "results" / "catalog_stats" / "account_games_distribution.csv"
OUT = ROOT / "results" / "sim" / "calibration_games_distribution_worlds.csv"
QS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
THR = (10, 50, 100, 200, 500, 1000, 2000, 5000, 10000)


def main():
    real = {}
    with open(REAL, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            real[r["item"]] = float(r["value"])
    n_real = real["accounts_with_games_ge_1"]
    sims = {}
    for sd in calibrate.RANK_SD_LEVELS:
        ng, oc, fo = [], [], []
        for rep in (1, 2, 3, 4):
            f = HOME / "detail" / f"{calibrate.sd_tag(sd)}_base_r{rep}_all.npz"
            if f.exists():
                d = evaluate.load_detail(f)
                ng.append(d["n_games"])
                oc.append(d["final_outcome"])
                fo.append(d["first_outcome"])
        if ng:
            sims[sd] = (np.concatenate(ng), np.concatenate(oc), np.concatenate(fo))
    rows = []
    sds = sorted(sims)
    for q in QS:
        key = f"quantile_{q}"
        rows.append([key, real[key]] + [float(np.quantile(sims[s][0][sims[s][0] >= 1], q)) for s in sds])
    rows.append(["mean_games", real["mean_games"]] + [float(sims[s][0][sims[s][0] >= 1].mean()) for s in sds])
    rows.append(["max_games", real["max_games"]] + [float(sims[s][0].max()) for s in sds])
    for k in THR:
        rows.append([f"share_games_ge_{k}", real[f"accounts_with_games_ge_{k}"] / n_real] +
                    [float(np.mean(sims[s][0][sims[s][0] >= 1] >= k)) for s in sds])
    for o, nm in ((0, "final_outcome_share_打满"), (1, "final_outcome_share_掉段出局"), (2, "final_outcome_share_自愿停手")):
        rows.append([nm, ""] + [float(np.mean(sims[s][1][sims[s][1] >= 0] == o)) for s in sds])
    for o, nm in ((0, "first_spell_outcome_share_打满"), (1, "first_spell_outcome_share_掉段出局"), (2, "first_spell_outcome_share_自愿停手")):
        rows.append([nm, ""] + [float(np.mean(sims[s][2][sims[s][2] >= 0] == o)) for s in sds])
    rows.append(["share_of_accounts_never_playing", ""] + [float(np.mean(sims[s][0] == 0)) for s in sds])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "real"] + [f"sim_rank_sd_{s}" for s in sds] + ["ratio_sim_sd0.02_over_real"])
        for r in rows:
            ratio = (r[sds.index(calibrate.DEFAULT_RANK_SD) + 2] / r[1]) if (r[1] != "" and r[1] != 0) else ""
            w.writerow([r[0], r[1]] + [f"{v:.5g}" for v in r[2:]] + [f"{ratio:.3f}" if ratio != "" else ""])
    print("written", OUT.name, len(rows))


if __name__ == "__main__":
    main()
