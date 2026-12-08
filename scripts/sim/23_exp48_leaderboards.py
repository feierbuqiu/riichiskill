"""SIM-1 实验 4（榜首虚高）与实验 8（幸存者榜单）。

读 ~/riichiskill/sim/detail/ 下规则世界的逐账号明细（10_worlds_and_detail.py 产出），按账号的“全部对局”（use=all）和
“第一段记录”（use=first）各做一遍。符号约定：虚高 = 真值 - 估计值（平均顺位越小越好，正数表示估计比真值更好看）。

真值：逐人样本均值、层级后验、两种区间类排名用 mu_real（账号所用对局的事前期望名次均值，即实力档案 μ_i）；
含对手项的估计量估计的是账号水平对应的平均顺位 t_level，用 t_level 作真值。

实验 4：在场数 ≥ n_min 的账号里，按各估计器的估计值从小到大排名，取前 1%（至少 5 个）与前 10 名，
        算这些账号“估计值比真值好看多少”的平均。n_min 取 100、500、1000。
        另给三种“保守排名”：按区间上端排名（普通正态区间上端、层级后验区间上端、含对手项区间上端、渐近随时有效区间上端、
        经验伯恩斯坦区间上端），虚高仍按各自的点估计算。
实验 8：场数门槛 n_min 取 1、10、30、50、100、200、500、1000、2000、3000、5000；
        满足门槛的账号里，原始成绩（与修正后成绩、层级后验）的平均虚高、占全部账号的比例。
"""
import argparse
import os
import pathlib

import numpy as np

from riichiskill.sim import calibrate, evaluate
from tabutil import table_from_rows

HOME = pathlib.Path(os.path.expanduser("~/riichiskill/sim"))
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "sim"
SCORES = ("raw", "c30", "c45", "c60")
N_MIN_TOP = (100, 500, 1000)
N_MIN_SURV = (1, 10, 30, 50, 100, 200, 500, 1000, 2000, 3000, 5000)
# (名称, 排名所用的列后缀, 估计值列后缀, 真值键)
ESTS = [("样本均值", "mean", "mean", "mu_real"),
        ("层级后验均值", "hm", "hm", "mu_real"),
        ("含对手项水平", "om", "om", "t_level"),
        ("样本均值（按正态区间上端排名）", "nhi", "mean", "mu_real"),
        ("层级后验（按后验区间上端排名）", "hhi", "hm", "mu_real"),
        ("含对手项（按区间上端排名）", "ohi", "om", "t_level"),
        ("样本均值（按渐近随时有效区间上端排名）", "ahi", "mean", "mu_real"),
        ("样本均值（按经验伯恩斯坦区间上端排名）", "ehi", "mean", "mu_real")]


def top_inflation(rank_key, est, truth, elig, k_frac, k_abs):
    idx = np.where(elig & np.isfinite(rank_key) & np.isfinite(est) & np.isfinite(truth))[0]
    if len(idx) < 20:
        return np.nan, 0
    k = max(5, int(round(k_frac * len(idx)))) if k_frac else k_abs
    k = min(k, len(idx))
    sel = idx[np.argpartition(rank_key[idx], k - 1)[:k]]
    return float(np.mean(truth[sel] - est[sel])), k


def run(sds, reps, variant="base", tag=""):
    rows4, rows8 = [], []
    for use in ("all", "first"):
        for sd in sds:
            dets = []
            for r in reps:
                f = HOME / "detail" / f"{calibrate.sd_tag(sd)}_{variant}_r{r}_{use}.npz"
                if f.exists():
                    dets.append(evaluate.load_detail(f))
            if not dets:
                continue
            for score in SCORES:
                for name, rk, ek, tk in ESTS:
                    for n_min in N_MIN_TOP:
                        for lab, kf, ka in (("前1%", 0.01, None), ("前10名", None, 10)):
                            vals, ks, ne = [], [], []
                            for d in dets:
                                elig = d["n_use"] >= n_min
                                v, k = top_inflation(d[f"{score}__{rk}"], d[f"{score}__{ek}"], d[tk], elig, kf, ka)
                                if np.isfinite(v):
                                    vals.append(v)
                                    ks.append(k)
                                    ne.append(int(elig.sum()))
                            if vals:
                                rows4.append([variant, sd, use, score, name, n_min, lab, float(np.mean(ks)), float(np.mean(ne)),
                                              float(np.mean(vals)),
                                              float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan, len(vals)])
                # 实验 8
                for n_min in N_MIN_SURV:
                    for name, ek, tk in (("样本均值", "mean", "mu_real"), ("层级后验均值", "hm", "mu_real"), ("含对手项水平", "om", "t_level")):
                        infl, shares = [], []
                        for d in dets:
                            ok = (d["n_use"] >= n_min) & np.isfinite(d[f"{score}__{ek}"]) & np.isfinite(d[tk])
                            if ok.sum() >= 20:
                                infl.append((d[tk][ok] - d[f"{score}__{ek}"][ok]).astype(float))
                                shares.append(ok.sum() / (d["n_use"] >= 1).sum())
                        if infl:
                            allv = np.concatenate(infl)
                            rows8.append([variant, sd, use, score, name, n_min, float(np.mean(shares)), float(len(allv) / len(infl)),
                                          float(allv.mean()), float(allv.std(ddof=1) / np.sqrt(len(allv))), len(infl)])
    OUT.mkdir(parents=True, exist_ok=True)
    table_from_rows(["variant", "rank_sd", "use", "score", "estimator", "n_min_games", "top_group", "accounts_in_top", "eligible_accounts_per_world",
                     "inflation(truth-estimate)", "se_across_worlds", "worlds"], rows4).write(OUT / f"exp4_top_inflation{tag}.csv")
    table_from_rows(["variant", "rank_sd", "use", "score", "estimator", "n_min_games", "share_of_all_accounts", "eligible_accounts_per_world",
                     "mean_inflation(truth-estimate)", "se", "worlds"], rows8).write(OUT / f"exp8_survivor_inflation{tag}.csv")
    print("written", len(rows4), len(rows8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sds", type=str, default="0.015,0.02,0.03,0.04,0.06")
    ap.add_argument("--reps", type=str, default="1,2,3,4")
    ap.add_argument("--variants", type=str, default="base")
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()
    for v in a.variants.split(","):
        run([float(x) for x in a.sds.split(",")], [int(x) for x in a.reps.split(",")], v, a.tag)
