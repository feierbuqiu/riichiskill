"""SIM-1 实验 5（分辨率表）与实验 6（可靠度曲线）。

世界：均衡世界（无升降段、无停手），A=3200 个账号各打 5000 个半庄，随机配桌；每个账号间标准差档 3 个重复世界。
成绩口径：raw、c30、c45、c60（修正后，方差降幅 30/45/60%）。
用每个账号的前 N 局，N 取 {200,300,500,750,1000,1500,2000,3000,5000}。

实验 5
- 随机抽 30 万对账号（每个世界），对每个 N、每种成绩口径、三种“分出高下”的规则：
  (a) 两个逐人样本均值之差的 z 检验（|差| / √(se1²+se2²) > 1.96）；
  (b) 两个逐人 95% 区间互不重叠；
  (c) 层级正态后验均值之差的 z 检验（|差| / √(后验方差之和) > 1.96）。
  同时报告“分开了的对子里，大小顺序与真实平均顺位一致的比例”。真值用账号真实平均顺位 m(θ)。
- 按真实水平差 |Δ| 分箱（0.02、0.03、0.05、0.10 附近）给出实际分开比例，并与正态近似的解析值对照。
- 所需半庄数：两个逐人样本均值之差的标准差为 √2·s/√N（s 为该成绩口径的单局标准差，取模拟里的账号内合并标准差）。
  水平差 Δ 的一对账号：期望的 z 刚好等于 1.96 所需 N = (1.96·√2·s/Δ)²（“分得出”的最低要求，功效 50%）；
  功效 80% 取 (1.96+0.8416)；功效 95% 取 (1.96+1.645)。
实验 6
- 单双号分半（奇数局 vs 偶数局的账号间相关 r，斯皮尔曼-布朗换算 2r/(1+r)）；
- 用真值直接算：Var(账号真实水平) / Var(估计值)，真实水平取账号这 N 局的事前期望名次均值；以及估计值与真值相关的平方；
- 解析对照：Var(真值)/(Var(真值) + s²/N)。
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
RAW = pathlib.Path.home() / "riichiskill" / "sim" / "exp56"
RES = ROOT / "results" / "sim"
CUTS = [200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000]
RES_N = [200, 500, 1000, 2000, 5000]
TYPES = ["raw", "c30", "c45", "c60"]
GAP_BINS = [(0.015, 0.025, 0.02), (0.025, 0.04, 0.03), (0.04, 0.075, 0.05), (0.075, 0.125, 0.10)]
Z = 1.959964


def block_sums(bw, cuts, chunk=1600):
    """各账号在每个切点的成绩和、平方和，奇数局（第1、3、…局）和、偶数局和，以及事前期望名次和。"""
    assert all(c % 2 == 0 for c in cuts)
    A = bw.y.shape[0]
    R = bw.d.shape[0]
    T = 1 + R
    S1 = np.zeros((T, len(cuts), A))
    S2 = np.zeros((T, len(cuts), A))
    SO = np.zeros((T, len(cuts), A))
    SE = np.zeros((T, len(cuts), A))
    SEE = np.zeros((len(cuts), A))
    a1 = np.zeros((T, A))
    a2 = np.zeros((T, A))
    ao = np.zeros((T, A))
    ae = np.zeros((T, A))
    aee = np.zeros(A)
    prev = 0
    for j, c in enumerate(cuts):
        for r0 in range(0, A, chunk):
            r1 = min(A, r0 + chunk)
            y = bw.y[r0:r1, prev:c].astype(np.float64)
            blocks = [y] + [y - bw.betas[k] * bw.d[k, r0:r1, prev:c].astype(np.float64) for k in range(R)]
            for t, x in enumerate(blocks):
                a1[t, r0:r1] += x.sum(axis=1)
                a2[t, r0:r1] += (x * x).sum(axis=1)
                ao[t, r0:r1] += x[:, 0::2].sum(axis=1)
                ae[t, r0:r1] += x[:, 1::2].sum(axis=1)
            aee[r0:r1] += bw.e[r0:r1, prev:c].astype(np.float64).sum(axis=1)
        S1[:, j] = a1
        S2[:, j] = a2
        SO[:, j] = ao
        SE[:, j] = ae
        SEE[j] = aee
        prev = c
    return S1, S2, SO, SE, SEE


def run_world(sd, rep, accounts, n_pairs):
    seed = 5_000_000 + int(round(sd * 1000)) * 100 + rep
    bw = generate_balanced(accounts, CUTS[-1], sd, seed=seed)
    S1, S2, SO, SE, SEE = block_sums(bw, CUTS)
    rng = np.random.default_rng(seed + 1)
    A = accounts
    ii = rng.integers(0, A, n_pairs)
    jj = rng.integers(0, A, n_pairs)
    ok = ii != jj
    ii, jj = ii[ok], jj[ok]
    t_gap = bw.t_level[ii] - bw.t_level[jj]
    rows5, rows6, rowsb, sdrows = [], [], [], []
    for jN, N in enumerate(CUTS):
        truth = SEE[jN] / N
        for t, tname in enumerate(TYPES):
            mean = S1[t, jN] / N
            ss = np.maximum(S2[t, jN] - N * mean * mean, 0.0)
            var_i = ss / (N - 1)
            se = np.sqrt(var_i / N)
            # --- 实验 6
            om = SO[t, jN] / (N / 2)
            em = SE[t, jN] / (N / 2)
            r = float(np.corrcoef(om, em)[0, 1])
            rows6.append({"sd": sd, "rep": rep, "score": tname, "N": N, "r_half": r, "rel_splithalf_SB": 2 * r / (1 + r),
                          "rel_truth": float(truth.var(ddof=1) / mean.var(ddof=1)),
                          "corr2_truth": float(np.corrcoef(mean, truth)[0, 1] ** 2),
                          "rel_theory": float(truth.var(ddof=1) / (truth.var(ddof=1) + var_i.mean() / N)),
                          "per_game_sd": float(math.sqrt(var_i.mean()))})
            if N not in RES_N:
                continue
            # --- 实验 5
            fit = hier.fit_hier_normal(np.full(A, N, dtype=np.int64), mean, ss)
            dm = mean[ii] - mean[jj]
            z_s = np.abs(dm) / np.sqrt(se[ii] ** 2 + se[jj] ** 2)
            sep_s = z_s > Z
            lo, hi = mean - Z * se, mean + Z * se
            sep_o = (lo[ii] > hi[jj]) | (lo[jj] > hi[ii])
            dp = fit.post_mean[ii] - fit.post_mean[jj]
            z_h = np.abs(dp) / np.sqrt(fit.post_sd[ii] ** 2 + fit.post_sd[jj] ** 2)
            sep_h = z_h > Z
            right_s = np.sign(dm) == np.sign(t_gap)
            right_h = np.sign(dp) == np.sign(t_gap)
            rows5.append({"sd": sd, "rep": rep, "score": tname, "N": N, "pairs": len(ii),
                          "sep_z": float(sep_s.mean()), "sep_nonoverlap": float(sep_o.mean()), "sep_hier": float(sep_h.mean()),
                          "right_among_sep_z": float(right_s[sep_s].mean()) if sep_s.any() else float("nan"),
                          "right_among_sep_hier": float(right_h[sep_h].mean()) if sep_h.any() else float("nan"),
                          "right_all_pairs_z": float(right_s.mean())})
            s = math.sqrt(var_i.mean())
            for lo_g, hi_g, c in GAP_BINS:
                m = (np.abs(t_gap) >= lo_g) & (np.abs(t_gap) < hi_g)
                if m.sum() < 50:
                    continue
                gbar = float(np.abs(t_gap[m]).mean())
                pa = float(stats.norm.cdf(gbar * math.sqrt(N) / (math.sqrt(2) * s) - Z) + stats.norm.cdf(-gbar * math.sqrt(N) / (math.sqrt(2) * s) - Z))
                rowsb.append({"sd": sd, "rep": rep, "score": tname, "N": N, "gap_center": c, "pairs": int(m.sum()),
                              "mean_gap": gbar, "sep_emp": float(sep_s[m].mean()), "sep_analytic": pa})
    # 单局标准差（N=5000）
    jN = len(CUTS) - 1
    for t, tname in enumerate(TYPES):
        mean = S1[t, jN] / CUTS[jN]
        ss = np.maximum(S2[t, jN] - CUTS[jN] * mean * mean, 0.0)
        sdrows.append({"sd": sd, "rep": rep, "score": tname, "per_game_sd": float(math.sqrt((ss / (CUTS[jN] - 1)).mean()))})
    return rows5, rows6, rowsb, sdrows


def write_rows(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def run(sd, reps, accounts, n_pairs):
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / calibrate.sd_tag(sd)
    t0 = time.time()
    all5, all6, allb, alls = [], [], [], []
    for rep in range(1, reps + 1):
        r5, r6, rb, rs = run_world(sd, rep, accounts, n_pairs)
        all5 += r5
        all6 += r6
        allb += rb
        alls += rs
    write_rows(str(out) + "_exp5.csv", all5)
    write_rows(str(out) + "_exp6.csv", all6)
    write_rows(str(out) + "_bins.csv", allb)
    write_rows(str(out) + "_sd.csv", alls)
    print(f"sd={sd} done {time.time() - t0:.0f}s", flush=True)


def aggregate():
    from tabutil import Table, table_from_rows
    RES.mkdir(parents=True, exist_ok=True)

    def load(suffix):
        return Table.concat([Table.read(f) for f in sorted(RAW.glob(f"sd*_{suffix}.csv"))])

    def mean_by(tab, keys, vals):
        out = {k: [] for k in keys + vals}
        for key, g in tab.groups(*keys):
            for k, v in zip(keys, key):
                out[k].append(v)
            for v in vals:
                out[v].append(float(np.nanmean(g[v])))
        return Table({k: np.array(v, dtype=object if k == "score" else float) for k, v in out.items()})

    e5 = load("exp5")
    g5 = mean_by(e5, ["sd", "score", "N"], ["pairs", "sep_z", "sep_nonoverlap", "sep_hier", "right_among_sep_z",
                                             "right_among_sep_hier", "right_all_pairs_z"])
    g5.cols = {("rank_sd" if k == "sd" else k): v for k, v in g5.cols.items()}
    g5.write(RES / "exp5_resolution.csv")
    bins = load("bins")
    out = {k: [] for k in ["rank_sd", "score", "N", "gap_center", "pairs", "mean_gap", "sep_emp", "sep_analytic"]}
    for key, g in bins.groups("sd", "score", "N", "gap_center"):
        for k, v in zip(["rank_sd", "score", "N", "gap_center"], key):
            out[k].append(v)
        out["pairs"].append(float(g["pairs"].sum()))
        for k in ("mean_gap", "sep_emp", "sep_analytic"):
            out[k].append(float(np.mean(g[k])))
    Table({k: np.array(v, dtype=object if k == "score" else float) for k, v in out.items()}).write(RES / "exp5_separation_by_gap.csv")
    sdd = mean_by(load("sd"), ["sd", "score"], ["per_game_sd"])
    rows = []
    for i in range(len(sdd)):
        s_, sc, sg = sdd["sd"][i], sdd["score"][i], sdd["per_game_sd"][i]
        for g in (0.02, 0.03, 0.05, 0.10):
            base = math.sqrt(2) * sg / g
            rows.append([s_, sc, sg, g, (Z * base) ** 2, ((Z + 0.841621) * base) ** 2, ((Z + 1.644854) * base) ** 2])
    table_from_rows(["rank_sd", "score", "per_game_sd", "gap_in_mean_rank", "games_needed_expected_z_1.96",
                     "games_needed_power80", "games_needed_power95"], rows).write(RES / "exp5_games_needed.csv")
    e6 = load("exp6")
    out = {k: [] for k in ["rank_sd", "score", "N", "rel_splithalf_SB", "rel_truth", "corr2_truth", "rel_theory",
                           "rel_truth_min", "rel_truth_max", "per_game_sd"]}
    for key, g in e6.groups("sd", "score", "N"):
        for k, v in zip(["rank_sd", "score", "N"], key):
            out[k].append(v)
        for k in ("rel_splithalf_SB", "rel_truth", "corr2_truth", "rel_theory", "per_game_sd"):
            out[k].append(float(np.mean(g[k])))
        out["rel_truth_min"].append(float(np.min(g["rel_truth"])))
        out["rel_truth_max"].append(float(np.max(g["rel_truth"])))
    Table({k: np.array(v, dtype=object if k == "score" else float) for k, v in out.items()}).write(RES / "exp6_reliability.csv")
    print("written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", type=float, default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--accounts", type=int, default=3200)
    ap.add_argument("--pairs", type=int, default=300000)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.sd is not None:
        run(a.sd, a.reps, a.accounts, a.pairs)
    if a.aggregate:
        aggregate()
