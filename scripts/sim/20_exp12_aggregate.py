"""SIM-1 实验 1（偏差表）与实验 2（覆盖率表）：把逐账号明细按“结局 × 记录长度”汇总成表。

读 ~/riichiskill/sim/detail/ 下 10_worlds_and_detail.py 产出的明细；输出汇总表到 results/sim/：
  exp1_bias_<use>.csv       各估计器的偏差（估计 - 真值）
  exp2_coverage_<use>.csv   四种区间的 95% 覆盖率、曾经不覆盖比例、平均宽度
每一格不少于 20 个账号才输出（小于 20 的格子整行丢弃）。
用法: python 20_exp12_aggregate.py [--sds 0.015,0.02,0.03,0.04,0.06] [--variants base] [--reps 1,2,3,4]
"""
import argparse
import os
import pathlib

import numpy as np

from riichiskill.sim import calibrate, evaluate

HOME = pathlib.Path(os.path.expanduser("~/riichiskill/sim"))
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "sim"
SCORES = ("raw", "c30", "c45", "c60")
OUTCOME_NAMES = {0: "打满", 1: "掉段出局", 2: "自愿停手"}
MIN_CELL = 20


def load_pooled(sd, variant, use, reps):
    parts = []
    for r in reps:
        f = HOME / "detail" / f"{calibrate.sd_tag(sd)}_{variant}_r{r}_{use}.npz"
        if f.exists():
            parts.append(evaluate.load_detail(f))
    if not parts:
        return None
    out = {}
    for k in parts[0]:
        if parts[0][k].shape[0] == 1 and k.startswith("pooled"):
            out[k] = np.concatenate([p[k] for p in parts])
        else:
            out[k] = np.concatenate([p[k] for p in parts])
    out["n_worlds"] = len(parts)
    return out


def groups(det, use):
    oc = det["first_outcome"] if use == "first" else det["final_outcome"]
    nb = evaluate.length_bin(det["n_use"])
    for o in (None, 0, 1, 2):
        for b in [None] + list(range(6)):
            m = (oc >= 0) if o is None else (oc == o)
            if b is not None:
                m = m & (nb == b)
            yield ("全部" if o is None else OUTCOME_NAMES[o]), ("全部" if b is None else evaluate.LENGTH_LABELS[b]), m


def cover(lo, hi, truth, m):
    ok = m & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(truth)
    if ok.sum() == 0:
        return np.nan, np.nan, 0
    return float(np.mean((lo[ok] <= truth[ok]) & (truth[ok] <= hi[ok]))), float(np.mean(hi[ok] - lo[ok])), int(ok.sum())


def flag_rate(flag, m):
    ok = m & (flag >= 0)
    return (float(np.mean(flag[ok] == 1)) if ok.sum() else np.nan), int(ok.sum())


def mean_se(x, m):
    v = x[m & np.isfinite(x)]
    if len(v) < 2:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def pooled_const(mean, n_use):
    """全体账号的“合并均值”（按对局数加权）：作为“人人同一个数”的基线预测。"""
    ok = (n_use >= 1) & np.isfinite(mean)
    return float(np.sum(n_use[ok] * mean[ok]) / np.sum(n_use[ok]))


def rmse(x, m):
    v = x[m & np.isfinite(x)]
    return float(np.sqrt(np.mean(v * v))) if len(v) else np.nan


def run(sd, variant, use, reps):
    det = load_pooled(sd, variant, use, reps)
    if det is None:
        return [], []
    bias_rows, cov_rows = [], []
    mu, tl = det["mu_real"], det["t_level"]
    n_use = det["n_use"].astype(np.float64)
    for oname, bname, m in groups(det, use):
        m = m & (det["n_use"] >= 1)
        if m.sum() < MIN_CELL:
            continue
        shift = mean_se(mu - tl, m)[0]
        for s in SCORES:
            g = lambda k: det[f"{s}__{k}"]
            b_mean = mean_se(g("mean") - mu, m)
            b_hier = mean_se(g("hm") - mu, m)
            b_opp_t = mean_se(g("om") - tl, m)
            b_opp_mu = mean_se(g("om") - mu, m)
            w = n_use[m & np.isfinite(g("mean"))]
            gw = float(np.sum(w * (g("mean") - mu)[m & np.isfinite(g("mean"))]) / w.sum())
            base = dict(sd=sd, variant=variant, use=use, score=s, outcome=oname, length=bname,
                        n_accounts=int(m.sum()), mean_games=float(n_use[m].mean()), n_worlds=det["n_worlds"])
            bias_rows.append({**base,
                              "bias_sample_mean": b_mean[0], "se_sample_mean": b_mean[1],
                              "bias_hier": b_hier[0], "se_hier": b_hier[1],
                              "bias_opp_vs_level": b_opp_t[0], "se_opp": b_opp_t[1],
                              "bias_opp_vs_mu": b_opp_mu[0],
                              "bias_game_weighted_sample_mean": gw,
                              "shift_mu_minus_level": shift,
                              "rmse_sample_mean": rmse(g("mean") - mu, m), "rmse_hier": rmse(g("hm") - mu, m),
                              "rmse_opp_vs_level": rmse(g("om") - tl, m),
                              "rmse_constant_pooled_mean_vs_mu": rmse(np.full(len(mu), pooled_const(g("mean"), n_use)) - mu, m)})
            nc, nw, nn = cover(g("nlo"), g("nhi"), mu, m)
            hc, hw, hn = cover(g("hlo"), g("hhi"), mu, m)
            oc_, ow, on = cover(g("olo"), g("ohi"), tl, m)
            ac, aw, an = cover(g("alo"), g("ahi"), mu, m)
            ec, ew, en = cover(g("elo"), g("ehi"), mu, m)
            am, _ = flag_rate(g("amiss"), m)
            em, _ = flag_rate(g("emiss"), m)
            row = {**base,
                   "cov_normal": nc, "width_normal": nw, "n_normal": nn,
                   "cov_hier": hc, "width_hier": hw,
                   "cov_opp_vs_level": oc_, "width_opp": ow,
                   "cov_asym_cs_end": ac, "width_asym_cs": aw, "ever_miss_asym_cs": am, "n_cs": an,
                   "cov_eb_cs_end": ec, "width_eb_cs": ew, "ever_miss_eb_cs": em}
            if s != "raw":
                tc, tw, _ = cover(g("etlo"), g("ethi"), mu, m)
                tm, _ = flag_rate(g("etmiss"), m)
                row.update({"cov_eb_tight_end": tc, "width_eb_tight": tw, "ever_miss_eb_tight": tm})
            cov_rows.append(row)
    return bias_rows, cov_rows


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if (r.get(k) is None or (isinstance(r.get(k), float) and not np.isfinite(r[k])))
                             else (f"{r[k]:.6g}" if isinstance(r[k], (float, np.floating)) else str(r[k])) for k in keys) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sds", default="0.015,0.02,0.03,0.04,0.06")
    ap.add_argument("--variants", default="base")
    ap.add_argument("--reps", default="1,2,3,4")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    reps = [int(x) for x in args.reps.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    for use in ("first", "all"):
        B, C = [], []
        for v in args.variants.split(","):
            for sd in [float(x) for x in args.sds.split(",")]:
                b, c = run(sd, v, use, reps)
                B += b
                C += c
        write_csv(OUT / f"exp1_bias_{use}{args.tag}.csv", B)
        write_csv(OUT / f"exp2_coverage_{use}{args.tag}.csv", C)
        print(use, len(B), len(C))


if __name__ == "__main__":
    main()
