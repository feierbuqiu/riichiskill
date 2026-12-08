# -*- coding: utf-8 -*-
"""MS-FINAL 核对表：读 ~/riichiskill/ms/runs/final/ 的逐局结果，只输出汇总数字（不含对局编号、账号）。
  results/ms_final/validate_A.csv   新格式对局：x 模式（用记录的杠宝牌与里宝）与真实点数逐局比较；b 模式（当作旧格式）的误差，与截断成绩比较
  results/ms_final/status_B.csv     旧格式对局：重建状态计数、结果不唯一的比例、残余方差
得分按房间规则：王座之间 W_THRONE，玉之间 W_JADE。"""
import csv
import glob
import os

import numpy as np

from riichiskill.ms.final import reconstruct as R

RUN = os.path.expanduser("~/riichiskill/ms/runs/final")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "ms_final")
os.makedirs(OUT, exist_ok=True)


def score(pts, ranks, w):
    pts = pts.astype(np.int64)
    c = -((-(pts - 25000)) // 1000)
    return c + w[np.clip(ranks.astype(np.int64), 1, 4) - 1]


def a_stats(z, w) -> dict:
    keep = z["keep"] & z["use"]
    xs, bs = z["x_status"], z["b_status"]
    ok = keep & (xs == R.OK_EXACT)
    d_ok = (z["x_delta"] == z["true_delta"]).all(1)
    p_ok = (z["x_pts"] == z["true_pts"]).all(1)
    r_ok = (z["x_ranks"] == z["true_ranks"]).all(1)
    yt = score(z["true_pts"], z["true_ranks"], w)
    ytr = score(z["pre_pts"], z["pre_rank"], w)
    bm = keep & (bs <= R.OK_ENUM)
    e = (z["b_ey"] - yt)[bm]
    et = (ytr - yt)[bm]
    pr_true = np.take_along_axis(z["b_prank"], (z["true_ranks"].astype(np.int64) - 1)[..., None], axis=2)[..., 0]
    a = ok & (z["x_add0"] >= 0) & (z["b_add0"] >= 0)
    out = dict(
        games=int(keep.sum()),
        last_hand_win=int((keep & np.isin(z["code"], R.WIN_CODES)).sum()),
        last_hand_exhaustive=int((keep & (z["code"] == 4)).sum()),
        miss_nagashi=int((keep & (bs == R.MISS_NAGASHI)).sum()),
        miss_abortive=int((keep & (bs == R.MISS_ABORTIVE)).sum()),
        miss_triple_ron=int((keep & (bs == R.MISS_TRIPLE)).sum()),
        miss_hand_or_model=int((keep & (bs == R.MISS_HAND)).sum()),
        miss_no_end_outcome=int((keep & (bs == R.MISS_NOEND)).sum()),
        miss_other=int((keep & (bs == R.MISS_OTHER)).sum()),
        x_reconstructed=int(ok.sum()),
        x_delta_identical=int((ok & d_ok).sum()),
        x_final_pts_identical=int((ok & p_ok).sum()),
        x_ranks_identical=int((ok & r_ok).sum()),
        x_outcome_ends_game=int((ok & (z["x_endok"] == 1)).sum()),
        kan_rule_equals_record=int((ok & (z["m_kan"] >= 0) & (z["m_kan"] == z["nd_rec"] - 1)).sum()),
        kan_rule_checked=int((ok & (z["m_kan"] >= 0)).sum()),
        b_games=int(bm.sum()),
        b_unique=int((bm & (bs == R.OK_EXACT)).sum()),
        b_mean_err=float(e.mean()), b_sd_err=float(e.std()), b_rmse=float(np.sqrt((e ** 2).mean())),
        b_abs_err_p50=float(np.quantile(np.abs(e), 0.5)), b_abs_err_p90=float(np.quantile(np.abs(e), 0.9)),
        b_abs_err_p99=float(np.quantile(np.abs(e), 0.99)),
        b_corr=float(np.corrcoef(z["b_ey"][bm].ravel(), yt[bm].ravel())[0, 1]),
        b_mean_resid_var=float(z["b_vy"][bm].mean()),
        b_mean_prob_true_rank=float(pr_true[bm].mean()),
        trunc_mean_err=float(et.mean()), trunc_sd_err=float(et.std()), trunc_rmse=float(np.sqrt((et ** 2).mean())),
        trunc_corr=float(np.corrcoef(ytr[bm].ravel(), yt[bm].ravel())[0, 1]),
        trunc_rank_equals_final=float((z["pre_rank"][bm] == z["true_ranks"][bm]).mean()),
        addhan_n=int(a.sum()), addhan_actual=float(z["x_add0"][a].mean()), addhan_pred_end=float(z["b_add0"][a].mean()),
        addhan_pred_uncond=float(z["b_add0_uncond"][a].mean()),
        addhan_diff_se=float(np.std(z["x_add0"][a] - z["b_add0"][a]) / np.sqrt(max(1, a.sum()))),
        var_true=float(yt[bm].var()), var_recon=float(z["b_ey"][bm].var()), var_trunc=float(ytr[bm].var()),
    )
    return out


def b_stats(z) -> dict:
    keep = z["keep"]
    bs = z["b_status"]
    bm = keep & (bs <= R.OK_ENUM)
    out = dict(games=int(keep.sum()), reconstructed=int(bm.sum()), unique=int((bm & (bs == R.OK_EXACT)).sum()))
    for s in range(2, 8):
        out["miss_" + R.STATUS_NAMES[s]] = int((keep & (bs == s)).sum())
    out["mean_resid_var"] = float(z["b_vy"][bm].mean())
    out["share_pend_lt_1"] = float((z["b_pend"][bm & (bs == R.OK_ENUM)] < 1).mean())
    return out


def write(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


rows_a, pool = [], {"throne": [], "jade": []}
for p in sorted(glob.glob(os.path.join(RUN, "A_*.npz"))):
    _, room, year = os.path.basename(p)[:-4].split("_")
    z = dict(np.load(p))
    w = R.W_THRONE if room == "throne" else R.W_JADE
    rows_a.append(dict(room=room, year=year, **a_stats(z, w)))
    pool[room].append(z)
for room, zs in pool.items():
    if zs:
        zz = {k: np.concatenate([z[k] for z in zs]) for k in zs[0] if zs[0][k].ndim >= 1 and k != "game_id"}
        rows_a.append(dict(room=room, year="all", **a_stats(zz, R.W_THRONE if room == "throne" else R.W_JADE)))
write(os.path.join(OUT, "validate_A.csv"), rows_a)
rows_b = []
for p in sorted(glob.glob(os.path.join(RUN, "B_*.npz"))):
    _, room, year = os.path.basename(p)[:-4].split("_")
    rows_b.append(dict(room=room, year=year, **b_stats(dict(np.load(p)))))
if rows_b:
    write(os.path.join(OUT, "status_B.csv"), rows_b)
for r in rows_a:
    if r["year"] == "all":
        print(r)
for r in rows_b:
    print(r)
