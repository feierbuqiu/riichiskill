# -*- coding: utf-8 -*-
"""MS-FINAL 第七步（开封后的复核）：玉之间封存期的赛前不可预测检验（定理六第 1 条），修正项换成系数 1 的终局口径 L_final。

与冻结脚本 ms_sealed_eval.py 的检验一·不可预测同一统计量（_oof_r2_and_cluster_z：10 折按账号交叉拟合的线性回归，样本外 R² 与账号聚类 z，
种子 20261205），同样的四个赛前特征、同样的入选条件（历史至少 50 局）：
  历史原始均分、历史修正后均分、log(历史局数)：2019–2024 开发期玉之间全部对局（IND-1 次序），终局版用 yf 与 yf − L_final，截断版用 ytr 与 ytr − L_trunc_C；
  历史技术分均分：IND 的 ext 技术分（2026-12-07 22:55 的只读快照，截到 2024-08-19 的干净版；冻结时用的是未截的版本）。
封存期的 L：jade_final_sealed.py 存在封存目录里的逐局结果（2025、2026 两年合并）。另报四个特征各自单独的 z（冻结报告里列过）。
玉之间封存期的账号对应关系有缺陷（论文 §7.11），这里只报汇总数。输出 results/ms_final/jade_sealed_unpred.csv。"""
import csv
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "ms_final"
RUN = Path(os.path.expanduser("~/riichiskill/ms/runs/final"))
SNAP = RUN / "snap_ind_jade_20261207"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M = _load("ms_sealed_eval_frozen", "scripts/checks/ms_sealed_eval.py")
M.PROG_FILE = ROOT / "progress" / "MS-FINAL.txt"

from riichiskill.ms.ind import data as ID  # noqa: E402


def history() -> pl.DataFrame:
    seats, _ = ID.order_accounts(ID.read_seats("jade"))
    fr = pl.read_parquet(RUN / "jade_final_rows.parquet", columns=["game_id", "seat", "yf", "L_final", "ytr", "L_trunc_C"])
    h = seats.select(["game_id", "seat", "account_id"]).join(fr, on=["game_id", "seat"], how="inner")
    agg = h.group_by("account_id").agg(pl.len().alias("n_hist"), pl.col("yf").mean().alias("raw_f"), (pl.col("yf") - pl.col("L_final")).mean().alias("cor_f"),
                                       pl.col("ytr").mean().alias("raw_t"), (pl.col("ytr") - pl.col("L_trunc_C")).mean().alias("cor_t"))
    g = pl.read_parquet(SNAP / "jade_games.parquet", columns=["acc"])
    tech = np.load(SNAP / "jade_tech_ext.npy").astype(np.float64)
    assert len(tech) == g.height, "快照的技术分数组与账号表行数不一致"
    tm = pl.DataFrame({"account_id": g["acc"].to_numpy().astype(np.int64), "t": tech}).filter(pl.col("t").is_finite()) \
        .group_by("account_id").agg(pl.col("t").mean().alias("hist_tech_mean"))
    return agg.with_columns(pl.col("account_id").cast(pl.Int64)).join(tm, on="account_id", how="left")


def cluster_diag(X, y, acc, seed=20261205) -> dict:
    """与 _oof_r2_and_cluster_z 同一算法取出样本外预测，再看账号聚类 z 由谁贡献：
    逐账号的 S_a = Σ_g (pred − mean)(y − mean)；去掉封存期局数最多的 1% 账号后的 z；|S_a| 最大的 1% 账号占 Σ S_a² 的比例。"""
    rng = np.random.default_rng(seed)
    uacc, inv = np.unique(acc, return_inverse=True)
    fold = (rng.permutation(len(uacc)) % 10)[inv]
    pred = np.empty_like(y)
    for k in range(10):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        A = (X[tr] - mu) / sd
        ym = float(y[tr].mean())
        b = np.linalg.solve(A.T @ A + 1e-4 * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ym + ((X[te] - mu) / sd) @ b
    S = np.bincount(inv, weights=(pred - pred.mean()) * (y - y.mean()), minlength=len(uacc))
    n = np.bincount(inv, minlength=len(uacc))

    def z_of(m):
        return float(S[m].sum() / (np.std(S[m], ddof=1) * math.sqrt(m.sum())))

    big = n > np.quantile(n, 0.99)
    top = np.abs(S) >= np.quantile(np.abs(S), 0.99)
    return dict(max_games_per_account=int(n.max()), p99_games_per_account=float(np.quantile(n, 0.99)), median_games_per_account=float(np.median(n)),
                z_all=z_of(np.ones(len(S), bool)), z_without_top1pct_by_games=z_of(~big),
                share_S2_top1pct=float((S[top] ** 2).sum() / (S ** 2).sum()), share_games_top1pct_by_games=float(n[big].sum() / n.sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hist = history()
    from riichiskill.ms.luck import common as C4
    from riichiskill.ms.luck import export as EX
    JL = _load("jade_final_luck", "scripts/final/jade_final_luck.py")
    rpart = JL.start_rank_part()
    ppart = EX.start_pts_means().copy()
    M.authorize_sealed_majsoul_only()
    parts = []
    for year in (2025, 2026):
        rows = pl.read_parquet(M.SEALED / "ms_final" / f"jade_final_rows_{year}.parquet", columns=["game_id", "seat", "L_final", "L_trunc_C"])
        seats = pl.read_parquet(M.SEALED / "catalog" / "seats" / f"jade-{year}.parquet", columns=["game_id", "seat", "account_id"]) \
            .with_columns(pl.col("seat").cast(pl.Int8))
        parts.append(seats.join(rows.with_columns(pl.col("seat").cast(pl.Int8)), on=["game_id", "seat"], how="inner"))
    sdf = pl.concat(parts).filter(pl.col("account_id") >= 0).with_columns(pl.col("account_id").cast(pl.Int64))
    sdf = sdf.join(hist, on="account_id", how="inner").filter(pl.col("n_hist") >= 50)
    seat = sdf["seat"].to_numpy().astype(np.int64)
    fold = C4.folds_of(sdf["game_id"].to_list()).astype(np.int64)
    sdf = sdf.with_columns(pl.Series("L_final_no_start", sdf["L_final"].to_numpy() - (rpart[seat] + ppart[1 - fold, seat])))
    a_u = sdf["account_id"].to_numpy().astype(np.int64)
    out = []
    names = ("raw mean", "corrected mean", "log games", "decision score")
    # 零假设下统计量的分布：把账号的历史特征在账号之间随机打乱（y 的结构不动），20 次
    uacc, inv = np.unique(a_u, return_inverse=True)
    Xf = np.column_stack([sdf["raw_f"].to_numpy(), sdf["cor_f"].to_numpy(), np.log(sdf["n_hist"].to_numpy().astype(np.float64)),
                          np.nan_to_num(sdf["hist_tech_mean"].to_numpy(), nan=0.0)])
    first = np.unique(inv, return_index=True)[1]
    Xt = np.column_stack([sdf["raw_t"].to_numpy(), sdf["cor_t"].to_numpy(), np.log(sdf["n_hist"].to_numpy().astype(np.float64)),
                          np.nan_to_num(sdf["hist_tech_mean"].to_numpy(), nan=0.0)])
    perm_rows = []
    for plabel, Xall, ycol in (("final score", Xf, "L_final"), ("truncated score (frozen outcome)", Xt, "L_trunc_C")):
        Xacc = Xall[first]
        yv = sdf[ycol].to_numpy().astype(np.float64)
        prng = np.random.default_rng(7)
        zs = []
        for _ in range(20):
            perm = prng.permutation(len(uacc))
            _, zp = M._oof_r2_and_cluster_z(Xacc[perm][inv], yv, a_u, np.random.default_rng(20261205))
            zs.append(zp)
        perm_rows.append(dict(outcome=f"{plabel}, features permuted across accounts (20 draws)", n_seats=int(len(yv)), n_acc=int(len(uacc)),
                              r2_oos=float("nan"), cluster_z=float(np.mean(zs)), z_perm_sd=float(np.std(zs, ddof=1)),
                              z_perm_min=float(np.min(zs)), z_perm_max=float(np.max(zs))))
        print(perm_rows[-1], flush=True)
    for label, raw, cor, Lcol in (("final score, unit coefficients", "raw_f", "cor_f", "L_final"),
                                  ("final score, without the seat-order term", "raw_f", "cor_f", "L_final_no_start"),
                                  ("truncated score, coefficient C (frozen outcome)", "raw_t", "cor_t", "L_trunc_C")):
        X = np.column_stack([sdf[raw].to_numpy(), sdf[cor].to_numpy(), np.log(sdf["n_hist"].to_numpy().astype(np.float64)),
                             np.nan_to_num(sdf["hist_tech_mean"].to_numpy(), nan=0.0)])
        y = sdf[Lcol].to_numpy().astype(np.float64)
        r2, z = M._oof_r2_and_cluster_z(X, y, a_u, np.random.default_rng(20261205))
        row = dict(outcome=label, n_seats=int(len(y)), n_acc=int(len(np.unique(a_u))), r2_oos=r2, cluster_z=z)
        for k, nm in enumerate(names):
            _, zk = M._oof_r2_and_cluster_z(X[:, [k]], y, a_u, np.random.default_rng(20261205))
            row[f"z_{nm.replace(' ', '_')}"] = zk
        row.update(cluster_diag(X, y, a_u))
        out.append(row)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out.extend(perm_rows)
    keys = []
    for r in out:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "jade_sealed_unpred.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in out:
            w.writerow({k: (round(v, 7) if isinstance(v, float) else v) for k, v in r.items()})
    M.note("MS-FINAL 封存不可预测检验完成")


if __name__ == "__main__":
    main()
