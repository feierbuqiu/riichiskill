# -*- coding: utf-8 -*-
"""MS-FINAL 第三步：玉之间账号内方差，截断成绩（复现 IND-1 的数）与重建的终局成绩并列。只输出人群层面的数。

账号与半庄次序同 IND-1（ms.ind.data：目录库座位表，至少 21 个半庄的账号，按账号、日期、对局序号排）。终局成绩的表去掉不能重建的半庄
（最后一局是三家和了、流し满贯、途中流局或与终局规则矛盾，约 0.03%）后重新编 pos。
估计量与论文里的数相同：
  合并账号内方差（window.Games.pooled_within）：至少 100 个半庄的账号，各账号离差平方和合并 ÷ 自由度（IND-1 的 16,837.9 与 10,459.8）；
  分块合并（c_axis.make_blocks + s2_pooled）：前 100 个半庄每 25 个一块、之后每 100 个一块，块内合并（IND-1b 的 10,536）。
真实终局成绩的原始账号内方差 = ŷ 的账号内方差 + 平均残余方差 E[Var(y | 牌谱)]（残余与牌谱里的一切无关，全方差公式）。
另在新格式对局（2019–2020，有真实终局成绩与完整修正项）上，与 v5_40 同一估计量并列：真实终局、完整修正、重建终局、旧格式做法修正。
输出 results/ms_final/jade_s2.csv。"""
import csv
import os

import numpy as np
import polars as pl

from riichiskill.ms.ind import c_axis as CA
from riichiskill.ms.ind import data as ID
from riichiskill.ms.ind import paths as IP
from riichiskill.ms.ind.window import Games

RUN = os.path.expanduser("~/riichiskill/ms/runs/final")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "ms_final")


def stats(df: pl.DataFrame, label: str, vf: np.ndarray | None = None) -> dict:
    G = Games(df)
    m = G.ok
    out = dict(set=label, accounts=G.n_acc, seats=len(G.y), seats_with_L=int(m.sum()),
               per_game_var_raw=float(G.y[m].var()), per_game_var_cor=float(G.c[m].var()))
    idx = np.flatnonzero(G.G >= 100)
    pw = G.pooled_within(idx)
    out.update(acc100=len(idx), within_raw_acc100=float(pw["sr2"]), within_cor_acc100=float(pw["sc2"]))
    bk = CA.make_blocks(G)
    out.update(blocks=int(bk["nb"]), within_cor_blocks=float(CA.s2_pooled(bk)))
    if vf is not None:
        r = float(vf[np.isin(G.aidx, idx)].mean())
        out.update(mean_resid_var_acc100=r, within_raw_true_acc100=float(pw["sr2"]) + r, mean_resid_var_all=float(vf.mean()))
    out["ratio_cor_to_raw_acc100"] = out["within_cor_acc100"] / out.get("within_raw_true_acc100", out["within_raw_acc100"])
    return out


def pooled_by_account(acc: np.ndarray, x: np.ndarray) -> float:
    ua, ai = np.unique(acc, return_inverse=True)
    n = np.bincount(ai).astype(np.float64)
    s = np.bincount(ai, weights=x)
    q = np.bincount(ai, weights=x * x)
    use = n >= 2
    ss = q - s ** 2 / np.maximum(n, 1)
    return float(ss[use].sum() / (n[use].sum() - use.sum()))


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    # 截断成绩：IND-1 原表（复现）
    old = ID.load_games("jade")
    rows.append(stats(old, "truncated score, IND-1 table (reproduction)"))
    # 重建的终局成绩
    seats, _ = ID.order_accounts(ID.read_seats("jade"))
    fr = pl.read_parquet(os.path.join(RUN, "jade_final_rows.parquet"),
                         columns=["game_id", "seat", "yf", "vf", "L_final", "ytr", "L_trunc_C", "channel", "ytrue", "LA"])
    j = seats.select(["game_id", "seat", "account_id", "date", "game_no"]).join(fr, on=["game_id", "seat"], how="left")
    n_all = j.height
    j = j.filter(pl.col("yf").is_not_null())
    j = j.sort(["account_id", "date", "game_no", "game_id", "seat"])
    j = j.filter(pl.len().over("account_id") >= ID.MIN_GAMES)
    j = j.with_columns(pl.int_range(pl.len()).over("account_id").cast(pl.Int32).alias("pos"), pl.len().over("account_id").cast(pl.Int32).alias("G"))
    print(f"IND-1 次序 {n_all:,} 行，有重建终局成绩的 {j.height:,} 行", flush=True)
    base = j.select([pl.col("account_id").alias("acc").cast(pl.Int32), "pos", "G", "seat",
                     pl.lit(None, dtype=pl.Float32).alias("tech"), pl.lit(-1, dtype=pl.Int8).alias("grp")])
    fin = base.with_columns(j["yf"].alias("y"), j["L_final"].alias("L"))
    rows.append(stats(fin, "reconstructed final score, unit-coefficient correction", vf=j["vf"].to_numpy()))
    tr = base.with_columns(j["ytr"].alias("y"), j["L_trunc_C"].alias("L"))
    rows.append(stats(tr, "truncated score on the same rows (coefficient-C correction)"))
    # 新格式对局：与 v5_40 同一估计量
    a = j.filter((pl.col("channel") == "A") & pl.col("ytrue").is_not_null() & pl.col("LA").is_not_null())
    acc = a["account_id"].to_numpy()
    d = dict(set="complete-log games 2019–2020 (v5_40 estimator)", seats=a.height, accounts=int(len(np.unique(acc))))
    for k, x in (("true_final", a["ytrue"]), ("true_final_minus_LA", a["ytrue"] - a["LA"]), ("recon_final", a["yf"]),
                 ("recon_final_minus_L_final", a["yf"] - a["L_final"]), ("truncated", a["ytr"]), ("truncated_minus_L_C", a["ytr"] - a["L_trunc_C"])):
        d["within_" + k] = pooled_by_account(acc, x.to_numpy().astype(np.float64))
    d["mean_resid_var"] = float(a["vf"].mean())
    d["within_recon_final_plus_resid"] = d["within_recon_final"] + d["mean_resid_var"]
    rows.append(d)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT, "jade_s2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
