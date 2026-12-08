# -*- coding: utf-8 -*-
"""外部审阅（2026-12-07）后的复核：王座之间 2026 封存数据的牌局层检验一，起家项按开发期的做法减去四座均值后重算。

这是开封以后的复核，不是新的盲测。输入都在 WSL：
  ~/riichiskill/ms/sealed_2025_2026/ms4/corrections/A1_throne_2026.parquet   冻结脚本当时写出的逐（对局，座位）修正表
  ~/riichiskill/ms/sealed_2025_2026/catalog/seats/throne-2026.parquet       终局点数与名次
  ~/riichiskill/ms/sealed_2025_2026/ms4/gtab/games_throne-2026.npz          旧规则（整局判定）给出的庄家第一摸时期
计算与冻结脚本 scripts/checks/ms_sealed_eval.py 第 676–716 行、第 821–835 行逐句相同，只多两种变体：
  frozen        原样重算（应当复现 results/sealed_ms/test1_luck_metrics.csv 的王座一行）
  centred       起家项的素点部分减去本局四个座位的平均（与开发期 export.start_pts 相同）
  centred_era   再去掉旧规则误判为“指定牌”的对局（2026 年全部是真实摸牌时期；这些对局的修正需要重放缓存才能重算，这里只看去掉它们的影响）
另报两个折的起家常数（漏减的部分），用来说明误差对每个座次是否相同。
输出 results/sealed_ms/recheck_20261207_test1_throne.csv：只有汇总，没有任何账号或对局编号。"""
import math
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SEALED = Path.home() / "riichiskill" / "ms" / "sealed_2025_2026"
W = np.array([135.0, 65.0, -5.0, -240.0])
CATS = ("start", "deal", "ind", "draw", "ura")


def metrics(name, j, luck_cols):
    pts = j["final_pts"].to_numpy().astype(np.float64)
    rnk = j["final_rank"].to_numpy().astype(np.int64)
    y_raw = np.ceil((pts - 25000.0) / 1000.0 - 1e-9) + W[rnk - 1]
    cat_mat = np.column_stack([j[c].to_numpy() for c in luck_cols])
    luck = cat_mat.sum(1)
    max_corr = 0.0
    for i in range(len(CATS)):
        for k in range(i + 1, len(CATS)):
            if cat_mat[:, i].std() > 1e-9 and cat_mat[:, k].std() > 1e-9:
                max_corr = max(max_corr, abs(float(np.corrcoef(cat_mat[:, i], cat_mat[:, k])[0, 1])))
    cat_z = {c: float(cat_mat[:, i].mean() / max(cat_mat[:, i].std(ddof=1) / math.sqrt(len(cat_mat)), 1e-12)) for i, c in enumerate(CATS)}
    vr = float(np.var(y_raw - luck, ddof=1) / np.var(y_raw, ddof=1))
    luck_z = float(luck.mean() / max(luck.std(ddof=1) / math.sqrt(len(luck)), 1e-12))
    max_z = max(abs(v) for v in cat_z.values())
    return dict(variant=name, n_games=j.height // 4, n_seats=j.height,
                var_raw=round(float(np.var(y_raw, ddof=1)), 1), var_cor=round(float(np.var(y_raw - luck, ddof=1)), 1),
                var_ratio=round(vr, 4), luck_mean=round(float(luck.mean()), 4), luck_mean_z=round(luck_z, 3),
                max_abs_cat_z=round(max_z, 3), max_cat_corr=round(max_corr, 5),
                cat_z_detail=", ".join(f"{c}:{cat_z[c]:+.2f}" for c in CATS),
                pass_vr=(0.49 <= vr <= 0.56), pass_zero=(abs(luck_z) < 3.0 and max_z < 3.0), pass_ortho=(max_corr < 0.01))


def main():
    seats = pl.read_parquet(SEALED / "catalog" / "seats" / "throne-2026.parquet", columns=["game_id", "seat", "final_pts"]) \
        .with_columns(pl.col("seat").cast(pl.Int8))
    ca = pl.read_parquet(SEALED / "ms4" / "corrections" / "A1_throne_2026.parquet").with_columns(pl.col("seat").cast(pl.Int8))
    exprs = [(sum(pl.col(f"{c}_r{k}").cast(pl.Float64) * float(W[k - 1]) for k in (1, 2, 3, 4)) + pl.col(f"{c}_pts").cast(pl.Float64)).alias(f"L_{c}")
             for c in CATS]
    ca2 = ca.select(["game_id", "seat", "final_rank", pl.col("start_pts").cast(pl.Float64).alias("start_pts")] + exprs)
    j = seats.join(ca2, on=["game_id", "seat"], how="inner").drop_nulls(["final_rank", "final_pts"]).sort(["game_id", "seat"])
    # 每局四个座位的起家素点平均 = 漏减的常数
    j = j.with_columns(pl.col("start_pts").mean().over("game_id").alias("start_pts_gmean"))
    j = j.with_columns((pl.col("L_start") - pl.col("start_pts_gmean")).alias("L_start_c"))
    rows = [metrics("frozen", j, [f"L_{c}" for c in CATS]),
            metrics("centred", j, ["L_start_c"] + [f"L_{c}" for c in CATS[1:]])]
    gt = np.load(SEALED / "ms4" / "gtab" / "games_throne-2026.npz")
    gid = np.char.decode(gt["game_id"].astype("S48"), "ascii")
    era_tab = pl.DataFrame({"game_id": gid, "era_old": gt["era"].astype(np.int8), "fold": gt["fold"].astype(np.int8)})
    j = j.join(era_tab, on="game_id", how="left")
    n_mis = int(j.filter(pl.col("era_old") == 0).height // 4)
    r = metrics("centred_era", j.filter(pl.col("era_old") != 0), ["L_start_c"] + [f"L_{c}" for c in CATS[1:]])
    r["note"] = f"去掉旧规则误判为指定牌的 {n_mis} 局"
    rows.append(r)
    # 两个折的漏减常数（每局四座平均，按折取平均与极差）
    g = j.group_by("game_id").agg(pl.col("start_pts_gmean").first(), pl.col("fold").first())
    for f in (0, 1):
        v = g.filter(pl.col("fold") == f)["start_pts_gmean"].to_numpy()
        rows.append(dict(variant=f"offset_fold{f}", n_games=len(v), luck_mean=round(float(v.mean()), 6),
                         note=f"本折漏减的常数；本折内最小 {v.min():.6f}、最大 {v.max():.6f}"))
    out = ROOT / "results" / "sealed_ms" / "recheck_20261207_test1_throne.csv"
    pl.DataFrame(rows, infer_schema_length=None).write_csv(out)
    print(pl.read_csv(out))


if __name__ == "__main__":
    main()
