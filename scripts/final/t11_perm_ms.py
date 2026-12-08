# -*- coding: utf-8 -*-
"""T11-PERM 雀魂各行：论文表 11 的 王座之间 2026（封存）与 玉之间 2024-01 至 08-19（开发期复考）。

统计量：scripts/checks/ms_sealed_eval.py 的 _oof_r2_and_cluster_z（10 折按账号交叉拟合的线性回归，样本外 R² 与账号聚类 z，种子 20261205）。
数据构造原样搬自当时的脚本，不改动它们：
  王座之间 2026   ms_sealed_eval.stage_eval 的 throne 分支：_load_sealed_room_seats（封存期座位表 + A1_throne_2026 修正项）+ 2019–2024 年的账号历史
                  （PRec 技术分、ind1/throne_games.parquet 的原始与修正后均分、局数），历史至少 50 局；目标 = 封存期逐局修正项 luck。
  玉之间开发期复考 jade_clean_oot_exam.main 里收集“赛前不可预测检验行”的一段：历史 = 2023-12-31 以前（至少 50 局），目标 = 2024-01-01 至 08-19 逐局 L_final。
特征四列（历史原始均分、历史修正后均分、log 历史局数、历史技术分均分）每个账号一个向量。
先复现论文数字，再把账号的特征向量在账号之间打乱 N_DRAWS 次（主结果 exchange_all，y 与账号归属不动；另跑 rowshuffle 与 exchange_sizematched，见 t11_perm_lib.py；天凤专用的 ycopy_all 不跑），每次同一折划分种子重算。
封存期只读修正项导出表与目录库座位表，只输出汇总数；不读取任何昵称表。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_perm_lib as LIB  # noqa: E402

MS_ORIG = Path.home() / "riichiskill" / "ms"
FOLD_SEED = 20261205

# 当时的结果文件里的数（复现对照）：(R²_oos, z)
REF = {
    "ms_throne_2026": (-0.000144, -1.325, "results/sealed_ms/test1_unpredictability.csv throne"),
    "ms_jade_oot": (-3e-06, 0.337, "results/sealed_ms/jade_clean_oot_summary.json unpred"),
}

M = LIB.load_module("ms_sealed_eval_frozen", "scripts/checks/ms_sealed_eval.py")
M.PROG_FILE = LIB.PROG                      # 冻结脚本的 note() 写进本任务的进度文件，不写它原来的 ACC-4-MS.txt


def build_throne() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from riichiskill.ms.ind import p_syn as SY
    room = "throne"
    frozen_ctx = dict(b1_coef=json.loads((MS_ORIG / "runs" / "ms5" / "corrections" / "B1_coefficients.json").read_text(encoding="utf-8")))
    sdf, _ = M._load_sealed_room_seats(room, frozen_ctx)
    rec = SY.PRec(room, with_tech=True, drop_nan=True, tech_source="ext")
    hist_raw_df = pl.read_parquet(MS_ORIG / "runs" / "ind1" / f"{room}_games.parquet", columns=["acc", "y", "L"])
    hist_raw_agg = (hist_raw_df.filter(pl.col("L").is_not_null()).group_by("acc")
                    .agg([pl.len().alias("n_hist"), pl.col("y").mean().alias("hist_raw_mean"), (pl.col("y") - pl.col("L")).mean().alias("hist_cor_mean")]))
    hist_tech_mean = np.full(rec.n_acc, np.nan)
    for i in range(rec.n_acc):
        s0, s1 = int(rec.start[i]), int(rec.start[i] + rec.G[i])
        t_seg = rec.tech_row[s0:s1]
        ok_t = np.isfinite(t_seg)
        if ok_t.any():
            hist_tech_mean[i] = float(t_seg[ok_t].mean())
    hist_map_df = hist_raw_agg.join(pl.DataFrame({"acc": rec.acc_id.astype(np.int64), "hist_tech_mean": hist_tech_mean}), on="acc", how="inner")
    sdf_ret = (sdf.filter(pl.col("account_id") >= 0).join(hist_map_df.rename({"acc": "account_id"}), on="account_id", how="inner")
               .filter(pl.col("n_hist") >= 50))
    assert sdf_ret.height >= 2000
    X = np.column_stack([sdf_ret["hist_raw_mean"].to_numpy(), sdf_ret["hist_cor_mean"].to_numpy(),
                         np.log(sdf_ret["n_hist"].to_numpy().astype(np.float64)), np.nan_to_num(sdf_ret["hist_tech_mean"].to_numpy(), nan=0.0)])
    y = sdf_ret["luck"].to_numpy().astype(np.float64)
    a = sdf_ret["account_id"].to_numpy().astype(np.int64)
    return X, y, a


def build_jade_oot() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from riichiskill.ms.ind import p_syn as SY
    J = LIB.load_module("jade_clean_oot_frozen", "scripts/checks/jade_clean_oot_exam.py")
    cut_hist_end, cut_clean_end = J.CUT_HIST_END, J.CUT_CLEAN_END
    rec = SY.PRec("jade", with_tech=True, drop_nan=True, tech_source="ext")
    assert int(rec.date.max()) <= cut_clean_end, f"玉之间表未清洗至 2024-08-19！max={rec.date.max()}"
    jg = pl.read_parquet(MS_ORIG / "runs" / "ind1" / "jade_games.parquet", columns=["acc", "date", "y", "L", "vf"])
    y_raw_full = jg["y"].to_numpy().astype(np.float64)
    L_full = jg["L"].to_numpy().astype(np.float64)
    y_all = y_raw_full if rec.src is None else y_raw_full[rec.src]
    L_all = L_full if rec.src is None else L_full[rec.src]
    assert len(y_all) == rec.n_row
    c_all = y_all - L_all
    assert float(np.max(np.abs(c_all - rec.c))) < 1e-4, "y-L 与 rec.c 行未对齐！"
    unpred_X, unpred_L, unpred_a = [], [], []
    for hi in range(rec.n_acc):
        if rec.bad_acc[hi]:
            continue
        s0, s1 = int(rec.start[hi]), int(rec.start[hi] + rec.G[hi])
        d_seg = rec.date[s0:s1]
        n_h = int(np.searchsorted(d_seg, cut_hist_end, side="right"))
        k_t = (s1 - s0) - n_h
        if n_h < 50:
            continue
        if k_t > 0:
            sl_h = slice(s0, s0 + n_h)
            sl_t = slice(s0 + n_h, s1)
            th = rec.tech_row[sl_h]
            thm = float(np.nanmean(th)) if np.isfinite(th).any() else 0.0
            feat = np.array([float(y_all[sl_h].mean()), float(c_all[sl_h].mean()), math.log(n_h), thm])
            unpred_X.append(np.repeat(feat[None, :], k_t, axis=0))
            unpred_L.append(L_all[sl_t])
            unpred_a.append(np.full(k_t, hi, np.int64))
    return np.vstack(unpred_X), np.concatenate(unpred_L), np.concatenate(unpred_a)


CASES = {
    "ms_throne_2026": (4, "Throne 2026 (sealed)", build_throne),
    "ms_jade_oot": (5, "Jade Jan-Aug 2024 (development re-examination)", build_jade_oot),
}


def run_case(name: str) -> dict:
    row_id, label, builder = CASES[name]
    t0 = time.time()
    X, y, acc = builder()
    uacc, inv = np.unique(acc, return_inverse=True)
    first = np.unique(inv, return_index=True)[1]
    Xacc = X[first]
    assert np.array_equal(X, Xacc[inv]), "特征在账号内不是常数"
    sizes = np.bincount(inv)
    r2, z = M._oof_r2_and_cluster_z(X, y, acc, np.random.default_rng(FOLD_SEED))
    ref_r2, ref_z, ref_src = REF[name]
    reproduced = bool(round(r2, 6) == round(ref_r2, 6) and round(z, 3) == round(ref_z, 3))
    LIB.note(f"[{name}] 观测：座位 {len(y):,}，账号 {len(uacc):,}，R² {r2:.3e}，z {z:+.4f}；当时结果 R² {ref_r2:.3e}、z {ref_z:+.3f}；复现 {'是' if reproduced else '否'}（构造 {time.time() - t0:.1f} 秒）")
    res = dict(case=name, row_id=row_id, label=label, in_table11=True, seed=FOLD_SEED, n_feat=int(X.shape[1]),
               feats="historical raw mean, historical corrected mean, log(number of historical games), historical decision-score mean (>=50 historical games)",
               n_rows_all=int(len(y)), n_acc_all=int(len(uacc)), n_acc_valid=int(len(uacc)), n_acc_test=int(len(uacc)), n_seats=int(len(y)),
               obs_r2=float(r2), obs_z=float(z), ref_r2=ref_r2, ref_z=ref_z, ref_src=ref_src, reproduced=reproduced,
               games_per_acc=dict(median=float(np.median(sizes)), p99=float(np.quantile(sizes, 0.99)), max=int(sizes.max())), designs={})
    for di, design in enumerate(LIB.DESIGNS):
        if design == "ycopy_all":
            continue
        t1 = time.time()
        rng = np.random.default_rng([LIB.SEED_BASE, row_id, di])
        zs, r2s = [], []
        for _ in range(LIB.N_DRAWS):
            if design == "rowshuffle":
                r2k, zk = M._oof_r2_and_cluster_z(X, y[rng.permutation(len(y))], acc, np.random.default_rng(FOLD_SEED))
            else:
                donor = LIB.draw_donors(design, sizes, rng)
                r2k, zk = M._oof_r2_and_cluster_z(Xacc[donor][inv], y, acc, np.random.default_rng(FOLD_SEED))
            zs.append(zk)
            r2s.append(r2k)
        zs, r2s = np.array(zs), np.array(r2s)
        np.savez(LIB.RUN / f"{name}_{design}.npz", z=zs, r2=r2s)
        res["designs"][design] = dict(z=LIB.null_summary(zs), r2=LIB.null_summary(r2s), pos_z=LIB.position_of(res["obs_z"], zs),
                                      pos_r2=LIB.position_of(res["obs_r2"], r2s), cycled_row_share=0.0, n_draws=LIB.N_DRAWS)
        s_ = res["designs"][design]
        LIB.note(f"[{name}] {design}：{LIB.N_DRAWS} 次，z 零分布均值 {s_['z']['mean']:+.3f}，标准差 {s_['z']['sd']:.3f}，范围 {s_['z']['min']:+.2f}..{s_['z']['max']:+.2f}；"
                 f"观测 z 的分位 {s_['pos_z']['pctile']:.3f}，双侧 p {s_['pos_z']['p_two']:.3f}；R² 零均值 {s_['r2']['mean']:.2e}，观测 R² 分位 {s_['pos_r2']['pctile']:.3f}（{time.time() - t1:.0f} 秒）")
    (LIB.RUN / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑某一个案例名")
    args = ap.parse_args()
    LIB.selftest()
    LIB.RUN.mkdir(parents=True, exist_ok=True)
    names = [args.only] if args.only else list(CASES)
    for n in names:
        run_case(n)
    LIB.note(f"雀魂各行完成：{names}")


if __name__ == "__main__":
    main()
