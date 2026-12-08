# -*- coding: utf-8 -*-
"""IND-FINAL 第 1 步：玉之间账号半庄表改用重建的终局成绩（MS-FINAL），并同步切片全部对齐数组。

输入
  备份里的现行干净表与对齐数组（~/riichiskill/ms/runs/backup_pre_final_<时间>/ind1、ind4；截到 2024-08-19、7,124,378 行）；
  目录库座位表（只读，2019–2024）；~/riichiskill/ms/runs/final/jade_final_rows.parquet（yf、vf、L_final、ytr、L_trunc_C、channel、ytrue、LA、yymmdd）；
  DEC-5 的扩展技术分整表 techscore_jade_ext_all.parquet 与目录库对局表的 n_kyoku（只读，仅用来独立复核对齐；DEC-5 的打法计数表 style_jade.npz 已在收尾时删除）。
做法（总控 2026-12-07 的补充）
  1. 用 IND-1 的规则（data.read_seats + data.order_accounts）排出 v1 次序，再取 date ≤ 19954 且账号至少 21 个半庄，得到“干净次序”（含每行的 game_id、game_no），
     与现行干净表逐行核对（acc、pos、G、seat、date、pre_rank、pre_pts 全等）。
  2. 按（game_id, seat）接上 jade_final_rows：y = yf，L = L_final，另存 vf（最后一局残余方差）、y_trunc、L_trunc（现行表的截断成绩与系数 C 的修正项）；
     fin、LA、tech、grp、pre_rank、pre_pts 不变。没有重建值的行去掉；去掉之后不足 21 个半庄的账号整个去掉；重编 pos 与 G。
  3. 同一个布尔掩码（对干净次序）切片 style_jade_{NUM,DEN}.npy 与 ext/jade_{tech,grp}_ext.npy。
  4. 零错位检查：新表与现行干净表按掩码取出的列逐列全等；DEN 第 0 列（小局数）逐行等于目录库对局表的 n_kyoku（滞后 ±1 的对照约为随机水平）；
     扩展技术分与评分网络组按（game_id, seat）重新对 DEC-5 扩展整表，逐行与切片结果全等（NaN 视为相等）；y_trunc 与 jade_final_rows 的 ytr、L_trunc 与 L_trunc_C 逐行相同；新格式行的 fin、LA 与 ytrue、LA 逐行相同。
  5. 全部检查通过才把暂存目录里的文件换到原路径（ind1/jade_games.parquet、ind4/style_jade_{NUM,DEN}.npy、ind4/ext/jade_{tech,grp}_ext.npy、ind4/ext/status.json、ind4/style_jade_meta.json），
     再重算 ind4/consts_jade.npz（只用打法计数）。旧文件在备份里。
只输出人群层面的计数；不写账号层面的数；不碰 2025、2026 年。用法：v7_run.sh final_10_build_table.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

import riichiskill.ms.skill  # noqa: F401  必须先于 DEC-5 模块（设好 numba 缓存目录）
from riichiskill.ms.ind import data as D  # noqa: E402

CUTOFF_DATE = 19954          # 2024-08-19
MIN_GAMES = D.MIN_GAMES      # 21
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
FINAL_ROWS = RUNS / "final" / "jade_final_rows.parquet"
DEC5_EXT = RUNS / "dec5" / "ext" / "techscore_jade_ext_all.parquet"
STAGE = RUNS / "ind1" / "final_stage"
PROJ = Path(__file__).resolve().parents[3]
OUT_RES = PROJ / "results" / "ind_final"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def find_backup() -> Path:
    bks = sorted(p for p in RUNS.glob("backup_pre_final_*") if (p / "DONE.txt").exists())
    if not bks:
        raise RuntimeError("找不到带 DONE.txt 的 backup_pre_final_*；先跑 final_00_backup.sh")
    return bks[0]


def eq_nan(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def account_layout(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
    ng = np.r_[start[1:], len(acc)] - start
    aidx = np.repeat(np.arange(len(start)), ng)
    pos = (np.arange(len(acc)) - np.repeat(start, ng)).astype(np.int32)
    return start, ng, aidx, pos


def main() -> None:
    t0 = time.time()
    BK = find_backup()
    log(f"备份目录 {BK.name}")
    rep: dict = dict(backup=BK.name, created=time.strftime("%Y-%m-%d %H:%M:%S"))

    # ---------------------------------------------------------------------------------------------------------
    # 1. 干净次序 + 与现行干净表逐行核对
    # ---------------------------------------------------------------------------------------------------------
    old = pl.read_parquet(BK / "ind1" / "jade_games.parquet")
    n_old = old.height
    log(f"现行干净表（备份）：{n_old:,} 行，账号 {old['acc'].n_unique():,}，列 {old.columns}")
    seats = D.read_seats("jade")
    s, cnt = D.order_accounts(seats)
    del seats
    rep["v1"] = dict(rows_all=cnt["rows_all"], rows_valid=cnt["rows_valid"], rows_kept=cnt["rows_kept"], accounts=cnt["accounts"])
    log(f"v1 次序：座位记录 {cnt['rows_all']:,}，账号/名次/点数齐全 {cnt['rows_valid']:,}，≥{MIN_GAMES} 局账号 {cnt['accounts']:,}（{cnt['rows_kept']:,} 行）")
    s = s.with_columns(pl.col("date").to_physical().cast(pl.Int32).alias("date_i"))
    c = s.filter(pl.col("date_i") <= CUTOFF_DATE)
    c = c.filter(pl.len().over("account_id") >= MIN_GAMES)
    start_c, ng_c, aidx_c, pos_c = account_layout(c["account_id"].to_numpy().astype(np.int64))
    c = c.with_columns(pl.Series("pos", pos_c), pl.Series("G", np.repeat(ng_c, ng_c).astype(np.int32)))
    del s
    chk1 = {}
    chk1["rows_equal"] = bool(c.height == n_old)
    if chk1["rows_equal"]:
        for nm_c, nm_o in (("account_id", "acc"), ("pos", "pos"), ("G", "G"), ("seat", "seat"), ("date_i", "date"), ("pre_rank", "pre_rank"), ("pre_pts", "pre_pts")):
            chk1[nm_o] = bool(np.array_equal(c[nm_c].to_numpy().astype(np.int64), old[nm_o].to_numpy().astype(np.int64)))
    chk1["all_equal"] = bool(chk1["rows_equal"] and all(v for k, v in chk1.items() if k != "rows_equal"))
    rep["clean_order_vs_current"] = chk1
    log(f"干净次序 {c.height:,} 行，账号 {len(ng_c):,}；与现行干净表逐行核对：{chk1}")
    if not chk1["all_equal"]:
        raise RuntimeError("重建的干净次序与现行干净表不一致，停止")
    acc_old = old["acc"].to_numpy().astype(np.int64)
    aidx_old = aidx_c            # 同一次序

    # ---------------------------------------------------------------------------------------------------------
    # 2. 接 jade_final_rows
    # ---------------------------------------------------------------------------------------------------------
    fr = pl.read_parquet(FINAL_ROWS, columns=["game_id", "seat", "yf", "vf", "L_final", "ytr", "L_trunc_C", "channel", "ytrue", "LA", "yymmdd"])
    fr = fr.with_columns(pl.col("seat").cast(pl.Int8))
    rep["final_rows"] = dict(rows=fr.height, dup_keys=int(fr.height - fr.select(["game_id", "seat"]).unique().height))
    log(f"jade_final_rows：{fr.height:,} 行，（game_id, seat）重复 {rep['final_rows']['dup_keys']}")
    if rep["final_rows"]["dup_keys"] != 0:
        raise RuntimeError("jade_final_rows 的（game_id, seat）有重复")
    left = c.select(["game_id", "seat", "game_no", "account_id", "date_i"]).with_row_index("_r")
    j = left.join(fr, on=["game_id", "seat"], how="left").sort("_r")
    if not np.array_equal(j["_r"].to_numpy(), np.arange(n_old)):
        raise RuntimeError("接 jade_final_rows 后行次序变了")
    has = j["yf"].is_not_null().to_numpy()
    yf = j["yf"].to_numpy().astype(np.float64)
    vf = j["vf"].to_numpy().astype(np.float64)
    Lf = j["L_final"].to_numpy().astype(np.float64)
    ytr = j["ytr"].to_numpy().astype(np.float64)
    Lt_C = j["L_trunc_C"].to_numpy().astype(np.float64)
    chanA = (j["channel"] == "A").fill_null(False).to_numpy()
    chanB = (j["channel"] == "B").fill_null(False).to_numpy()
    ytrue = j["ytrue"].to_numpy().astype(np.float64)
    LA_fr = j["LA"].to_numpy().astype(np.float64)
    yymmdd = j["yymmdd"].fill_null(0).to_numpy().astype(np.int64)
    n_has = int(has.sum())
    log(f"干净次序里有重建值的行 {n_has:,}（没有 {n_old - n_has:,} 行，占 {(n_old - n_has) / n_old:.4%}）")
    if not (np.isfinite(yf[has]).all() and np.isfinite(vf[has]).all() and np.isfinite(Lf[has]).all()):
        raise RuntimeError("有重建值的行里 yf、vf、L_final 有空值")

    # 与现行表的核对（有重建值的行）
    y_old = old["y"].to_numpy().astype(np.float64)
    L_old = old["L"].to_numpy().astype(np.float64)
    fin_old = old["fin"].to_numpy().astype(np.float64)
    LA_old = old["LA"].to_numpy().astype(np.float64)
    chk2 = {}
    chk2["ytr_vs_old_y_max_abs"] = float(np.abs(ytr[has] - y_old[has]).max())
    both = has & np.isfinite(L_old)
    chk2["Ltrunc_vs_old_L_max_abs"] = float(np.abs(Lt_C[both] - L_old[both]).max())
    chk2["rows_old_L_nan_with_final"] = int((has & ~np.isfinite(L_old)).sum())
    chk2["rows_old_L_nan_total"] = int((~np.isfinite(L_old)).sum())
    ya = has & np.isfinite(ytrue) & np.isfinite(fin_old)
    chk2["A_rows_fin_vs_ytrue"] = int(ya.sum())
    chk2["A_fin_vs_ytrue_max_abs"] = float(np.abs(fin_old[ya] - ytrue[ya]).max()) if ya.any() else 0.0
    la = has & np.isfinite(LA_fr) & np.isfinite(LA_old)
    chk2["A_rows_LA"] = int(la.sum())
    chk2["A_LA_max_abs"] = float(np.abs(LA_old[la] - LA_fr[la]).max()) if la.any() else 0.0
    chk2["A_fin_rows_old_total"] = int(np.isfinite(fin_old).sum())
    chk2["A_fin_rows_with_final"] = int((has & np.isfinite(fin_old)).sum())
    chk2["channel_A_rows"] = int((has & chanA).sum())
    chk2["channel_B_rows"] = int((has & chanB).sum())
    # 日期（yymmdd）与表的日期是否同一天
    dd = pl.Series("d", c["date_i"].to_numpy()).cast(pl.Date)
    yy = ((dd.dt.year().cast(pl.Int32) - 2000) * 10000 + dd.dt.month().cast(pl.Int32) * 100 + dd.dt.day().cast(pl.Int32)).to_numpy().astype(np.int64)
    chk2["yymmdd_mismatch"] = int((yy[has] != yymmdd[has]).sum())
    rep["join_checks"] = chk2
    log(f"与现行表核对：{chk2}")
    tol_ok = chk2["ytr_vs_old_y_max_abs"] < 1e-3 and chk2["Ltrunc_vs_old_L_max_abs"] < 1e-3 and chk2["A_fin_vs_ytrue_max_abs"] < 1e-3 and chk2["A_LA_max_abs"] < 1e-3 and chk2["yymmdd_mismatch"] == 0
    if not tol_ok:
        raise RuntimeError(f"与 jade_final_rows 的核对没过：{chk2}")

    # 去掉没有重建值的行；去掉之后不足 21 个半庄的账号整个去掉
    cnt_acc = np.bincount(aidx_old[has], minlength=len(ng_c))
    keep = has & (cnt_acc[aidx_old] >= MIN_GAMES)
    idx = np.flatnonzero(keep)
    n_new = len(idx)
    acc_new = acc_old[idx]
    start_n, ng_n, aidx_n, pos_n = account_layout(acc_new)
    rep["new_table"] = dict(rows=int(n_new), accounts=int(len(ng_n)), rows_dropped_no_final=int(n_old - n_has), rows_dropped_short_accounts=int(n_has - n_new),
                            accounts_dropped=int(len(ng_c) - len(ng_n)), old_rows=int(n_old), old_accounts=int(len(ng_c)))
    log(f"新表：{n_new:,} 行，账号 {len(ng_n):,}（现行 {n_old:,} 行 / {len(ng_c):,} 账号；没有重建值去掉 {n_old - n_has:,} 行；之后不足 {MIN_GAMES} 局的账号去掉 {len(ng_c) - len(ng_n)} 个共 {n_has - n_new} 行）")

    cols = {}
    cols["acc"] = pl.Series("acc", acc_new.astype(np.int32))
    cols["pos"] = pl.Series("pos", pos_n)
    cols["G"] = pl.Series("G", np.repeat(ng_n, ng_n).astype(np.int32))
    cols["seat"] = old["seat"].gather(idx)
    cols["date"] = old["date"].gather(idx)
    cols["y"] = pl.Series("y", yf[idx].astype(np.float32))
    cols["L"] = pl.Series("L", Lf[idx].astype(np.float32))
    cols["tech"] = old["tech"].gather(idx)
    cols["grp"] = old["grp"].gather(idx)
    cols["fin"] = old["fin"].gather(idx)
    cols["LA"] = old["LA"].gather(idx)
    cols["pre_rank"] = old["pre_rank"].gather(idx)
    cols["pre_pts"] = old["pre_pts"].gather(idx)
    cols["vf"] = pl.Series("vf", vf[idx].astype(np.float32))
    cols["y_trunc"] = old["y"].gather(idx).alias("y_trunc")
    cols["L_trunc"] = old["L"].gather(idx).alias("L_trunc")
    new = pl.DataFrame(list(cols.values()))
    for nm in ("acc", "pos", "G", "seat", "date", "y", "L", "tech", "grp", "fin", "LA", "pre_rank", "pre_pts"):
        if new.schema[nm] != old.schema[nm]:
            new = new.with_columns(pl.col(nm).cast(old.schema[nm]))
    # 新表自身的检查
    dn = new["date"].to_numpy().astype(np.int64)
    chk3 = dict(date_max=int(dn.max()), date_max_ok=bool(dn.max() <= CUTOFF_DATE), min_games_ok=bool(ng_n.min() >= MIN_GAMES),
                y_nan=int(new["y"].is_null().sum() + np.isnan(new["y"].to_numpy()).sum()), L_nan=int(np.isnan(new["L"].to_numpy()).sum()), vf_nan=int(np.isnan(new["vf"].to_numpy()).sum()),
                date_nondecreasing_within_acc=bool(((np.diff(dn) >= 0) | (np.diff(acc_new) != 0)).all()),
                y_mean=float(new["y"].to_numpy().astype(np.float64).mean()), mean_vf=float(vf[idx].mean()),
                var_y=float(new["y"].to_numpy().astype(np.float64).var()), var_y_minus_L=float((new["y"].to_numpy().astype(np.float64) - new["L"].to_numpy().astype(np.float64)).var()))
    rep["new_table_checks"] = chk3
    log(f"新表检查：{chk3}")
    if not (chk3["date_max_ok"] and chk3["min_games_ok"] and chk3["y_nan"] == 0 and chk3["L_nan"] == 0 and chk3["vf_nan"] == 0 and chk3["date_nondecreasing_within_acc"]):
        raise RuntimeError("新表自身检查没过")
    # 与现行表按掩码逐列全等的列
    chk4 = {nm: eq_nan(new[nm].to_numpy().astype(np.float64), old[nm].to_numpy().astype(np.float64)[idx]) for nm in ("acc", "seat", "date", "tech", "grp", "fin", "LA", "pre_rank", "pre_pts")}
    chk4["y_trunc_eq"] = eq_nan(new["y_trunc"].to_numpy(), old["y"].to_numpy()[idx])
    chk4["L_trunc_eq"] = eq_nan(new["L_trunc"].to_numpy(), old["L"].to_numpy()[idx])
    rep["columns_vs_current_by_mask"] = chk4
    log(f"新表列与现行表按掩码取出的列逐列全等：{chk4}")
    if not all(chk4.values()):
        raise RuntimeError("新表列与现行表不一致")

    # ---------------------------------------------------------------------------------------------------------
    # 3. 对齐数组：同一个掩码切片
    # ---------------------------------------------------------------------------------------------------------
    te_old = np.load(BK / "ind4" / "ext" / "jade_tech_ext.npy", mmap_mode="r")
    ge_old = np.load(BK / "ind4" / "ext" / "jade_grp_ext.npy", mmap_mode="r")
    num_old = np.load(BK / "ind4" / "style_jade_NUM.npy", mmap_mode="r")
    den_old = np.load(BK / "ind4" / "style_jade_DEN.npy", mmap_mode="r")
    for nm, arr in (("tech_ext", te_old), ("grp_ext", ge_old), ("NUM", num_old), ("DEN", den_old)):
        if len(arr) != n_old:
            raise RuntimeError(f"{nm} 行数 {len(arr)} 与现行干净表 {n_old} 不同")
    te_new = np.array(te_old[idx])
    ge_new = np.array(ge_old[idx])
    num_new = np.ascontiguousarray(num_old[idx])
    den_new = np.ascontiguousarray(den_old[idx])
    log(f"对齐数组已按掩码切片：tech_ext {te_new.shape}，grp_ext {ge_new.shape}，NUM {num_new.shape}，DEN {den_new.shape}")

    # 3a. 独立复核：NUM、DEN。DEC-5 的计数表（style_jade.npz）在 2026-12-07 收尾时已删，无法再按键重新对一遍；
    #     改用目录库对局表的 n_kyoku（每个对局的小局数，与计数无关的独立来源）：DEN 第 0 列（副露率的分母）就是该座位这个对局的小局数，
    #     逐行与目录库的 n_kyoku 比较，并与错开一行（滞后 ±1）的比较对照；NUM ≤ DEN 逐行成立。
    gm = pl.concat([pl.read_parquet(D.P.CATALOG / "games" / f"jade-{y}.parquet", columns=["game_id", "n_kyoku"]) for y in D.P.YEARS])
    nk = c.select(["game_id"]).with_row_index("_r").join(gm, on="game_id", how="left").sort("_r")["n_kyoku"].fill_null(-1).to_numpy().astype(np.int64)
    del gm
    chk5 = {}
    for nm, den_a, nk_a in (("current_clean", np.asarray(den_old[:, 0]).astype(np.int64), nk), ("new", den_new[:, 0].astype(np.int64), nk[idx])):
        chk5[f"{nm}_den0_equals_catalog_n_kyoku"] = float((den_a == nk_a).mean())
        chk5[f"{nm}_den0_lag_plus1_equals"] = float((den_a[1:] == nk_a[:-1]).mean())
        chk5[f"{nm}_den0_lag_minus1_equals"] = float((den_a[:-1] == nk_a[1:]).mean())
    chk5["new_num_le_den_all_cols_share"] = float((num_new <= den_new).all(axis=1).mean())
    chk5["den0_all_positive_new"] = bool((den_new[:, 0] > 0).all())
    rep["style_alignment"] = chk5
    log(f"NUM/DEN 独立复核（对目录库 n_kyoku）：{chk5}")
    if not (chk5["new_den0_equals_catalog_n_kyoku"] > 0.99 and chk5["new_den0_lag_plus1_equals"] < 0.6 and chk5["new_den0_lag_minus1_equals"] < 0.6):
        raise RuntimeError("NUM/DEN 与目录库 n_kyoku 的逐行核对没过")

    # 3b. 独立复核：扩展技术分与评分网络组按（game_id, seat）对 DEC-5 扩展整表
    ext = pl.read_parquet(DEC5_EXT, columns=["game_id", "seat", "grp", "tech_J"]).with_columns(pl.col("seat").cast(pl.Int8))
    chk6 = {"ext_rows": int(ext.height), "ext_dup_keys": int(ext.height - ext.select(["game_id", "seat"]).unique().height)}
    le = c.select(["game_id", "seat"]).with_row_index("_r").join(ext, on=["game_id", "seat"], how="left").sort("_r")
    al = le["tech_J"].to_numpy().astype(np.float32)
    ag = le["grp"].fill_null(-1).to_numpy().astype(np.int8)
    chk6["current_clean_tech_ext_equal_rederived"] = eq_nan(np.asarray(te_old), al)
    chk6["current_clean_grp_ext_equal_rederived"] = eq_nan(np.asarray(ge_old), ag)
    chk6["new_tech_ext_equal_rederived"] = eq_nan(te_new, al[idx])
    chk6["new_grp_ext_equal_rederived"] = eq_nan(ge_new, ag[idx])
    # 原覆盖：表里原有的技术分与扩展表同一行相同
    tt = new["tech"].to_numpy().astype(np.float64)
    gg = new["grp"].to_numpy().astype(np.int64)
    ht = np.isfinite(tt)
    chk6["orig_tech_rows"] = int(ht.sum())
    chk6["orig_tech_vs_ext_max_abs"] = float(np.abs(tt[ht] - te_new[ht].astype(np.float64)).max()) if ht.any() else 0.0
    both_g = (gg >= 0) & (ge_new >= 0)
    chk6["orig_grp_vs_ext_equal"] = bool((gg[both_g] == ge_new[both_g]).all())
    chk6["ext_rows_with_tech_new"] = int(np.isfinite(te_new).sum())
    rep["tech_ext_alignment"] = chk6
    del ext, le
    log(f"扩展技术分独立复核：{chk6}")
    if not (chk6["current_clean_tech_ext_equal_rederived"] and chk6["current_clean_grp_ext_equal_rederived"] and chk6["new_tech_ext_equal_rederived"] and chk6["new_grp_ext_equal_rederived"]
            and chk6["orig_tech_vs_ext_max_abs"] < 1e-4 and chk6["orig_grp_vs_ext_equal"]):
        raise RuntimeError("扩展技术分对齐复核没过")

    # ---------------------------------------------------------------------------------------------------------
    # 4. 暂存 → 通过全部检查后换到原路径
    # ---------------------------------------------------------------------------------------------------------
    STAGE.mkdir(parents=True, exist_ok=True)
    new.write_parquet(STAGE / "jade_games.parquet", compression="zstd")
    np.save(STAGE / "jade_tech_ext.npy", te_new)
    np.save(STAGE / "jade_grp_ext.npy", ge_new)
    np.save(STAGE / "style_jade_NUM.npy", num_new)
    np.save(STAGE / "style_jade_DEN.npy", den_new)
    st_js = json.loads((BK / "ind4" / "ext" / "status.json").read_text(encoding="utf-8"))
    st_js["jade"].update(clean_cutoff_date="2024-08-19", ind1_rows=int(n_new), ext_rows_clean=int(np.isfinite(te_new).sum()), final_score_table=True,
                         final_rows_dropped=int(n_old - n_new))
    (STAGE / "ext_status.json").write_text(json.dumps(st_js, ensure_ascii=False, indent=2), encoding="utf-8")
    meta_s = json.loads((BK / "ind4" / "style_jade_meta.json").read_text(encoding="utf-8"))
    meta_s.update(rows=int(n_new), accounts=int(len(ng_n)), clean_cutoff_date="2024-08-19", final_score_table=True)
    (STAGE / "style_jade_meta.json").write_text(json.dumps(meta_s, ensure_ascii=False, indent=2), encoding="utf-8")
    rep["elapsed_before_install_s"] = round(time.time() - t0, 1)
    (STAGE / "build_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    log("暂存完成，开始换到原路径")
    moves = [(STAGE / "jade_games.parquet", RUNS / "ind1" / "jade_games.parquet"),
             (STAGE / "jade_tech_ext.npy", RUNS / "ind4" / "ext" / "jade_tech_ext.npy"),
             (STAGE / "jade_grp_ext.npy", RUNS / "ind4" / "ext" / "jade_grp_ext.npy"),
             (STAGE / "style_jade_NUM.npy", RUNS / "ind4" / "style_jade_NUM.npy"),
             (STAGE / "style_jade_DEN.npy", RUNS / "ind4" / "style_jade_DEN.npy"),
             (STAGE / "ext_status.json", RUNS / "ind4" / "ext" / "status.json"),
             (STAGE / "style_jade_meta.json", RUNS / "ind4" / "style_jade_meta.json")]
    for src, dst in moves:
        os.replace(src, dst)
        log(f"  已换入 {dst.relative_to(RUNS)}")

    # ---------------------------------------------------------------------------------------------------------
    # 5. 人群常数（只用打法计数）
    # ---------------------------------------------------------------------------------------------------------
    from riichiskill.ms.ind import p_data as PD
    cst = PD.build_consts("jade", log=lambda m: log("  [consts] " + m))
    rep["consts"] = dict(n_acc_median=float(np.median(cst.n_acc)), k_median=float(np.median(cst.k)), k_min=float(np.nanmin(cst.k)), k_max=float(np.nanmax(cst.k)))
    OUT_RES.mkdir(parents=True, exist_ok=True)
    rep["elapsed_s"] = round(time.time() - t0, 1)
    (OUT_RES / "table_build_checks.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (STAGE / "build_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成：新表 {n_new:,} 行 / {len(ng_n):,} 账号；用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
