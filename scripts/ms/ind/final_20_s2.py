# -*- coding: utf-8 -*-
"""IND-FINAL 第 2 步：玉之间三档账号内方差（每个半庄，终局成绩口径）在新表上重估，替换原来写死的截断口径常数
（w_paths.S2_JADE = 16,837 / 10,536 / 7,458；params_v4.json 里玉之间的 s²）。输出 ~/riichiskill/ms/runs/ind1/s2_jade_final.json，
w_paths.S2_JADE 与 w_tests.s2_params('jade') 从这个文件读；终局与截断之间不再需要换算。

三档与估计量（与 MS-FINAL 的 results/ms_final/jade_s2.csv 同一估计量）
  old  旧格式修正（ŷ − L_final）：IND-1 的块估计量（struct_fit.build_panel + s2_within：前 100 个半庄每 25 个一块、之后每 100 个一块，块内合并；
       折 f 的值取折 1−f 的账号估，同 v3_20_jade_forms.fit_form）；对照 c_axis.make_blocks + s2_pooled（jade_s2.csv 的 within_cor_blocks）。
  raw  原始成绩（真实终局成绩）：至少 100 个半庄的账号合并账号内方差（window.Games.pooled_within 的 sr2，用 ŷ）+ 这些账号全部半庄的 vf 平均
       （真实终局成绩 = ŷ + 残余，残余与牌谱里的一切无关，全方差公式；jade_s2.csv 的 within_raw_true_acc100）。
  full 完整信息修正（真实终局成绩 − 完整修正项）：新格式对局（2019–2020，fin 与 LA 都有的半庄）上按账号合并（≥ 2 个半庄的账号），
       即 jade_s2.csv 的 within_true_final_minus_LA（v5_40 同一估计量）。
另在“不截到 2024-08-19 的可重建全表”上用同一份代码重算一遍，与 results/ms_final/jade_s2.csv 的数逐项对照（证明估计量相同；两者的差只来自截断日期）。
输出：ind1/s2_jade_final.json、results/ind_final/s2_jade_final.csv、results/ind_final/s2_jade_check_vs_ms_final.csv。只含人群层面的数。
用法：v7_run.sh final_20_s2.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from riichiskill.ms.ind import c_axis as CA
from riichiskill.ms.ind import data as D
from riichiskill.ms.ind import struct_fit as SF
from riichiskill.ms.ind.window import Games

PROJ = Path(__file__).resolve().parents[3]
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
RUN1 = RUNS / "ind1"
OUT = PROJ / "results" / "ind_final"
sys.path.insert(0, str(PROJ / "scripts" / "final"))
import jade_final_s2 as JS  # noqa: E402（MS-FINAL 的 s² 脚本：stats、pooled_by_account；只用函数，不写它的输出）


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S ") + m, flush=True)


def old_tier(G: Games) -> dict:
    """IND-1 的块估计量：全部账号一个、折 0 与折 1 各一个（折 f 用折 1−f 的账号估，同 v3_20_jade_forms.fit_form）。"""
    Pn = SF.build_panel(G)
    out = {"all": float(SF.s2_within(Pn))}
    for f in (0, 1):
        tr = np.flatnonzero(Pn["fold"] == 1 - f)
        Pf = {k: (v[tr] if k in ("X", "cnt", "ss", "acc", "fold", "nb100") else v) for k, v in Pn.items()}
        out[str(f)] = float(SF.s2_within(Pf))
    out["n_acc_all"] = int(Pn["X"].shape[0])
    return out


def raw_tier(G: Games, vf: np.ndarray) -> dict:
    idx = np.flatnonzero(G.G >= 100)
    pw = G.pooled_within(idx)
    mv = float(vf[np.isin(G.aidx, idx)].mean())
    return dict(value=float(pw["sr2"]) + mv, within_yhat=float(pw["sr2"]), mean_vf=mv, accounts=int(len(idx)), mean_vf_all=float(vf.mean()))


def full_tier(acc_row: np.ndarray, fin: np.ndarray, LA: np.ndarray) -> dict:
    m = np.isfinite(fin) & np.isfinite(LA)
    x = (fin - LA)[m]
    return dict(value=JS.pooled_by_account(acc_row[m], x), rows=int(m.sum()), accounts=int(len(np.unique(acc_row[m]))))


def complete_log_stats(df: pl.DataFrame) -> dict:
    """新格式对局（2019–2020，fin 与 LA 都有的半庄）上同一估计量（v5_40：按账号合并，≥ 2 个半庄）的六种成绩的账号内方差（同 jade_final_s2.py 的“complete-log games”一行），
    论文 §7.9 里“旧格式修正的账号内方差是完整信息修正的 1.13 倍（10,526 对 9,334）”用到。"""
    m = df["fin"].is_not_null() & df["LA"].is_not_null() & df["fin"].is_finite() & df["LA"].is_finite()
    a = df.filter(m)
    acc = a["acc"].to_numpy().astype(np.int64)
    out = dict(seats=int(a.height), accounts=int(len(np.unique(acc))))
    for k, x in (("true_final", a["fin"]), ("true_final_minus_LA", a["fin"] - a["LA"]), ("recon_final", a["y"]), ("recon_final_minus_L_final", a["y"] - a["L"]),
                 ("truncated", a["y_trunc"]), ("truncated_minus_L_C", a["y_trunc"] - a["L_trunc"])):
        out["within_" + k] = JS.pooled_by_account(acc, x.to_numpy().astype(np.float64))
    out["mean_resid_var"] = float(a["vf"].mean())
    out["within_recon_final_plus_resid"] = out["within_recon_final"] + out["mean_resid_var"]
    return out


def full_ci(df: pl.DataFrame, B: int = 200, seed: int = 20261207) -> dict:
    """完整信息一档（fin − LA）的账号重抽样（泊松权重 B 次）95% 区间，及它与“旧格式修正（ŷ − L_final）在同一批半庄上”的比值 full ÷ old 的区间（IND-2 的 FULL_RATIO 的终局成绩版）。"""
    m = df["fin"].is_not_null() & df["LA"].is_not_null() & df["fin"].is_finite() & df["LA"].is_finite()
    a = df.filter(m)
    ua, ai = np.unique(a["acc"].to_numpy().astype(np.int64), return_inverse=True)
    n = np.bincount(ai).astype(np.float64)
    use = (n >= 2).astype(np.float64)
    W = np.random.default_rng(seed).poisson(1.0, size=(len(ua), B)).astype(np.float64)

    def ssn(x):
        s = np.bincount(ai, weights=x)
        q = np.bincount(ai, weights=x * x)
        ss = (q - s ** 2 / np.maximum(n, 1)) * use
        return ss, (n - 1) * use

    out = {}
    est = {}
    for key, x in (("full", (a["fin"] - a["LA"]).to_numpy().astype(np.float64)), ("old_on_complete", (a["y"] - a["L"]).to_numpy().astype(np.float64))):
        ss, dn = ssn(x)
        est[key] = (ss.sum() / dn.sum(), (ss @ W) / (dn @ W))
    for key in est:
        out[key] = dict(value=float(est[key][0]), ci95=[float(np.quantile(est[key][1], 0.025)), float(np.quantile(est[key][1], 0.975))])
    r = est["full"][1] / est["old_on_complete"][1]
    out["ratio_full_over_old"] = dict(value=float(est["full"][0] / est["old_on_complete"][0]), ci95=[float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))])
    out["bootstrap"] = dict(B=B, seed=seed, unit="账号（泊松权重）")
    return out


def uncut_table() -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """不截日期的可重建全表（同 scripts/final/jade_final_s2.py）：用来证明估计量与 MS-FINAL 相同。"""
    seats, _ = D.order_accounts(D.read_seats("jade"))
    fr = pl.read_parquet(RUNS / "final" / "jade_final_rows.parquet", columns=["game_id", "seat", "yf", "vf", "L_final", "ytr", "L_trunc_C", "channel", "ytrue", "LA"])
    j = seats.select(["game_id", "seat", "account_id", "date", "game_no"]).join(fr, on=["game_id", "seat"], how="left")
    j = j.filter(pl.col("yf").is_not_null())
    j = j.sort(["account_id", "date", "game_no", "game_id", "seat"])
    j = j.filter(pl.len().over("account_id") >= D.MIN_GAMES)
    j = j.with_columns(pl.int_range(pl.len()).over("account_id").cast(pl.Int32).alias("pos"), pl.len().over("account_id").cast(pl.Int32).alias("G"))
    base = j.select([pl.col("account_id").alias("acc").cast(pl.Int32), "pos", "G", "seat", pl.lit(None, dtype=pl.Float32).alias("tech"), pl.lit(-1, dtype=pl.Int8).alias("grp")])
    fin = base.with_columns(j["yf"].alias("y"), j["L_final"].alias("L"))
    a = j.filter((pl.col("channel") == "A") & pl.col("ytrue").is_not_null() & pl.col("LA").is_not_null())
    return fin, j["vf"].to_numpy(), a["account_id"].to_numpy(), a["ytrue"].to_numpy().astype(np.float64), a["LA"].to_numpy().astype(np.float64)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(RUN1 / "jade_games.parquet")
    log(f"新表 {df.height:,} 行，账号 {df['acc'].n_unique():,}，列 {df.columns}")
    G = Games(df)
    vf = df["vf"].to_numpy().astype(np.float64)
    acc_row = df["acc"].to_numpy().astype(np.int64)
    fin = df["fin"].to_numpy().astype(np.float64)
    LA = df["LA"].to_numpy().astype(np.float64)

    old = old_tier(G)
    raw = raw_tier(G, vf)
    full = full_tier(acc_row, fin, LA)
    compl = complete_log_stats(df)
    fci = full_ci(df)
    log(f"完整信息一档 95% 区间 {fci['full']['ci95'][0]:.1f}–{fci['full']['ci95'][1]:.1f}；旧格式修正（同一批半庄）{fci['old_on_complete']['value']:.1f}；full ÷ old = {fci['ratio_full_over_old']['value']:.4f} [{fci['ratio_full_over_old']['ci95'][0]:.4f}, {fci['ratio_full_over_old']['ci95'][1]:.4f}]")
    log("新格式对局（complete-log）：" + "，".join(f"{k} {v:,.2f}" if isinstance(v, float) else f"{k} {v:,}" for k, v in compl.items()))
    bk = CA.make_blocks(G)
    cross = dict(within_cor_blocks_c_axis=float(CA.s2_pooled(bk)), blocks=int(bk["nb"]))
    stats_new = JS.stats(df.select(["acc", "pos", "G", "seat", "y", "L", "tech", "grp"]), "final score, new table (cut at 2024-08-19)", vf=vf)
    df_t = df.select(["acc", "pos", "G", "seat", pl.col("y_trunc").alias("y"), pl.col("L_trunc").alias("L"), "tech", "grp"])
    stats_tr = JS.stats(df_t, "truncated score on the same rows (coefficient-C correction)")
    log(f"old（块估计量）：all {old['all']:.2f}，折 0 {old['0']:.2f}，折 1 {old['1']:.2f}；对照 c_axis {cross['within_cor_blocks_c_axis']:.2f}")
    log(f"raw：ŷ 合并账号内方差 {raw['within_yhat']:.2f} + vf 平均 {raw['mean_vf']:.2f} = {raw['value']:.2f}（账号 {raw['accounts']:,}）")
    log(f"full：fin − LA 合并账号内方差 {full['value']:.2f}（{full['rows']:,} 个半庄，{full['accounts']:,} 个账号）")

    res = dict(version="IND-FINAL s2", created=time.strftime("%Y-%m-%d %H:%M:%S"), scale="终局成绩（玉之间权重 +125/+60/−5/−195）；与截断成绩之间不换算",
               table=dict(rows=int(df.height), accounts=int(G.n_acc), cutoff="2024-08-19"),
               old=dict(all=old["all"], **{"0": old["0"], "1": old["1"]}, estimator="IND-1 块估计量（struct_fit.build_panel + s2_within），修正后成绩 ŷ − L_final；折 f 用折 1−f 的账号估", cross_check_c_axis=cross["within_cor_blocks_c_axis"]),
               raw=raw["value"], raw_detail=dict(within_yhat=raw["within_yhat"], mean_vf_acc100=raw["mean_vf"], accounts_ge100=raw["accounts"], mean_vf_all_rows=raw["mean_vf_all"],
                                                 estimator="至少 100 个半庄的账号：合并账号内方差（ŷ）+ 这些账号全部半庄的 vf 平均"),
               full=full["value"], full_detail=dict(rows=full["rows"], accounts=full["accounts"], estimator="新格式对局（fin 与 LA 都有的半庄）上按账号合并（≥ 2 个半庄），x = fin − LA"),
               complete_log_games=compl, full_bootstrap=fci,
               legacy_truncated_scale=dict(raw=16837.0, old_all=10536.06, full=7458.0, note="旧版写死的截断口径常数，仅作对照，不再被任何代码读取"))
    (RUN1 / "s2_jade_final.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"已写 {RUN1 / 's2_jade_final.json'}")

    # ----------------------------------------------------------------------------------------------------------------
    # 与 MS-FINAL 的 jade_s2.csv 对照：不截日期的全表上用同一份代码重算
    # ----------------------------------------------------------------------------------------------------------------
    fin_u, vf_u, acc_a, ytrue_a, LA_a = uncut_table()
    G_u = Games(fin_u)
    st_u = JS.stats(fin_u, "reconstructed final score, unit-coefficient correction", vf=vf_u)
    comp_u = JS.pooled_by_account(acc_a, ytrue_a - LA_a)
    with open(PROJ / "results" / "ms_final" / "jade_s2.csv", encoding="utf-8") as f:
        ms = list(csv.DictReader(f))
    ms_final = next(r for r in ms if r["set"].startswith("reconstructed final score"))
    ms_comp = next(r for r in ms if r["set"].startswith("complete-log games"))
    old_u = old_tier(G_u)
    rows = [
        ("raw：ŷ 合并账号内方差 + vf 平均（≥100 局账号）", "within_raw_true_acc100", st_u["within_raw_true_acc100"], float(ms_final["within_raw_true_acc100"]), raw["value"]),
        ("old：c_axis 块估计量（修正后）", "within_cor_blocks", st_u["within_cor_blocks"], float(ms_final["within_cor_blocks"]), cross["within_cor_blocks_c_axis"]),
        ("old：IND-1 块估计量 s2_within（修正后）", "(IND-1 params 同一估计量)", old_u["all"], float(ms_final["within_cor_blocks"]), old["all"]),
        ("old：合并账号内方差（≥100 局账号，修正后）", "within_cor_acc100", st_u["within_cor_acc100"], float(ms_final["within_cor_acc100"]), stats_new["within_cor_acc100"]),
        ("full：真实终局成绩 − 完整修正项（新格式对局）", "within_true_final_minus_LA", comp_u, float(ms_comp["within_true_final_minus_LA"]), full["value"]),
    ]
    with open(OUT / "s2_jade_check_vs_ms_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "ms_final_column", "uncut_table_same_code", "results_ms_final_jade_s2_csv", "abs_diff_uncut_vs_csv", "new_cut_table_value_used"])
        for q, col, vu, vm, vn in rows:
            w.writerow([q, col, round(vu, 4), round(vm, 4), round(abs(vu - vm), 4), round(vn, 4)])
    for q, col, vu, vm, vn in rows:
        log(f"  对照 {q}：不截日期全表 {vu:.4f}，jade_s2.csv {vm:.4f}，差 {abs(vu - vm):.4f}；截断日期的新表 {vn:.4f}")

    tiers = [
        ("raw", "原始成绩（真实终局成绩）", raw["value"], 17359.4653, 16837.0),
        ("old.all", "旧格式修正", old["all"], 10344.9892, 10536.06),
        ("old.fold0", "旧格式修正（折 0 用折 1 的账号估）", old["0"], None, 10538.96),
        ("old.fold1", "旧格式修正（折 1 用折 0 的账号估）", old["1"], None, 10533.16),
        ("full", "完整信息修正（真实终局成绩 − 完整修正项）", full["value"], 9333.7273, 7458.0),
    ]
    with open(OUT / "s2_jade_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tier", "meaning", "new_final_scale_cut_table", "ms_final_jade_s2_csv_uncut", "legacy_truncated_constant", "ratio_new_to_legacy"])
        for t, mn, v, m, lg in tiers:
            w.writerow([t, mn, round(v, 4), "" if m is None else m, lg, round(v / lg, 4)])
    stats_rows = [stats_new, stats_tr, st_u]
    keys = []
    for r in stats_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "s2_jade_stats_detail.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in stats_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    log(f"完成，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
