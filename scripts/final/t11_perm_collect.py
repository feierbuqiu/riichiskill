# -*- coding: utf-8 -*-
"""T11-PERM 汇总：把 t11_perm_th.py、t11_perm_ms.py 写在 ~/riichiskill/ms/runs/t11_perm/ 的各行结果合成 results/t11_perm/ 下的表。

  table11_permutation.csv          论文表 11 的五行，每行一条：观测 R² 与 z、复现与否、主零分布（exchange_all）的各数与观测值的位置、交叉核对（rowshuffle）。
  table11_permutation_designs.csv  每行 × 每种打乱方式一条（exchange_all、rowshuffle、exchange_sizematched、天凤另有 ycopy_all），含用途说明。
  table11_permutation_draws.csv    全部抽样：行、打乱方式、第几次、z、R²（可重画零分布）。
  table11_permutation_extra.csv    表 11 之外的五个同类统计量（天凤开发期平均顺位、2021–2022 年两个口径、2025 年按方案特征的事前复核两个口径），有结果时才写。
只有汇总数；每行账号数都不少于 20；没有账号编号或昵称。

主表各列：obs_r2、obs_z 是用当时的函数与数据复现的观测值（reproduced = 与当时结果文件里的数在其印出的位数上相同）；paper_r2、paper_z 是论文表 11 印的数。
null_z_*、null_r2_*：N_DRAWS 次打乱后 z、R² 的均值、标准差（n−1）、2.5% 与 97.5% 分位、最小、最大。
obs_z_pctile：零分布里小于观测值的比例（相等的算一半）；obs_z_sd_position = (观测值 − 零分布均值) ÷ 零分布标准差；
p_z_two_sided = min(1, 2 × min(P下, P上))，P下 = (1 + #{零 ≤ 观测}) ÷ (N+1)，P上 = (1 + #{零 ≥ 观测}) ÷ (N+1)；R² 同样（p_r2_two_sided）。
null_frac_absz_ge_2、null_frac_absz_ge_2_5：零分布里 |z| ≥ 2、≥ 2.5 的比例（论文事前登记的通过线是 |z| < 2.5）。
xcheck_*：交叉核对（rowshuffle）的同类数。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_perm_lib as LIB  # noqa: E402

MAIN_ORDER = ["th_dev_7dan", "th_2025_7dan", "th_2025_avgrank", "ms_throne_2026", "ms_jade_oot"]
EXTRA_ORDER = ["th_dev_avgrank", "th_dev2122_7dan", "th_dev2122_avgrank", "th_2025_exante_7dan", "th_2025_exante_avgrank"]

# 论文表 11 里印的数（R² 取一位有效数字或两位，z 取两位小数）
PAPER = {
    "th_dev_7dan": ("5e-06", "+1.04"),
    "th_2025_7dan": ("-4.2e-05", "-1.77"),
    "th_2025_avgrank": ("-7.1e-05", "-2.38"),
    "ms_throne_2026": ("-1.44e-04", "-1.33"),
    "ms_jade_oot": ("-3e-06", "+0.34"),
}

STAT = {
    "th": "holdout_improvement_z: accounts split 50/50 at random, least squares on the training half, z of the summed squared-error improvement over the training mean on the test half, clustered by account (riichiskill.account.checks.predictability_test)",
    "ms": "oof10_cluster_z: 10-fold cross-fitted linear regression by account, z of the summed (prediction - mean) x (correction - mean) products clustered by account (ms_sealed_eval._oof_r2_and_cluster_z)",
}
METHOD = {
    "th": "exchange_all: feature rows (valid rows only) exchanged between accounts by random permutation; donor longer than the account: cut, shorter: cycled; y, validity mask, train/test split and seed unchanged",
    "ms": "exchange_all: the 4-feature account vector exchanged between accounts by random permutation; y, account membership and fold seed unchanged",
}
ROLE = {
    "exchange_all": "main null distribution",
    "rowshuffle": "cross-check: corrections shuffled at random over all (Tenhou: all valid) seats, features unchanged; all account-level structure of the corrections is destroyed",
    "exchange_sizematched": "sensitivity, not a null distribution: as exchange_all but only among accounts of similar number of games (strata of 20); the number of games is itself a consequence of luck, so matching on it keeps the games-correction association and shifts z upward",
    "ycopy_all": "not used as a null distribution (Tenhou only, second option of the task sheet): each account's correction sequence is moved to another account and cycled/cut to length; about 60% of the seats are repeated copies, R2 spread is inflated by 1-2 orders of magnitude",
}


def load(name: str) -> dict | None:
    p = LIB.RUN / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main_row(res: dict, idx: int) -> dict:
    kind = "th" if res["case"].startswith("th_") else "ms"
    d = res["designs"]["exchange_all"]
    x = res["designs"].get("rowshuffle")
    pr, pz = PAPER.get(res["case"], ("", ""))
    row = dict(row=idx, case=res["case"], data=res["label"], statistic=STAT[kind].split(":")[0], features=res["feats"],
               n_accounts_in_z=res["n_acc_test"], n_accounts_with_data=res["n_acc_valid"], n_seats=res["n_seats"], fold_seed=res["seed"],
               paper_r2=pr, paper_z=pz, obs_r2=res["obs_r2"], obs_z=res["obs_z"], reproduced=res["reproduced"],
               n_draws=d["n_draws"], main_design="exchange_all", shuffle_method=METHOD[kind])
    for k in ("mean", "sd", "q025", "q975", "min", "max"):
        row[f"null_z_{k}"] = d["z"][k]
    zn = np.load(LIB.RUN / f"{res['case']}_exchange_all.npz")["z"]
    row.update(obs_z_pctile=d["pos_z"]["pctile"], obs_z_sd_position=d["pos_z"]["std_pos"], p_z_two_sided=d["pos_z"]["p_two"],
               null_frac_absz_ge_2=float((np.abs(zn) >= 2.0).mean()), null_frac_absz_ge_2_5=float((np.abs(zn) >= 2.5).mean()))
    for k in ("mean", "sd", "q025", "q975", "min", "max"):
        row[f"null_r2_{k}"] = d["r2"][k]
    row.update(obs_r2_pctile=d["pos_r2"]["pctile"], obs_r2_sd_position=d["pos_r2"]["std_pos"], p_r2_two_sided=d["pos_r2"]["p_two"])
    if x is not None:
        row.update(xcheck_design="rowshuffle", xcheck_z_mean=x["z"]["mean"], xcheck_z_sd=x["z"]["sd"], xcheck_obs_z_pctile=x["pos_z"]["pctile"],
                   xcheck_p_z_two_sided=x["pos_z"]["p_two"], xcheck_r2_mean=x["r2"]["mean"], xcheck_obs_r2_pctile=x["pos_r2"]["pctile"],
                   xcheck_p_r2_two_sided=x["pos_r2"]["p_two"])
    return row


def main() -> None:
    LIB.OUT.mkdir(parents=True, exist_ok=True)
    main_rows, design_rows, draw_rows, extra_rows = [], [], [], []
    for i, name in enumerate(MAIN_ORDER, 1):
        res = load(name)
        if res is None:
            LIB.note(f"汇总：缺少 {name}，跳过")
            continue
        assert res["n_acc_test"] >= 20, name
        main_rows.append(main_row(res, i))
        for design, s in res["designs"].items():
            row = dict(row=i, case=name, design=design, role=ROLE[design], obs_z=res["obs_z"], obs_r2=res["obs_r2"], n_draws=s["n_draws"])
            for k in ("mean", "sd", "q025", "q975", "min", "max"):
                row[f"null_z_{k}"] = s["z"][k]
            row.update(obs_z_pctile=s["pos_z"]["pctile"], p_z_two_sided=s["pos_z"]["p_two"])
            for k in ("mean", "sd", "q025", "q975", "min", "max"):
                row[f"null_r2_{k}"] = s["r2"][k]
            row.update(obs_r2_pctile=s["pos_r2"]["pctile"], p_r2_two_sided=s["pos_r2"]["p_two"], cycled_row_share=s["cycled_row_share"])
            design_rows.append(row)
            z = np.load(LIB.RUN / f"{name}_{design}.npz")
            for k in range(len(z["z"])):
                draw_rows.append(dict(row=i, case=name, design=design, draw=k + 1, z=float(z["z"][k]), r2=float(z["r2"][k])))
    for j, name in enumerate(EXTRA_ORDER, 1):
        res = load(name)
        if res is not None:
            extra_rows.append(main_row(res, 100 + j))
    LIB.write_csv(LIB.OUT / "table11_permutation.csv", main_rows)
    LIB.write_csv(LIB.OUT / "table11_permutation_designs.csv", design_rows)
    LIB.write_csv(LIB.OUT / "table11_permutation_draws.csv", draw_rows)
    if extra_rows:
        LIB.write_csv(LIB.OUT / "table11_permutation_extra.csv", extra_rows)
    LIB.note(f"汇总完成：主表 {len(main_rows)} 行，打乱方式表 {len(design_rows)} 行，抽样 {len(draw_rows)} 行，表外 {len(extra_rows)} 行 → {LIB.OUT}")


if __name__ == "__main__":
    main()
