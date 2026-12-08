# -*- coding: utf-8 -*-
"""IND-FINAL 交回的补充核对：论文 §7.12 的“后一半减前一半”在新旧两次运行里为什么不同（尤其 N = 100：旧 +1.93，新 +0.67）。

audit_1207_lag.py 每个截断点只随机抽 2,500 个账号（np.random.default_rng(N).choice(符合条件的账号序号, 2500)），账号表换了以后符合条件的账号序号数组变了，
同一个种子抽到的是另一批账号。这里把“口径”与“抽样”分开：
  (1) 新表、抽样 2,500（审计脚本的抽法）：应与 audit_1207_lag_jade_final.txt 一致；
  (2) 新表、全部符合条件的账号（审计脚本的条件：打满 N + K 个半庄、不是 bad_acc、前 N 个都有扩展技术分），修正后成绩 = ŷ − L_final；
  (3) 同一批账号、同样的半庄，用截断口径的修正后成绩 y_trunc − L_trunc（新表里保留的旧列）；
  (4) 旧表（备份，截断口径、旧账号集合）、全部打满 N + K 个半庄的账号；
  (5) 新表、全部打满 N + K 个半庄的账号（没有技术分条件），分别用终局口径与截断口径 —— 与 (4) 同条件，可直接比较。
“后一半减前一半”只用前 N 个半庄里账号的前 N//2 个与后 N − N//2 个的平均之差（修正后成绩），全是数组运算，不调用评价函数。
输出：results/ind_final/lag_decomposition_final.csv
用法：final_run.sh scripts/ms/ind/final_96_lag_decomp.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import polars as pl

from riichiskill.ms.ind import p_syn as SY

PROJ = Path(__file__).resolve().parents[3]
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
K = 25
MAXA = 2500
CUTS = (100, 195, 390)


def half_diff(c: np.ndarray, start: np.ndarray, ids: np.ndarray, N: int) -> tuple[float, float, int, float, float]:
    """返回 (后一半 − 前一半 的均值, 标准误, 账号数, 前一半均值, 后一半均值)；c 按账号连续排好，start[a] = 账号 a 的第一个半庄。"""
    idx = start[ids][:, None] + np.arange(N)[None, :]
    X = c[idx]
    f = np.nanmean(X[:, : N // 2], axis=1)
    s = np.nanmean(X[:, N // 2:], axis=1)
    d = s - f
    ok = np.isfinite(d)
    d = d[ok]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), int(len(d)), float(f[ok].mean()), float(s[ok].mean())


def starts_from_acc(acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
    G = np.r_[start[1:], len(acc)] - start
    return start, G


def main() -> None:
    rec = SY.PRec("jade", tech_source="ext")
    tab = pl.read_parquet(RUNS / "ind1" / "jade_games.parquet", columns=["acc", "y_trunc", "L_trunc"])
    assert tab.height == rec.n_row, (tab.height, rec.n_row)
    assert np.array_equal(tab["acc"].to_numpy().astype(np.int64)[rec.start], rec.acc_id)
    c_trunc = (tab["y_trunc"].to_numpy().astype(np.float64) - tab["L_trunc"].to_numpy().astype(np.float64))
    bk = sorted(RUNS.glob("backup_pre_final_*"))[0]
    old = pl.read_parquet(bk / "ind1" / "jade_games.parquet", columns=["acc", "y", "L"])
    o_acc = old["acc"].to_numpy().astype(np.int64)
    o_c = old["y"].to_numpy().astype(np.float64) - old["L"].to_numpy().astype(np.float64)
    keep = ~np.isnan(old["L"].to_numpy())
    o_acc, o_c = o_acc[keep], o_c[keep]
    o_start, o_G = starts_from_acc(o_acc)

    rows = []

    def put(N, label, r):
        rows.append(dict(N=N, version=label, accounts=r[2], second_minus_first=round(r[0], 3), se=round(r[1], 3), first_half=round(r[3], 3), second_half=round(r[4], 3)))
        print(f"N={N:>3}  {label:58s} 账号 {r[2]:>6,}  前一半 {r[3]:+.2f}  后一半 {r[4]:+.2f}  后减前 {r[0]:+.2f}（标准误 {r[1]:.2f}）", flush=True)

    for N in CUTS:
        ids_all = rec.ids_ge(N + K)
        ids_aud = ids_all[(~rec.bad_acc[ids_all]) & (rec.cnt_tech[ids_all] >= N)]
        ids_smp = np.random.default_rng(N).choice(ids_aud, MAXA, replace=False) if len(ids_aud) > MAXA else ids_aud
        put(N, "(1) 新表 终局口径，审计脚本的抽样 2,500（复现 audit 输出）", half_diff(rec.c, rec.start, ids_smp, N))
        put(N, "(2) 新表 终局口径 ŷ − L_final，全部符合审计条件的账号", half_diff(rec.c, rec.start, ids_aud, N))
        put(N, "(3) 同一批账号 同样的半庄 截断口径 y_trunc − L_trunc", half_diff(c_trunc, rec.start, ids_aud, N))
        ids_n = np.flatnonzero(rec.G >= N + K)
        o_ids = np.flatnonzero(o_G >= N + K)
        put(N, "(4) 旧表（备份）截断口径，全部打满 N+K 个半庄的账号", half_diff(o_c, o_start, o_ids, N))
        put(N, "(5a) 新表 截断口径 y_trunc − L_trunc，全部打满 N+K 个半庄的账号", half_diff(c_trunc, rec.start, ids_n, N))
        put(N, "(5b) 新表 终局口径 ŷ − L_final，全部打满 N+K 个半庄的账号", half_diff(rec.c, rec.start, ids_n, N))
        print()
    out = PROJ / "results" / "ind_final" / "lag_decomposition_final.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"写出 {out}")


if __name__ == "__main__":
    sys.exit(main())
