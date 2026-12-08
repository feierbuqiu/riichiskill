# -*- coding: utf-8 -*-
"""T11-PERM 补充：特征与修正项互相独立的合成数据上，表 11 两类统计量的零分布。用来说明零分布为什么不以 0 为中心、标准差为什么不是 1。

  (a) 天凤型统计量 predictability_test（账号随机二分，训练半最小二乘，测试半的改进 z）：
      账号局数取天凤 2025 封存期与 2023–2024 开发期的真实账号局数，特征 p 列、修正项都是互相独立的标准正态，有效行 = 账号内第 20 行起，折划分种子与原脚本相同；
      与解析中心 −sqrt(p · n_te / n_tr) / 2 和 R² 的解析中心 −p / n_tr 对照。
      解析推导：模型比训练均值多拟合 p 个系数，测试半的平方误差平均多出 p·σ²·n_te/n_tr；改进量的账号聚类标准误约 2σ²·sqrt(p·n_te/n_tr)，两者之比为 −sqrt(p·n_te/n_tr)/2。
  (b) 交叉拟合统计量 ms_sealed_eval._oof_r2_and_cluster_z（10 折按账号交叉拟合，账号聚类 z）：
      账号局数取王座之间 2026 封存期与玉之间开发期复考的真实账号局数，4 列账号层特征与修正项互相独立的标准正态。
只输出汇总；结果 results/t11_perm/synthetic_null_check.csv。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_perm_lib as LIB  # noqa: E402
import t11_perm_ms as MS  # noqa: E402
import t11_perm_th as TH  # noqa: E402

from riichiskill.account.checks import predictability_test  # noqa: E402

N_REP = 200


def synth_th(name: str, off: np.ndarray, seed: int, p: int, rng: np.random.Generator) -> dict:
    sizes = np.diff(off)
    n_acc = len(sizes)
    acc_of_row = np.repeat(np.arange(n_acc), sizes)
    j = np.arange(int(off[-1])) - off[:-1][acc_of_row]
    valid = j >= 20
    zs, r2s, ntr, nte = [], [], 0, 0
    for _ in range(N_REP):
        X = rng.normal(size=(len(acc_of_row), p))
        y = rng.normal(size=len(acc_of_row))
        pr = predictability_test(y, X, valid, off, seed=seed)
        zs.append(pr["z_improve"])
        r2s.append(pr["r2_oos"])
        ntr, nte = pr["n_train_rows"], pr["n_test_rows"]
    zs, r2s = np.array(zs), np.array(r2s)
    return dict(statistic="holdout_improvement_z", sizes_from=name, n_features=p, n_accounts=n_acc, n_seats=int(valid.sum()), n_rep=N_REP,
                z_mean=float(zs.mean()), z_sd=float(zs.std(ddof=1)), z_analytic_center=float(-np.sqrt(p * nte / ntr) / 2.0),
                r2_mean=float(r2s.mean()), r2_sd=float(r2s.std(ddof=1)), r2_analytic_center=float(-p / ntr),
                frac_absz_ge_2=float((np.abs(zs) >= 2).mean()), frac_absz_ge_2_5=float((np.abs(zs) >= 2.5).mean()))


def synth_ms(name: str, acc: np.ndarray, n_rep: int, rng: np.random.Generator) -> dict:
    uacc, inv = np.unique(acc, return_inverse=True)
    sizes = np.bincount(inv)
    zs, r2s = [], []
    for _ in range(n_rep):
        X = rng.normal(size=(len(uacc), 4))[inv]
        y = rng.normal(size=len(acc))
        r2, z = MS.M._oof_r2_and_cluster_z(X, y, acc, np.random.default_rng(MS.FOLD_SEED))
        zs.append(z)
        r2s.append(r2)
    zs, r2s = np.array(zs), np.array(r2s)
    return dict(statistic="oof10_cluster_z", sizes_from=name, n_features=4, n_accounts=int(len(uacc)), n_seats=int(len(acc)), n_rep=n_rep,
                z_mean=float(zs.mean()), z_sd=float(zs.std(ddof=1)), z_analytic_center="", r2_mean=float(r2s.mean()), r2_sd=float(r2s.std(ddof=1)), r2_analytic_center="",
                frac_absz_ge_2=float((np.abs(zs) >= 2).mean()), frac_absz_ge_2_5=float((np.abs(zs) >= 2.5).mean()))


def main() -> None:
    LIB.RUN.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    d25 = TH.build_sealed("7dan_pt")
    rows.append(synth_th("Tenhou 2025 account sizes", d25["off"], 2026, 4, np.random.default_rng([LIB.SEED_BASE, 901])))
    ddev = TH.build_dev((2023, 2024), "L5_main", "7dan_pt")
    rows.append(synth_th("Tenhou 2023-2024 account sizes", ddev["off"], 20261205, 5, np.random.default_rng([LIB.SEED_BASE, 902])))
    LIB.note(f"合成核对 天凤型完成（{time.time() - t0:.0f} 秒）：" + "；".join(f"{r['sizes_from']} z 均值 {r['z_mean']:+.3f}（解析 {r['z_analytic_center']:+.3f}），SD {r['z_sd']:.3f}，R² 均值 {r['r2_mean']:.2e}（解析 {r['r2_analytic_center']:.2e}）" for r in rows))
    X, y, acc_t = MS.build_throne()
    rows.append(synth_ms("Throne 2026 account sizes", acc_t, N_REP, np.random.default_rng([LIB.SEED_BASE, 903])))
    del X, y
    X, y, acc_j = MS.build_jade_oot()
    rows.append(synth_ms("Jade Jan-Aug 2024 account sizes", acc_j, 100, np.random.default_rng([LIB.SEED_BASE, 904])))
    LIB.note("合成核对 交叉拟合型完成：" + "；".join(f"{r['sizes_from']} z 均值 {r['z_mean']:+.3f}，SD {r['z_sd']:.3f}，|z|≥2 占 {r['frac_absz_ge_2']:.3f}" for r in rows[2:]))
    LIB.write_csv(LIB.OUT / "synthetic_null_check.csv", rows)
    LIB.note(f"合成核对完成（{time.time() - t0:.0f} 秒）→ {LIB.OUT / 'synthetic_null_check.csv'}")


if __name__ == "__main__":
    main()
