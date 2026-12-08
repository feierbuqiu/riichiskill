# -*- coding: utf-8 -*-
"""T11-PERM 补充：表 11 的观测值本身随折划分种子的离散度。

表 11 每一行的 R² 与 z 只来自一次折划分（天凤：账号随机二分，种子 20261205 或 2026；雀魂：10 折按账号，种子 20261205）。
这里把种子换成 1..N_SEEDS，在真实数据上重算同一个统计量，看 z、R² 因划分不同而变多少；论文用的那一个种子落在这 N_SEEDS 个值的哪里。
只用真实数据、不打乱。输出 results/t11_perm/table11_split_seed_spread.csv。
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

N_SEEDS = 50
MAIN = ["th_dev_7dan", "th_2025_7dan", "th_2025_avgrank", "ms_throne_2026", "ms_jade_oot"]


def spread(case: str, row: int, fn, paper_z: float, paper_r2: float) -> dict:
    zs, r2s = [], []
    for s in range(1, N_SEEDS + 1):
        r2, z = fn(s)
        zs.append(z)
        r2s.append(r2)
    zs, r2s = np.array(zs), np.array(r2s)
    return dict(row=row, case=case, n_seeds=N_SEEDS, paper_seed_z=paper_z, paper_seed_r2=paper_r2,
                z_mean=float(zs.mean()), z_sd=float(zs.std(ddof=1)), z_min=float(zs.min()), z_max=float(zs.max()),
                paper_z_pctile_among_seeds=float((zs < paper_z).mean() + 0.5 * (zs == paper_z).mean()),
                r2_mean=float(r2s.mean()), r2_sd=float(r2s.std(ddof=1)), r2_min=float(r2s.min()), r2_max=float(r2s.max()),
                paper_r2_pctile_among_seeds=float((r2s < paper_r2).mean() + 0.5 * (r2s == paper_r2).mean()))


def main() -> None:
    LIB.RUN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for i, name in enumerate(MAIN, 1):
        if name.startswith("th_"):
            d = TH.CASES[name][2]()
            obs = predictability_test(d["L"], d["X"], d["valid"], d["off"], seed=d["seed"])
            rows.append(spread(name, i, lambda s, d=d: tuple(predictability_test(d["L"], d["X"], d["valid"], d["off"], seed=s)[k] for k in ("r2_oos", "z_improve")),
                               obs["z_improve"], obs["r2_oos"]))
        else:
            X, y, acc = MS.CASES[name][2]()
            r2, z = MS.M._oof_r2_and_cluster_z(X, y, acc, np.random.default_rng(MS.FOLD_SEED))
            rows.append(spread(name, i, lambda s, X=X, y=y, acc=acc: MS.M._oof_r2_and_cluster_z(X, y, acc, np.random.default_rng(s)), z, r2))
        r = rows[-1]
        LIB.note(f"[{name}] 折划分种子 1..{N_SEEDS}：z 均值 {r['z_mean']:+.3f}，标准差 {r['z_sd']:.3f}，范围 {r['z_min']:+.2f}..{r['z_max']:+.2f}；论文用的种子的 z {r['paper_seed_z']:+.3f} 在其中的分位 {r['paper_z_pctile_among_seeds']:.2f}；"
                 f"R² 均值 {r['r2_mean']:.2e}，标准差 {r['r2_sd']:.1e}（{time.time() - t0:.0f} 秒）")
    LIB.write_csv(LIB.OUT / "table11_split_seed_spread.csv", rows)
    LIB.note(f"折划分种子离散度完成 → {LIB.OUT / 'table11_split_seed_spread.csv'}")


if __name__ == "__main__":
    main()
