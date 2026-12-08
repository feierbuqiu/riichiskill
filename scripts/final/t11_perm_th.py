# -*- coding: utf-8 -*-
"""T11-PERM 天凤各行：论文表 11 的 天凤 2023–2024（开发期）、天凤 2025 七段配分（封存）、天凤 2025 平均顺位（封存）。

统计量：riichiskill.account.checks.predictability_test（账号随机二分，训练半最小二乘，测试半的样本外 R² 与账号聚类“改进 z”）。
数据构造原样搬自当时的脚本，不改动它们：
  开发期  scripts/acc/run_acc123.py            load_period((2023, 2024), "L5_main")、_extract_csr、pregame_features + rate 列；种子 20261205
  封存期  scripts/checks/th_sealed_eval.py       stage4_eval 里 L5_sealed_2025 + catalog_sealed 座位表的拼接、_extract_csr、pregame_features（无 rate 列）；种子 2026
先复现论文数字，再把赛前特征与修正项的配对在账号之间打乱 N_DRAWS 次（四种打乱方式见 t11_perm_lib.py，主结果是 exchange_all：有效行上的特征行整体换给另一个账号），
每次用同一折划分种子与同一算法重算 R² 与 z。
只输出汇总数；不读取任何昵称表。结果 JSON 与零分布原始抽样放在 ~/riichiskill/ms/runs/t11_perm/。
用法：t11_perm_th.py [--extras]    --extras 另跑论文表 11 之外的五个同类统计量（开发期平均顺位、2021–2022 年两个口径、2025 年按方案特征的事前复核两个口径）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_perm_lib as LIB  # noqa: E402

from riichiskill.account.checks import pregame_features, predictability_test  # noqa: E402

DATA_ROOT = Path.home() / "riichiskill"

# 当时的结果文件里的数（复现对照）：(R²_oos, z)
REF = {
    "th_dev_7dan": (5e-06, 1.04, "results/acc/acc2_unpredictability_and_thm6.csv 2023_2024_L5 / 7dan_pt"),
    "th_2025_7dan": (-4.2e-05, -1.774, "results/sealed_th/test1_unpredictability.csv 7dan_pt"),
    "th_2025_avgrank": (-7.1e-05, -2.383, "results/sealed_th/test1_unpredictability.csv avg_rank"),
    "th_dev_avgrank": (3e-06, 0.519, "results/acc/acc2_unpredictability_and_thm6.csv 2023_2024_L5 / avg_rank"),
    "th_dev2122_7dan": (-2e-05, -2.099, "results/acc/acc2_unpredictability_and_thm6.csv 2021_2022_L4F / 7dan_pt"),
    "th_dev2122_avgrank": (-9e-06, -1.138, "results/acc/acc2_unpredictability_and_thm6.csv 2021_2022_L4F / avg_rank"),
    "th_2025_exante_7dan": (-3.85e-05, -1.568, "results/sealed_th/recheck_20261207_unpred.csv 7dan_pt"),
    "th_2025_exante_avgrank": (-6.86e-05, -2.46, "results/sealed_th/recheck_20261207_unpred.csv avg_rank"),
}

_FROZEN: dict = {}


def frozen_acc():
    if "acc" not in _FROZEN:
        _FROZEN["acc"] = LIB.load_module("acc123_frozen", "scripts/acc/run_acc123.py")
    return _FROZEN["acc"]


def frozen_th():
    if "th" not in _FROZEN:
        _FROZEN["th"] = LIB.load_module("th_sealed_eval_frozen", "scripts/checks/th_sealed_eval.py")
    return _FROZEN["th"]


def build_dev(years: tuple[int, ...], prefix: str, mkey: str) -> dict:
    """run_acc123.run_acc2 里 pregame_predictability 一段的输入。"""
    A = frozen_acc()
    key = (years, prefix)
    if key not in _FROZEN:
        _FROZEN[key] = A.load_period(years, prefix)
    mcn, w, _ = A.METRICS[mkey]
    u, off, y, L, c, dan, rate, _ = A._extract_csr(_FROZEN[key], w)
    X4, valid = pregame_features(y, c, dan, off, n_min=20)
    X = np.column_stack([X4, rate])
    return dict(L=L, X=X, valid=valid, off=off, seed=20261205, n_feat=X.shape[1], n_min=20,
                feats="earlier corrected mean, earlier raw mean, number of earlier games, dan, rating (>=20 earlier games)")


def build_sealed(mkey: str) -> dict:
    """th_sealed_eval.stage4_eval 里 Test 1C 一段的输入（2025 年封存期，只用 2025 年自己的赛前信息）。"""
    T = frozen_th()
    if "df25" not in _FROZEN:
        dc25 = pl.read_parquet(T.LUCK_DIR / "L5_sealed_2025.parquet")
        ds25 = pl.read_parquet(DATA_ROOT / "catalog_sealed" / "seats" / "2025.parquet", columns=["game_id", "date", "seat", "account_id", "dan", "rate"])
        j25 = dc25.join(ds25, on=["game_id", "seat"], how="inner")
        assert j25.height == dc25.height, f"2025 座位对齐行数不符：{j25.height} vs {dc25.height}"
        r_exprs = [sum(pl.col(f"{c}_r{r}") for c in T.CATS).alias(f"L_r{r}") for r in range(1, 5)]
        _FROZEN["df25"] = j25.sort(["account_id", "date", "game_id"]).select(["account_id", "date", "game_id", "final_rank", "dan", "rate"] + r_exprs)
    mcn, w, _ = T.METRICS[mkey]
    u, off, y, L, c, dan, rate, _ = T._extract_csr(_FROZEN["df25"], w)
    X, valid = pregame_features(y, c, dan, off, n_min=20)
    return dict(L=L, X=X, valid=valid, off=off, seed=2026, n_feat=X.shape[1], n_min=20,
                feats="earlier corrected mean, earlier raw mean, number of earlier games, dan (all from 2025 only, >=20 earlier games, no rating)")


def build_exante(mkey: str) -> dict:
    """recheck_20261207_tenhou_exante.py 里“赛前不可预测：按方案的特征”一段的输入（2025 年封存期；特征 = 2023–2024 年历史 + 2025 年每局赛前段位与 R 值）。"""
    E = LIB.load_module("tenhou_exante_frozen", "scripts/checks/recheck_20261207_tenhou_exante.py")
    from riichiskill.account.basic import segment_moments
    if "exante" not in _FROZEN:
        _FROZEN["exante"] = E.load()
    df2324, df25 = _FROZEN["exante"]
    w = E.METRICS[mkey][1]
    u1, off1, y1, L1, c1, _, _ = E.extract_csr(df2324, w)
    u2, off2, y2, L2, c2, dan2, rate2 = E.extract_csr(df25, w)
    n1, my1, ssy1 = segment_moments(y1, off1)
    _, mc1, ssc1 = segment_moments(c1, off1)
    n25 = np.diff(off2)
    hist = pl.DataFrame({"account_id": u1, "h_n": n1.astype(np.float64), "h_raw": my1, "h_cor": mc1})
    acc = pl.DataFrame({"account_id": np.repeat(u2, n25)}).join(hist, on="account_id", how="left")
    has = acc["h_n"].is_not_null().to_numpy()
    X = np.column_stack([acc["h_raw"].fill_null(0.0).to_numpy(), acc["h_cor"].fill_null(0.0).to_numpy(),
                         acc["h_n"].fill_null(0.0).to_numpy(), has.astype(np.float64), dan2, rate2])
    valid = np.isfinite(X).all(axis=1)
    assert valid.all(), "事前复核的有效行不是全部行"
    return dict(L=L2, X=X, valid=valid, off=off2, seed=2026, n_feat=X.shape[1], n_min=0,
                feats="2023-2024 raw mean, corrected mean, number of games, any-history flag; 2025 pre-game dan and rating of each game (plan features)")


CASES = {
    # 名字: (行号, 标签, 构造函数, 是否论文表 11 的行)
    "th_dev_7dan": (1, "Tenhou 2023-2024 (development), 7-dan points", lambda: build_dev((2023, 2024), "L5_main", "7dan_pt"), True),
    "th_2025_7dan": (2, "Tenhou 2025 (sealed), 7-dan points", lambda: build_sealed("7dan_pt"), True),
    "th_2025_avgrank": (3, "Tenhou 2025 (sealed), average rank", lambda: build_sealed("avg_rank"), True),
    "th_dev_avgrank": (101, "Tenhou 2023-2024 (development), average rank [not in Table 11]", lambda: build_dev((2023, 2024), "L5_main", "avg_rank"), False),
    "th_dev2122_7dan": (102, "Tenhou 2021-2022 (development), 7-dan points [not in Table 11]", lambda: build_dev((2021, 2022), "L4F_rep", "7dan_pt"), False),
    "th_dev2122_avgrank": (103, "Tenhou 2021-2022 (development), average rank [not in Table 11]", lambda: build_dev((2021, 2022), "L4F_rep", "avg_rank"), False),
    "th_2025_exante_7dan": (104, "Tenhou 2025 (sealed), 7-dan points, plan features re-analysis [text of 7.5, not in Table 11]", lambda: build_exante("7dan_pt"), False),
    "th_2025_exante_avgrank": (105, "Tenhou 2025 (sealed), average rank, plan features re-analysis [text of 7.5, not in Table 11]", lambda: build_exante("avg_rank"), False),
}


def run_case(name: str) -> dict:
    row_id, label, builder, in_table = CASES[name]
    t0 = time.time()
    d = builder()
    L, X, valid, off, seed = d["L"], d["X"], d["valid"], d["off"], d["seed"]
    sizes = np.diff(off)
    n_acc_all = len(sizes)
    obs = predictability_test(L, X, valid, off, seed=seed)
    # z 里实际进来的账号数（测试半里至少有一个有效行的账号）与有有效行的账号总数
    rng_split = np.random.default_rng(seed)
    is_train = rng_split.random(n_acc_all) < 0.5
    acc_of_row = np.repeat(np.arange(n_acc_all), sizes)
    te = valid & ~is_train[acc_of_row]
    n_acc_test = int(len(np.unique(acc_of_row[te])))
    n_acc_valid = int(len(np.unique(acc_of_row[valid])))
    ref_r2, ref_z, ref_src = REF[name]
    nd = 7 if name.startswith("th_2025_exante") else 6                  # 当时结果文件里 R² 印到小数点后几位（事前复核表印 7 位，其余 6 位）
    reproduced = bool(round(obs["r2_oos"], nd) == round(ref_r2, nd) and round(obs["z_improve"], 3) == round(ref_z, 3))
    LIB.note(f"[{name}] 观测：测试座位 {obs['n_test_rows']:,}，账号（测试半）{n_acc_test:,}，R² {obs['r2_oos']:.3e}，z {obs['z_improve']:+.4f}；"
             f"当时结果 R² {ref_r2:.3e}、z {ref_z:+.3f}；复现 {'是' if reproduced else '否'}（构造 {time.time() - t0:.1f} 秒）")
    res = dict(case=name, row_id=row_id, label=label, in_table11=in_table, seed=seed, n_feat=d["n_feat"], feats=d["feats"],
               n_rows_all=int(len(L)), n_acc_all=n_acc_all, n_acc_valid=n_acc_valid, n_acc_test=n_acc_test, n_seats=int(obs["n_test_rows"]),
               n_train_rows=int(obs["n_train_rows"]), obs_r2=float(obs["r2_oos"]), obs_z=float(obs["z_improve"]),
               ref_r2=ref_r2, ref_z=ref_z, ref_src=ref_src, reproduced=reproduced, designs={})
    n_min = d["n_min"]                                            # pregame_features(n_min=20)：账号内第 20 行（0 起）起才是有效行；事前复核的特征填了 0，全部行有效（n_min = 0）
    n_valid_acc = np.maximum(sizes - n_min, 0)
    assert int(n_valid_acc.sum()) == int(valid.sum()), "有效行不是“账号内第 n_min 行起”"
    vi = np.flatnonzero(valid)
    for di, design in enumerate(LIB.DESIGNS):
        t1 = time.time()
        rng = np.random.default_rng([LIB.SEED_BASE, row_id, di])
        zs, r2s, cyc, ntest = [], [], [], []
        for _ in range(LIB.N_DRAWS):
            if design in ("exchange_all", "exchange_sizematched"):
                donor = LIB.donors_on_subset(n_valid_acc, rng, design)
                idx = LIB.valid_block_index(off, n_min, donor)
                pr = predictability_test(L, X[idx], valid, off, seed=seed)
                cyc.append(float(np.maximum(n_valid_acc - n_valid_acc[donor], 0).sum() / n_valid_acc.sum()))
            elif design == "rowshuffle":
                Lp = L.copy()
                Lp[vi] = L[vi][rng.permutation(len(vi))]
                pr = predictability_test(Lp, X, valid, off, seed=seed)
                cyc.append(0.0)
            else:                                                 # ycopy_all
                donor = LIB.donors_all(len(sizes), rng)
                idx = LIB.block_index(off, donor)
                pr = predictability_test(L[idx], X, valid, off, seed=seed)
                cyc.append(float(np.maximum(sizes - sizes[donor], 0).sum() / sizes.sum()))
            zs.append(pr["z_improve"])
            r2s.append(pr["r2_oos"])
            ntest.append(pr["n_test_rows"])
        zs, r2s = np.array(zs), np.array(r2s)
        assert all(n == obs["n_test_rows"] for n in ntest), "检验座位数与观测值不同"
        np.savez(LIB.RUN / f"{name}_{design}.npz", z=zs, r2=r2s)
        res["designs"][design] = dict(z=LIB.null_summary(zs), r2=LIB.null_summary(r2s), pos_z=LIB.position_of(res["obs_z"], zs),
                                      pos_r2=LIB.position_of(res["obs_r2"], r2s), cycled_row_share=float(np.mean(cyc)), n_draws=LIB.N_DRAWS)
        s_ = res["designs"][design]
        LIB.note(f"[{name}] {design}：{LIB.N_DRAWS} 次，z 零分布均值 {s_['z']['mean']:+.3f}，标准差 {s_['z']['sd']:.3f}，范围 {s_['z']['min']:+.2f}..{s_['z']['max']:+.2f}；"
                 f"观测 z 的分位 {s_['pos_z']['pctile']:.3f}，双侧 p {s_['pos_z']['p_two']:.3f}；R² 零均值 {s_['r2']['mean']:.2e}，观测 R² 分位 {s_['pos_r2']['pctile']:.3f}；"
                 f"循环补足行占 {s_['cycled_row_share']:.3%}（{time.time() - t1:.0f} 秒）")
    (LIB.RUN / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras", action="store_true", help="另跑表 11 之外的三个同类统计量")
    ap.add_argument("--only", default="", help="只跑某一个案例名")
    args = ap.parse_args()
    LIB.selftest()
    LIB.RUN.mkdir(parents=True, exist_ok=True)
    names = [n for n, v in CASES.items() if v[3]] if not args.extras else [n for n, v in CASES.items() if not v[3]]
    if args.only:
        names = [args.only]
    for n in names:
        run_case(n)
    LIB.note(f"天凤各行完成：{names}")


if __name__ == "__main__":
    main()
