# -*- coding: utf-8 -*-
"""T11-PERM 建议 3：表 11 五行的“多个折划分种子的平均”统计量，及其 200 次打乱零分布。

统计量：对种子 s = 1..N_SEEDS，各算一次当时的统计量（天凤三行 predictability_test，种子 s 决定账号二分；雀魂两行 _oof_r2_and_cluster_z，种子 s 决定 10 折），
取 z 的算术平均与 R² 的算术平均。观测值与打乱的零分布都用这个平均统计量。
打乱：主零分布 exchange_all，与 t11_perm_th.py / t11_perm_ms.py 同一随机数流，所以第 k 次打乱的排列与主表里第 k 次相同；同一次打乱的排列对所有种子共用。

快算：200 次打乱 × 50 个种子 = 10,000 次统计量，玉之间一行用当时的函数要 3.6 小时，所以零分布用账号层充分统计量的等价算法
（HoldoutFast / CrossFitFast，数学上与当时的函数同一个估计量，只是按账号先汇总再求和）。三道核对（数字写进结果表）：
  1. 观测值：50 个种子上快算与当时的函数逐个比较（最大绝对差）。
  2. 前 3 次打乱 × 种子 1..10：快算与当时的函数逐个比较。
  3. 200 次打乱在论文所用种子上的 z 与 R²：快算与主表保存的 *_exchange_all.npz 逐个比较（同时核对了随机排列是同一批）。
观测的种子平均值本身用当时的函数直接算，不用快算。

用法：t11_perm_seedavg.py --group th|ms|all   算各行并存 JSON；--collect 汇总成 results/t11_perm/table11_seedavg_permutation.csv。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_perm_lib as LIB  # noqa: E402
import t11_perm_ms as MS  # noqa: E402
import t11_perm_th as TH  # noqa: E402

from riichiskill.account.checks import predictability_test  # noqa: E402

REAL_RUN = Path.home() / "riichiskill" / "ms" / "runs" / "t11_perm"          # 主表（t11_perm_th.py / t11_perm_ms.py）的结果，试跑时也从这里读
N_SEEDS = int(os.environ.get("T11_NSEEDS", "50")) if os.environ.get("T11_TEST") == "1" else 50
SEEDS = list(range(1, N_SEEDS + 1))
MAIN = ["th_dev_7dan", "th_2025_7dan", "th_2025_avgrank", "ms_throne_2026", "ms_jade_oot"]
TH_CASES = MAIN[:3]
MS_CASES = MAIN[3:]


# ------------------------------------------------------------------------------------------------
# 天凤型：predictability_test 的账号层充分统计量算法
# ------------------------------------------------------------------------------------------------
class HoldoutFast:
    """predictability_test 的等价快算。有效行按账号连续存放；每次打乱只重算特征的账号层求和，然后任意种子下 O(账号数 × p²)。
    训练半的最小二乘用带截距的正规方程（特征先按全体有效行标准化以保证条件数），预测、平方误差差、R²、账号聚类 z 与原函数的定义逐项相同。"""

    def __init__(self, L: np.ndarray, valid: np.ndarray, off: np.ndarray):
        self.A = len(off) - 1
        sizes = np.diff(off)
        acc_of_row = np.repeat(np.arange(self.A), sizes)
        self.vi = np.flatnonzero(valid)
        acc_v = acc_of_row[self.vi]
        nv = np.bincount(acc_v, minlength=self.A)
        self.V = np.flatnonzero(nv > 0)                                  # 有有效行的账号
        self.n = nv[self.V].astype(np.float64)
        self.starts = np.r_[0, np.cumsum(nv[self.V])[:-1]]
        self.yv = L[self.vi].astype(np.float64)
        self.Sy = np.add.reduceat(self.yv, self.starts)
        self.Syy = np.add.reduceat(self.yv * self.yv, self.starts)

    def stats(self, Xv: np.ndarray) -> dict:
        """Xv：与有效行对齐的特征行（N_valid × p）。返回账号层的 Σx、Σxy、Σxx'（x 已按全体有效行标准化）。"""
        c = Xv.mean(axis=0)
        s = Xv.std(axis=0)
        s[s == 0] = 1.0
        xt = (Xv - c) / s
        p = xt.shape[1]
        Sx = np.add.reduceat(xt, self.starts, axis=0)
        Sxy = np.add.reduceat(xt * self.yv[:, None], self.starts, axis=0)
        Sxx = np.empty((len(self.n), p, p))
        for i in range(p):
            for j in range(i, p):
                v = np.add.reduceat(xt[:, i] * xt[:, j], self.starts)
                Sxx[:, i, j] = v
                Sxx[:, j, i] = v
        return dict(Sx=Sx, Sxy=Sxy, Sxx=Sxx)

    def eval_seed(self, st: dict, seed: int) -> tuple[float, float]:
        """返回 (r2_oos, z_improve)，与 predictability_test(target, X, valid, off, seed) 同一定义。"""
        trn = (np.random.default_rng(seed).random(self.A) < 0.5)[self.V]
        tst = ~trn
        n_tr = self.n[trn].sum()
        base = self.Sy[trn].sum() / n_tr
        m = st["Sx"][trn].sum(axis=0) / n_tr                              # 训练半特征均值
        C = st["Sxx"][trn].sum(axis=0) / n_tr - np.outer(m, m)            # 训练半特征协方差（除以 n）
        cxy = st["Sxy"][trn].sum(axis=0) / n_tr - m * base
        beta = np.linalg.solve(C, cxy)
        n, Sy, Syy = self.n[tst], self.Sy[tst], self.Syy[tst]
        Sx, Sxy, Sxx = st["Sx"][tst], st["Sxy"][tst], st["Sxx"][tst]
        mb = float(m @ beta)
        q = Sx @ beta
        # 逐账号 Σ[(y − base)² − (y − f)²] = 2Σu(y − base) − Σu²，u = f − base = (x − m)'β
        term1 = 2.0 * (Sxy @ beta - base * q - mb * Sy + n * mb * base)
        term2 = np.einsum("aij,i,j->a", Sxx, beta, beta) - 2.0 * mb * q + n * mb * mb
        diff = term1 - term2
        sse_base = Syy - 2.0 * base * Sy + n * base * base
        r2 = float(diff.sum() / sse_base.sum())
        z = float(diff.sum() / (diff.std(ddof=1) * math.sqrt(len(diff)))) if len(diff) > 2 else float("nan")
        return r2, z


# ------------------------------------------------------------------------------------------------
# 雀魂型：_oof_r2_and_cluster_z 的账号层算法（特征在账号内是常数）
# ------------------------------------------------------------------------------------------------
class CrossFitFast:
    """_oof_r2_and_cluster_z 的等价快算：特征每个账号一个向量，只用账号层的局数 n、修正项和 S、平方和 Q。"""

    def __init__(self, y: np.ndarray, acc: np.ndarray):
        uacc, inv = np.unique(acc, return_inverse=True)
        self.A = len(uacc)
        self.N = len(y)
        self.n = np.bincount(inv).astype(np.float64)
        self.S = np.bincount(inv, weights=y)
        self.Q = np.bincount(inv, weights=y * y)
        self.ybar = float(self.S.sum() / self.N)
        self.mse_null = float(self.Q.sum() / self.N - self.ybar ** 2)

    def eval_seed(self, Xa: np.ndarray, seed: int) -> tuple[float, float]:
        """返回 (r2_oos, cluster_z)，与 _oof_r2_and_cluster_z(X, y, acc, default_rng(seed)) 同一定义。Xa：按 np.unique 的账号次序排好的 (账号数 × 特征数)。"""
        fold_acc = np.random.default_rng(seed).permutation(self.A) % 10
        pred = np.empty(self.A)
        eye = 1e-4 * np.eye(Xa.shape[1])
        for k in range(10):
            tr = fold_acc != k
            nt, Xt, St = self.n[tr], Xa[tr], self.S[tr]
            Nt = nt.sum()
            mu = (nt[:, None] * Xt).sum(axis=0) / Nt
            sd = np.sqrt((nt[:, None] * (Xt - mu) ** 2).sum(axis=0) / Nt) + 1e-12
            Z = (Xt - mu) / sd
            ym = St.sum() / Nt
            b = np.linalg.solve((Z * nt[:, None]).T @ Z + eye, Z.T @ (St - nt * ym))
            pred[~tr] = ym + ((Xa[~tr] - mu) / sd) @ b
        mse_mod = float((self.Q - 2.0 * pred * self.S + self.n * pred ** 2).sum() / self.N)
        r2 = 1.0 - mse_mod / max(self.mse_null, 1e-18)
        pbar = float((self.n * pred).sum() / self.N)
        acc_sum = (pred - pbar) * (self.S - self.n * self.ybar)
        se = float(acc_sum.std(ddof=1) * math.sqrt(self.A))
        return float(r2), float(acc_sum.sum() / max(se, 1e-18))


# ------------------------------------------------------------------------------------------------
def summarize(name: str, row_id: int, label: str, extra: dict, obs_z: np.ndarray, obs_r2: np.ndarray, zbar: np.ndarray, r2bar: np.ndarray, checks: dict) -> dict:
    """观测的逐种子值 → 种子平均；零分布 = 各次打乱的种子平均。"""
    oz, orr = float(obs_z.mean()), float(obs_r2.mean())
    main = json.loads((REAL_RUN / f"{name}.json").read_text(encoding="utf-8"))
    res = dict(case=name, row_id=row_id, label=label, n_seeds=len(SEEDS), seeds=f"{SEEDS[0]}..{SEEDS[-1]}", n_draws=int(len(zbar)), design="exchange_all",
               n_acc_test=main["n_acc_test"], n_seats=main["n_seats"], paper_seed=main["seed"], paper_seed_z=main["obs_z"], paper_seed_r2=main["obs_r2"],
               obs_z_seedavg=oz, obs_r2_seedavg=orr, obs_z_seed_sd=float(obs_z.std(ddof=1)), obs_r2_seed_sd=float(obs_r2.std(ddof=1)),
               null_z=LIB.null_summary(zbar), null_r2=LIB.null_summary(r2bar), pos_z=LIB.position_of(oz, zbar), pos_r2=LIB.position_of(orr, r2bar),
               frac_absz_ge_2=float((np.abs(zbar) >= 2).mean()), frac_absz_ge_2_5=float((np.abs(zbar) >= 2.5).mean()), checks=checks, **extra)
    return res


def log_result(res: dict, t0: float) -> None:
    c = res["checks"]
    LIB.note(f"[{res['case']}] 种子 {res['seeds']} 平均：观测 z {res['obs_z_seedavg']:+.4f}（种子间标准差 {res['obs_z_seed_sd']:.3f}），R² {res['obs_r2_seedavg']:.3e}；"
             f"零分布（{res['n_draws']} 次）z 均值 {res['null_z']['mean']:+.3f}、标准差 {res['null_z']['sd']:.3f}、2.5% {res['null_z']['q025']:+.3f}、97.5% {res['null_z']['q975']:+.3f}；"
             f"观测 z 分位 {res['pos_z']['pctile']:.3f}、双侧 p {res['pos_z']['p_two']:.3f}；R² 零均值 {res['null_r2']['mean']:.2e}、标准差 {res['null_r2']['sd']:.2e}、"
             f"观测 R² 分位 {res['pos_r2']['pctile']:.3f}、双侧 p {res['pos_r2']['p_two']:.3f}；"
             f"核对最大绝对差：观测 z {c['obs_z']:.1e} R² {c['obs_r2']:.1e}，前 3 次打乱 z {c['null3_z']:.1e} R² {c['null3_r2']:.1e}，论文种子 200 次 z {c['paperseed_z']:.1e} R² {c['paperseed_r2']:.1e}"
             f"（{time.time() - t0:.0f} 秒）")


def run_th(name: str) -> dict:
    row_id, label, builder, _ = TH.CASES[name]
    t0 = time.time()
    d = builder()
    L, X, valid, off, pseed, n_min = d["L"], d["X"], d["valid"], d["off"], d["seed"], d["n_min"]
    sizes = np.diff(off)
    n_valid_acc = np.maximum(sizes - n_min, 0)
    F = HoldoutFast(L, valid, off)
    vi = F.vi
    # 观测值：当时的函数，种子 1..N_SEEDS
    fr = [predictability_test(L, X, valid, off, seed=s) for s in SEEDS]
    obs_z = np.array([r["z_improve"] for r in fr])
    obs_r2 = np.array([r["r2_oos"] for r in fr])
    st_obs = F.stats(X[vi])
    fast = np.array([F.eval_seed(st_obs, s) for s in SEEDS])
    checks = dict(obs_z=float(np.abs(fast[:, 1] - obs_z).max()), obs_r2=float(np.abs(fast[:, 0] - obs_r2).max()))
    LIB.note(f"[{name}] 观测 {len(SEEDS)} 个种子（当时的函数）完成，快算核对最大绝对差 z {checks['obs_z']:.1e}、R² {checks['obs_r2']:.1e}（{time.time() - t0:.0f} 秒）")
    # 零分布：与主表同一随机数流（exchange_all 在 LIB.DESIGNS 里是第 0 个）
    rng = np.random.default_rng([LIB.SEED_BASE, row_id, 0])
    zbar, r2bar, zp, r2p = (np.empty(LIB.N_DRAWS) for _ in range(4))
    d3z = d3r = 0.0
    for k in range(LIB.N_DRAWS):
        donor = LIB.donors_on_subset(n_valid_acc, rng, "exchange_all")
        idx = LIB.valid_block_index(off, n_min, donor)
        st = F.stats(X[idx[vi]])
        res_k = np.array([F.eval_seed(st, s) for s in SEEDS])
        r2bar[k], zbar[k] = res_k[:, 0].mean(), res_k[:, 1].mean()
        r2p[k], zp[k] = F.eval_seed(st, pseed)
        if k < 3:
            Xk = X[idx]
            for s in SEEDS[:10]:
                pr = predictability_test(L, Xk, valid, off, seed=s)
                d3z = max(d3z, abs(res_k[s - 1, 1] - pr["z_improve"]))
                d3r = max(d3r, abs(res_k[s - 1, 0] - pr["r2_oos"]))
    mainarr = np.load(REAL_RUN / f"{name}_exchange_all.npz")
    K = len(zp)                                                                  # 试跑时只有前 K 次打乱，与主表前 K 次是同一批排列
    checks.update(null3_z=d3z, null3_r2=d3r, paperseed_z=float(np.abs(zp - mainarr["z"][:K]).max()), paperseed_r2=float(np.abs(r2p - mainarr["r2"][:K]).max()))
    np.savez(LIB.RUN / f"seedavg_{name}.npz", z=zbar, r2=r2bar, obs_z=obs_z, obs_r2=obs_r2)
    res = summarize(name, row_id, label, dict(statistic="mean over seeds of holdout_improvement_z / R2"), obs_z, obs_r2, zbar, r2bar, checks)
    (LIB.RUN / f"seedavg_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log_result(res, t0)
    return res


def run_ms(name: str) -> dict:
    row_id, label, builder = MS.CASES[name]
    t0 = time.time()
    X, y, acc = builder()
    uacc, inv = np.unique(acc, return_inverse=True)
    first = np.unique(inv, return_index=True)[1]
    Xacc = X[first]
    assert np.array_equal(X, Xacc[inv]), "特征在账号内不是常数"
    sizes = np.bincount(inv)
    F = CrossFitFast(y, acc)
    fr = np.array([MS.M._oof_r2_and_cluster_z(X, y, acc, np.random.default_rng(s)) for s in SEEDS])         # 列：r2, z
    obs_r2, obs_z = fr[:, 0], fr[:, 1]
    fast = np.array([F.eval_seed(Xacc, s) for s in SEEDS])
    checks = dict(obs_z=float(np.abs(fast[:, 1] - obs_z).max()), obs_r2=float(np.abs(fast[:, 0] - obs_r2).max()))
    LIB.note(f"[{name}] 观测 {len(SEEDS)} 个种子（当时的函数）完成，快算核对最大绝对差 z {checks['obs_z']:.1e}、R² {checks['obs_r2']:.1e}（{time.time() - t0:.0f} 秒）")
    rng = np.random.default_rng([LIB.SEED_BASE, row_id, 0])
    zbar, r2bar, zp, r2p = (np.empty(LIB.N_DRAWS) for _ in range(4))
    d3z = d3r = 0.0
    for k in range(LIB.N_DRAWS):
        donor = LIB.draw_donors("exchange_all", sizes, rng)
        Xp = Xacc[donor]
        res_k = np.array([F.eval_seed(Xp, s) for s in SEEDS])
        r2bar[k], zbar[k] = res_k[:, 0].mean(), res_k[:, 1].mean()
        r2p[k], zp[k] = F.eval_seed(Xp, MS.FOLD_SEED)
        if k < 3:
            Xk = Xp[inv]
            for s in SEEDS[:10]:
                r2f, zf = MS.M._oof_r2_and_cluster_z(Xk, y, acc, np.random.default_rng(s))
                d3z = max(d3z, abs(res_k[s - 1, 1] - zf))
                d3r = max(d3r, abs(res_k[s - 1, 0] - r2f))
    mainarr = np.load(REAL_RUN / f"{name}_exchange_all.npz")
    K = len(zp)                                                                  # 试跑时只有前 K 次打乱，与主表前 K 次是同一批排列
    checks.update(null3_z=d3z, null3_r2=d3r, paperseed_z=float(np.abs(zp - mainarr["z"][:K]).max()), paperseed_r2=float(np.abs(r2p - mainarr["r2"][:K]).max()))
    np.savez(LIB.RUN / f"seedavg_{name}.npz", z=zbar, r2=r2bar, obs_z=obs_z, obs_r2=obs_r2)
    res = summarize(name, row_id, label, dict(statistic="mean over seeds of oof10_cluster_z / R2"), obs_z, obs_r2, zbar, r2bar, checks)
    (LIB.RUN / f"seedavg_{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log_result(res, t0)
    return res


def collect() -> None:
    rows = []
    for i, name in enumerate(MAIN, 1):
        p = LIB.RUN / f"seedavg_{name}.json"
        if not p.exists():
            LIB.note(f"汇总：缺少 {name}，跳过")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        assert r["n_acc_test"] >= 20
        row = dict(row=i, case=name, data=r["label"], statistic=r["statistic"], n_seeds=r["n_seeds"], seeds=r["seeds"], n_accounts_in_z=r["n_acc_test"], n_seats=r["n_seats"],
                   n_draws=r["n_draws"], design="exchange_all (same permutation for all seeds)",
                   obs_z_seedavg=r["obs_z_seedavg"], obs_r2_seedavg=r["obs_r2_seedavg"], obs_z_seed_sd=r["obs_z_seed_sd"], obs_r2_seed_sd=r["obs_r2_seed_sd"],
                   paper_seed=r["paper_seed"], paper_seed_z=r["paper_seed_z"], paper_seed_r2=r["paper_seed_r2"])
        for k in ("mean", "sd", "q025", "q975", "min", "max"):
            row[f"null_z_{k}"] = r["null_z"][k]
        row.update(obs_z_pctile=r["pos_z"]["pctile"], obs_z_sd_position=r["pos_z"]["std_pos"], p_z_two_sided=r["pos_z"]["p_two"],
                   null_frac_absz_ge_2=r["frac_absz_ge_2"], null_frac_absz_ge_2_5=r["frac_absz_ge_2_5"])
        for k in ("mean", "sd", "q025", "q975", "min", "max"):
            row[f"null_r2_{k}"] = r["null_r2"][k]
        row.update(obs_r2_pctile=r["pos_r2"]["pctile"], obs_r2_sd_position=r["pos_r2"]["std_pos"], p_r2_two_sided=r["pos_r2"]["p_two"],
                   check_obs_maxdiff_z=r["checks"]["obs_z"], check_obs_maxdiff_r2=r["checks"]["obs_r2"],
                   check_null3_maxdiff_z=r["checks"]["null3_z"], check_null3_maxdiff_r2=r["checks"]["null3_r2"],
                   check_paperseed_maxdiff_z=r["checks"]["paperseed_z"], check_paperseed_maxdiff_r2=r["checks"]["paperseed_r2"])
        rows.append(row)
    LIB.write_csv(LIB.OUT / "table11_seedavg_permutation.csv", rows)
    LIB.note(f"种子平均汇总完成：{len(rows)} 行 → {LIB.OUT / 'table11_seedavg_permutation.csv'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="", choices=["", "th", "ms", "all"], help="算哪几行并存 JSON")
    ap.add_argument("--only", default="", help="只算某一个案例")
    ap.add_argument("--collect", action="store_true", help="汇总成 results/t11_perm/table11_seedavg_permutation.csv")
    args = ap.parse_args()
    LIB.selftest()
    LIB.RUN.mkdir(parents=True, exist_ok=True)
    names = [args.only] if args.only else (TH_CASES if args.group == "th" else MS_CASES if args.group == "ms" else MAIN if args.group == "all" else [])
    for n in names:
        (run_th if n in TH_CASES else run_ms)(n)
    if args.collect:
        collect()


if __name__ == "__main__":
    main()
