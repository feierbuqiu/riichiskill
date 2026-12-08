"""DEC-1 第二步：单元（N, M, 队列）的数据整理、各方法的交叉验证预测、指标、对照实验。

“单元”= 过去窗 N 局、未来窗 M 局、队列（半庄数门槛）。
* 样本：账号 × 起始块 s 的滚动窗口（过去窗 = 序号 [100s, 100s+N)，未来窗 = 随后 M 局）。
  测试样本 = 队列账号的第一个窗口（s = 0，即“前 N 局预测之后 M 局”）；每个账号只有一个测试样本。
* 折：按账号分 5 折（固定种子）；一个账号的所有窗口在同一折。
* 训练样本：严格版 = 其他折里队列账号的第一个窗口；增广版 = 其他折里所有账号（半庄数 ≥ N+M）的全部滚动窗口。
* 标准化、收缩参数、岭回归的 λ、树模型的超参数都只用训练样本（折内再按账号分组做内层验证）。
方法：
  a    过去平均名次的分层正态收缩（参数用训练样本的窗口估计，不用目标）
  b_*  段位 / 最高段位 / R 值 / 稳定段位，各自单用与四个合用（线性回归，训练样本上拟合）
  c    第 1–6 组打法比率特征（岭回归 / LightGBM）
  d    a + c；e  a + b + c
"""
from __future__ import annotations

import numpy as np

from . import features as FT
from . import models as MD
from .windows import BLOCK, Segments

NFOLD = 5
FOLD_SEED = 2026
PEN_RANK = 0.01
RANK_NAMES = ["ybar", "dan_last", "dan_max", "rate_last", "stable_dan"]
B_SETS = {"b_dan": [1], "b_maxdan": [2], "b_R": [3], "b_stable": [4], "b_all": [1, 2, 3, 4]}


def cell_name(N, M, gmin):
    return f"N{N}_M{M}_G{gmin}"


def build_cell(seg: Segments, N: int, M: int, gmin: int, with_style: bool = True) -> dict:
    nb, mb = N // BLOCK, M // BLOCK
    elig = seg.eligible(N + M)
    acc, s = seg.windows(N, M, acc=elig)
    b1, b2 = s + nb, s + nb + mb
    ybar, vp, npast = seg.rank_moments(acc, s, b1)
    rc = seg.rank_counts(acc, s, b1)
    stable = (6 * rc[:, 0] + 3 * rc[:, 1]) / np.where(rc[:, 3] > 0, rc[:, 3], np.nan) - 2
    R = np.c_[ybar, seg.dan_last(acc, b1), seg.max_dan(acc, s, b1), seg.rate_last(acc, b1), stable]
    y, vf, nf = seg.rank_moments(acc, b1, b2)
    fold_acc = np.random.default_rng(FOLD_SEED).permutation(seg.n_acc) % NFOLD
    cohort = seg.G[acc] >= max(gmin, N + M)
    cell = dict(N=N, M=M, gmin=gmin, acc=acc, s=s, fold=fold_acc[acc], test=(s == 0) & cohort, R=R, y=y,
                noise=vf / nf, var_past=vp, npast=npast, G=seg.G[acc])
    if with_style:
        cell["Xs"] = FT.compute(seg.counts(acc, s, b1))
    return cell


def _fold_masks(cell, k):
    fold, test = cell["fold"], cell["test"]
    return fold != k, (fold != k) & test, (fold == k) & test


def linear_predictions(cell: dict, y_override=None, extra_style=None, groups_drop=(), seed=0, fast=False) -> dict:
    """a、b_*、c/d/e 的岭回归（严格版与增广版）。返回 {方法名: 测试样本的折外预测（按 test 样本的原顺序）}。
    y_override：对照实验用的替换目标；extra_style：附加到打法特征后面的额外列（对照实验）；groups_drop：去掉的特征组；
    fast：只做 a 与增广版 c/d/e（对照实验用）。"""
    y = cell["y"] if y_override is None else y_override
    Xs = cell["Xs"]
    keep = np.array([g not in groups_drop for g in FT.GROUP])
    Xs = Xs[:, keep]
    if extra_style is not None:
        Xs = np.c_[Xs, extra_style]
    R, acc, test = cell["R"], cell["acc"], cell["test"]
    ti = np.where(test)[0]
    pos = {t: i for i, t in enumerate(ti)}
    out = {}

    def put(name, idx, pred):
        if name not in out:
            out[name] = np.full(len(ti), np.nan)
        out[name][[pos[j] for j in idx]] = pred

    ns = Xs.shape[1]
    sets = {"c": (np.c_[Xs], np.ones(ns)),
            "d": (np.c_[Xs, R[:, [0]]], np.r_[np.ones(ns), PEN_RANK]),
            "e": (np.c_[Xs, R], np.r_[np.ones(ns), np.full(R.shape[1], PEN_RANK)])}
    for k in range(NFOLD):
        tr_aug, tr_str, te = _fold_masks(cell, k)
        te_idx = np.where(te)[0]
        if len(te_idx) == 0:
            continue
        # a：分层正态收缩，参数来自训练窗口的名次（不用目标）
        par = MD.hier_shrink_params(R[tr_aug, 0], cell["var_past"][tr_aug], cell["N"])
        put("a", te_idx, MD.hier_shrink_predict(R[te_idx, 0], par, cell["N"]))
        for nm, cols in ({} if fast else B_SETS).items():
            p, _ = MD.ols_predict(R[tr_aug][:, cols], y[tr_aug], R[te_idx][:, cols])
            put(nm, te_idx, p)
        for sn, (X, pen) in sets.items():
            for dn, tr in ((("aug", tr_aug),) if fast else (("aug", tr_aug), ("strict", tr_str))):
                p, _, _ = MD.ridge_cv_predict(X[tr], y[tr], acc[tr], X[te_idx], pen, seed=seed + k)
                put(f"{sn}_ridge_{dn}", te_idx, p)
    return out


def gbdt_job(cell: dict) -> dict:
    """树模型的输入（供独立运行脚本用）：特征矩阵 = [打法比率 | 名次记录 5 列]。"""
    Xs, R = cell["Xs"], cell["R"]
    ns = Xs.shape[1]
    return dict(X=np.c_[Xs, R], y=cell["y"], acc=cell["acc"], fold=cell["fold"], test=cell["test"],
                cols_c=np.arange(ns), cols_d=np.r_[np.arange(ns), ns], cols_e=np.arange(ns + R.shape[1]))


# ------------------------------------------------------------------------------------------------ 指标
def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def metrics_from(y, noise, preds: dict, base: np.ndarray, idx=None):
    """idx：重抽样下标（二维 (B, n) 或 None）。返回 {方法: (r_obs, r_true, mse_red, mse_red_corr)}，各为标量或长度 B 的数组。"""
    if idx is None:
        idx = np.arange(len(y))[None, :]
        squeeze = True
    else:
        squeeze = False
    yb, nb, bb = y[idx], noise[idx], base[idx]
    vary = yb.var(axis=-1, ddof=1)
    rel = 1 - nb.mean(axis=-1) / vary
    mse_b = ((yb - bb) ** 2).mean(axis=-1)
    out = {}
    for name, p in preds.items():
        pb = p[idx]
        ok = ~np.isnan(pb).any(axis=-1)
        r = _corr_rows(pb, yb)
        rt = np.where(rel > 0, r / np.sqrt(np.where(rel > 0, rel, 1)), np.nan)
        mse = ((pb - yb) ** 2).mean(axis=-1)
        red = 1 - mse / mse_b
        redc = (mse_b - mse) / (mse_b - nb.mean(axis=-1))
        res = [np.where(ok, v, np.nan) for v in (r, rt, red, redc)]
        out[name] = tuple(v[0] if squeeze else v for v in res)
    return out


def baseline_pred(cell: dict) -> np.ndarray:
    """“全体平均”基线：其他折里队列账号第一个窗口的未来平均名次的均值。返回按 test 样本顺序的数组。"""
    y, test, fold = cell["y"], cell["test"], cell["fold"]
    ti = np.where(test)[0]
    out = np.empty(len(ti))
    for k in range(NFOLD):
        m = test & (fold != k)
        sel = fold[ti] == k
        out[sel] = y[m].mean() if m.any() else np.nan
    return out


def bootstrap_indices(n: int, B: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def ci(arr, lo=2.5, hi=97.5):
    a = np.asarray(arr)
    a = a[~np.isnan(a)]
    return (float(np.percentile(a, lo)), float(np.percentile(a, hi))) if len(a) else (np.nan, np.nan)
