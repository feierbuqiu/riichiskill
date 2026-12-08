"""IND-1：玉之间技术分 → 王座之间修正后得分 的跨房间关系（DEC-3 的跨房间裁判的重做：同一批账号、同一定义，重算截距、斜率、真实差距的方差，供“不同房间的两个账号怎么比”用）。

定义（与 DEC-3 的 section_cross 相同）：
  预测量 = 玉之间账号前 min(200, G) 个半庄的技术分（王座之间权重口径 tech_T）的账号平均，按两个打分网络分组各自去掉组均值（组均值取全部至少 101 个半庄、有技术分的玉之间账号）；
  结果 = 同一账号在王座之间全部半庄的修正后得分平均（王座之间权重），按王座之间半庄数加权；
  账号 = 玉之间至少 101 个半庄、又在王座之间有技术分（DEC-2 的被评价账号）的账号。
关系：结果 = a + β × 预测量；被解释的方差 V = 协方差² ÷ 预测量方差（与 DEC-3 的 V 相同）；王座之间真实差距的方差 τ²真 = 结果的加权方差 − 账号内抽样噪声（DEC-3 的写法）；占比 = V ÷ τ²真。
exclude 参数：指定账号的跨房间比较用“不含这些账号”的一套（任务的交叉拟合规则：账号自己的数据不进它用的参数）。
读的是 DEC-3 的技术分表（只读）与本任务的王座之间半庄表；只输出人群层面的数。
"""
from __future__ import annotations

import csv

import numpy as np
import polars as pl

from . import paths as P

DEC3_ROW = "玉之间技术分单个数（王座之间口径）"
WINDOW = 200
MIN_G = 101


def jade_single(tech_path=None, acc_filter: np.ndarray | None = None) -> dict:
    """每个玉之间账号（至少 101 个半庄）的 tech_T 窗口平均（前 min(200, G) 个半庄里有技术分的半庄上取平均）。返回数组 dict：acc、grp、n_s、win、single。"""
    lf = (pl.scan_parquet(tech_path or P.TECH_JADE).select(["acc", "pos", "G", "grp", "tech_T"]).filter(pl.col("G") >= MIN_G)
          .with_columns(win=pl.min_horizontal(pl.col("G"), pl.lit(WINDOW))).filter(pl.col("pos") < pl.col("win")))
    if acc_filter is not None:
        lf = lf.filter(pl.col("acc").is_in([int(a) for a in acc_filter]))
    t = lf.filter(pl.col("tech_T").is_not_null() & pl.col("tech_T").is_not_nan()).group_by("acc").agg(
        n_s=pl.len(), s=pl.col("tech_T").sum(), grp=pl.col("grp").first(), win=pl.col("win").first()).sort("acc").collect()
    return dict(acc=t["acc"].to_numpy().astype(np.int64), grp=t["grp"].to_numpy().astype(np.int64), n_s=t["n_s"].to_numpy().astype(np.float64),
                win=t["win"].to_numpy().astype(np.float64), single=t["s"].to_numpy() / t["n_s"].to_numpy())


def group_means(js: dict, need: float = 0.9, exclude: np.ndarray | None = None) -> dict:
    """组均值：全部至少 101 个半庄、技术分覆盖不少于 0.9 倍窗口的玉之间账号，按打分网络组分别取账号平均（exclude 里的账号不参与）。"""
    ok = js["n_s"] >= need * js["win"]
    if exclude is not None and len(exclude):
        ok &= ~np.isin(js["acc"], exclude)
    return {int(g): float(js["single"][ok & (js["grp"] == g)].mean()) for g in (0, 1)}


def throne_outcomes(path=None) -> dict:
    """每个王座之间账号：半庄数 G、修正后得分平均 ybar（有修正项的半庄上）、有修正项的半庄数 n_c、修正后得分的和与平方和（算账号内方差用）、是否有技术分。"""
    df = pl.read_parquet(path or (P.RUN / "throne_games.parquet"), columns=["acc", "y", "L", "tech"])
    acc = df["acc"].to_numpy().astype(np.int64)
    y = df["y"].to_numpy().astype(np.float64)
    L = df["L"].to_numpy().astype(np.float64)
    tech = df["tech"].to_numpy().astype(np.float64)
    u, inv = np.unique(acc, return_inverse=True)
    ok = ~np.isnan(L)
    c = (y - L)[ok]
    n_c = np.bincount(inv[ok], minlength=len(u)).astype(np.float64)
    s_c = np.bincount(inv[ok], weights=c, minlength=len(u))
    ss_c = np.bincount(inv[ok], weights=c ** 2, minlength=len(u))
    n_t = np.bincount(inv[~np.isnan(tech)], minlength=len(u)).astype(np.float64)
    G = np.bincount(inv, minlength=len(u)).astype(np.float64)
    return dict(acc=u, G=G, ybar=s_c / np.maximum(n_c, 1), n_c=n_c, s_c=s_c, ss_c=ss_c, has_tech=n_t > 0)


def fit_relation(js: dict, th: dict, gm: dict | None = None, need: float = 0.9, exclude: np.ndarray | None = None) -> dict:
    """账号交集上的加权回归（权重 = 王座之间半庄数）：结果 = a + β x，x = 去组均值的玉之间技术分窗口平均。返回人群层面的数（含重算的 τ²真 与占比）。
    exclude：不参与组均值与回归的账号（指定账号的跨房间比较用）。"""
    gm = gm or group_means(js, need, exclude)
    x_all = js["single"] - np.array([gm[int(g)] for g in js["grp"]])
    ok_j = js["n_s"] >= need * js["win"]
    m_t = th["has_tech"] & (th["n_c"] > 0)
    common, ij, it = np.intersect1d(js["acc"][ok_j], th["acc"][m_t], return_indices=True)
    keep = np.ones(len(common), bool) if exclude is None or len(exclude) == 0 else ~np.isin(common, exclude)
    ij, it, common = ij[keep], it[keep], common[keep]
    x = x_all[ok_j][ij]
    y = th["ybar"][m_t][it]
    w = th["G"][m_t][it]
    nc = th["n_c"][m_t][it]
    sw = w.sum()
    xb, yb = float((w * x).sum() / sw), float((w * y).sum() / sw)
    vx = float((w * (x - xb) ** 2).sum() / sw)
    vy = float((w * (y - yb) ** 2).sum() / sw)
    cxy = float((w * (x - xb) * (y - yb)).sum() / sw)
    beta = cxy / vx
    a = yb - beta * xb
    V = cxy ** 2 / vx
    # 王座之间账号内方差（合并，这批账号的全部半庄）与真实差距的方差：τ²真 = 结果的加权方差 − n × 账号内方差 ÷ Σw（DEC-3 的写法）
    s_c, ss_c = th["s_c"][m_t][it], th["ss_c"][m_t][it]
    s2t = float((ss_c - s_c ** 2 / np.maximum(nc, 1)).sum() / (nc.sum() - len(nc)))
    tau2_true = vy - len(common) * s2t / sw
    return dict(n_acc=int(len(common)), beta=float(beta), intercept=float(a), x_mean=xb, x_sd=float(np.sqrt(vx)), y_mean=yb, y_sd=float(np.sqrt(vy)), corr=float(cxy / np.sqrt(vx * vy)),
                V_raw=float(V), games_total=float(sw), s2_within=s2t, tau2_true=float(tau2_true), share=float(V / tau2_true), group_means={int(k): float(v) for k, v in gm.items()}, excluded=int(0 if exclude is None else len(exclude)))


def dec3_reference() -> dict:
    """DEC-3 结果表里这一行（只读）：V、占真实差距的比例、回归斜率、账号数。"""
    rows = list(csv.DictReader(open(P.PROJECT / "results" / "dec3" / "cross_room_all_ge101.csv", encoding="utf-8-sig")))
    r = next(x for x in rows if x["预测量"] == DEC3_ROW)
    V = float(r["V"])
    share = float(r["占真实差距的比例"])
    return dict(n_acc=int(float(r["账号数"])), V=V, V_lo=float(r["V区间下限"]), V_hi=float(r["V区间上限"]), share=share, share_lo=float(r["比例区间下限"]), share_hi=float(r["比例区间上限"]),
                slope=float(r["结果对预测量的回归斜率"]), corr=float(r["与结果的加权相关"]), tau2_true=V / share, source="results/dec3/cross_room_all_ge101.csv：" + DEC3_ROW)


def map_to_throne(x_centered: float, rel: dict) -> tuple[float, float]:
    """玉之间账号（去组均值的 tech_T 窗口平均）→ 它在王座之间的预期修正后得分平均（分/半庄）及后验标准差：均值 = a + β x；方差 = τ²真 × (1 − 占比)。"""
    m = rel["intercept"] + rel["beta"] * x_centered
    var = rel["tau2_true"] * (1.0 - rel["share"])
    return float(m), float(np.sqrt(var))
