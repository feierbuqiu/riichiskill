# -*- coding: utf-8 -*-
"""外部审阅（2026-12-07）后的实测，封存期部分（开封后的复核，不是新的盲测）：

  王座之间 2026（A 通道，全部真实摸牌时期）：旧规则误判为“指定牌”的对局，用冻结网络按旧、新两种时期各算一遍，差值加到
      当时写出的 A1_throne_2026 表上；再把起家素点项减去四座均值。依次报告：冻结原样、起家中心化、再加时期修正。
  玉之间 2025、2026（B 通道，全部指定牌时期）：当时的 B1 表在收尾清理时删了。这里先用冻结脚本自己的函数
      （ms_sealed_eval._run_luck_channel_b，关掉赤五并列的停用 = 当时的行为）重新生成 B1 表，核对能否复现当时公布的检验一；
      再对“赤五与普通五并列”的对局按旧、新权重各算一遍配牌项，差值加上去，重算检验一。

重放与特征也用冻结脚本自己的函数（stage_replay、stage_feats），封存路径隔离与当时相同。冻结脚本本身一字不动；
它的进度输出改写到 progress/REMEASURE-20261207.txt。输出 results/remeasure_20261207/sealed_effect.csv（只有汇总）。"""
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "remeasure_20261207"


def _load(name, rel):
    import sys
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m                      # 多进程要按模块名找到函数（冻结脚本的进程池用 fork，子进程继承 sys.modules）
    spec.loader.exec_module(m)
    return m


M = _load("ms_sealed_eval_frozen", "scripts/checks/ms_sealed_eval.py")
M.PROG_FILE = ROOT / "progress" / "REMEASURE-20261207.txt"
R = _load("remeasure_dev", "scripts/checks/remeasure_20261207_era_redfive.py")


def test1_like(name, y, Lc: dict, names):
    """与冻结脚本检验一相同的统计量（方差比、总修正均值与 z、各类 z、类别间最大相关）。"""
    Mx = np.column_stack([Lc[c] for c in names])
    L = Mx.sum(1)
    zc = {c: float(Mx[:, i].mean() / max(Mx[:, i].std(ddof=1) / math.sqrt(len(L)), 1e-12)) for i, c in enumerate(names)}
    mc = 0.0
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            if Mx[:, i].std() > 1e-9 and Mx[:, k].std() > 1e-9:
                mc = max(mc, abs(float(np.corrcoef(Mx[:, i], Mx[:, k])[0, 1])))
    vr = float(np.var(y - L, ddof=1) / np.var(y, ddof=1))
    lz = float(L.mean() / max(L.std(ddof=1) / math.sqrt(len(L)), 1e-12))
    return dict(variant=name, n_games=len(y) // 4, n_seats=len(y), var_raw=round(float(np.var(y, ddof=1)), 1),
                var_cor=round(float(np.var(y - L, ddof=1)), 1), var_ratio=round(vr, 4), luck_mean=round(float(L.mean()), 4),
                luck_mean_z=round(lz, 3), max_abs_cat_z=round(max(abs(v) for v in zc.values()), 3), max_cat_corr=round(mc, 5),
                cat_z_detail=", ".join(f"{c}:{zc[c]:+.2f}" for c in names), pass_zero=(abs(lz) < 3.0 and max(abs(v) for v in zc.values()) < 3.0),
                pass_ortho=(mc < 0.01))


def throne_2026(rows):
    from riichiskill.ms.luck import apply as A
    from riichiskill.ms.luck import data as D
    from riichiskill.ms.replay import fine as F
    yd = D.MsYear("throne", 2026)
    gt = yd.gt
    ids = np.char.decode(gt["game_id"].astype("S48"), "ascii")
    era_old = gt["era"].astype(np.int8)
    era_new = F.eras_for_ids(ids, "A")
    aff = np.flatnonzero(gt["keep"] & (era_old != era_new))
    R.note(f"封存 throne-2026：旧规则误判 {len(aff)} 局")
    delta = {c: (np.zeros((len(aff), 4, 4)), np.zeros((len(aff), 4))) for c in ("deal", "ind", "draw")}
    for G in (0, 1):
        sub = aff[gt["fold"][aff] == G]
        if not len(sub):
            continue
        vf, pts = R.nets_A(1 - G)
        gs = np.zeros(yd.n_games, bool)
        gs[sub] = True
        with R._NoAmbiguity():
            ro = A.apply_year(yd, vf, gs, era=era_old, pts_fn=pts, workers=5)
        rn = A.apply_year(yd, vf, gs, era=era_new, pts_fn=pts, workers=5)
        po, pn = R.per_game_A(yd, ro, sub, ("deal", "ind", "draw")), R.per_game_A(yd, rn, sub, ("deal", "ind", "draw"))
        loc = np.searchsorted(aff, sub)
        for c in delta:
            delta[c][0][loc] = pn[c][0] - po[c][0]
            delta[c][1][loc] = pn[c][1] - po[c][1]
    W = M.WT_THRONE
    t = pl.read_parquet(M.SEALED / "ms4" / "corrections" / "A1_throne_2026.parquet").with_columns(pl.col("seat").cast(pl.Int8))
    seats = pl.read_parquet(M.SEALED / "catalog" / "seats" / "throne-2026.parquet", columns=["game_id", "seat", "final_pts"]) \
        .with_columns(pl.col("seat").cast(pl.Int8))
    t = seats.join(t, on=["game_id", "seat"], how="inner").drop_nulls(["final_rank", "final_pts"]).sort(["game_id", "seat"])
    y = np.ceil((t["final_pts"].to_numpy().astype(np.float64) - 25000.0) / 1000.0 - 1e-9) + W[t["final_rank"].to_numpy().astype(np.int64) - 1]
    cats = ("start", "deal", "ind", "draw", "ura")
    Rk = {c: np.column_stack([t[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)]) for c in cats}
    Pk = {c: t[f"{c}_pts"].to_numpy().astype(np.float64) for c in cats}
    L0 = {c: Rk[c] @ W + Pk[c] for c in cats}
    rows.append(dict(room="throne", year=2026, **test1_like("frozen (rerun of the published table)", y, L0, cats)))
    gid = t["game_id"].to_numpy()
    sp = Pk["start"]
    gmean = pl.DataFrame({"g": gid, "s": sp}).with_columns(pl.col("s").mean().over("g").alias("m"))["m"].to_numpy()
    L1 = dict(L0)
    L1["start"] = Rk["start"] @ W + (sp - gmean)
    rows.append(dict(room="throne", year=2026, **test1_like("start term centred", y, L1, cats)))
    L2 = {c: v.copy() for c, v in L1.items()}
    if len(aff):
        pos = {g: i for i, g in enumerate(ids[aff])}
        ri = np.array([pos.get(g, -1) for g in gid])
        m = ri >= 0
        seat = t["seat"].to_numpy().astype(np.int64)
        for c in ("deal", "ind", "draw"):
            L2[c][m] += delta[c][0][ri[m], seat[m]] @ W + delta[c][1][ri[m], seat[m]]
    r = test1_like("start term centred + converter period by date", y, L2, cats)
    r["note"] = f"{len(aff)} games recomputed"
    rows.append(dict(room="throne", year=2026, **r))


def jade_sealed(rows, ctx):
    from riichiskill.ms.luck import b5apply as BA
    from riichiskill.ms.luck import b5common as C5
    from riichiskill.ms.luck import b5data as BD
    from riichiskill.ms.luck import b5net as BN
    beta = ctx["b1_coef"]["coefficients"]["jade"]["C"]["beta"]
    W = M.WT_JADE
    cls = ("deal0", "deal1", "ind0", "ind1", "draw0", "draw1")
    names = ("start",) + cls
    for year in (2026, 2025):
        t0 = time.time()
        with R._NoAmbiguity():                                    # 当时的行为：没有赤五并列的停用
            p = M._run_luck_channel_b(year, ctx["start_const_ms5"])
        R.note(f"封存 jade-{year}：B1 表已按当时的做法重新生成（{time.time() - t0:.0f} 秒）")
        yd = BD.B5Year(year)
        gt = yd.gt
        amb, nk = R.ambiguous_games(yd.yc, gt["keep"] & (gt["era"] == 0))
        aff = np.flatnonzero(amb)
        R.note(f"封存 jade-{year}：赤五并列 {len(aff)} 局 / {nk} 个小局")
        dacc = np.zeros((len(aff), C5.NSLOT, C5.NVAL))
        for G in (0, 1):
            sub = aff[gt["fold"][aff] == G]
            if not len(sub):
                continue
            vf, pts_fn, _ = BN.load_fold_nets(1 - G, set())
            ones = np.ones(yd.n_games, bool)
            kw = dict(cats=("deal",), twin=False, cells=False, workers=5)
            with R._NoAmbiguity():
                ro = BA.apply_games(yd, vf, pts_fn, sub, ones, ones, **kw)
            rn = BA.apply_games(yd, vf, pts_fn, sub, ones, ones, **kw)
            dacc[np.searchsorted(aff, sub)] = rn["acc"] - ro["acc"]
        cb = pl.read_parquet(p).with_columns(pl.col("seat").cast(pl.Int8))
        seats = pl.read_parquet(M.SEALED / "catalog" / "seats" / f"jade-{year}.parquet",
                                columns=["game_id", "seat", "account_id", "date", "game_no", "pre_rank", "pre_pts"]).with_columns(pl.col("seat").cast(pl.Int8))
        j = seats.drop(["pre_rank", "pre_pts"]).join(cb, on=["game_id", "seat"], how="inner").drop_nulls(["pre_rank", "pre_pts"]).sort(["game_id", "seat"])
        y = np.ceil((j["pre_pts"].to_numpy().astype(np.float64) - 25000.0) / 1000.0 - 1e-9) + W[j["pre_rank"].to_numpy().astype(np.int64) - 1]

        def ws(c):
            return np.column_stack([j[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)]) @ W

        L0 = {"start": float(beta["start"]) * (ws("start") + j["start_pts"].to_numpy().astype(np.float64))}
        for c in cls:
            L0[c] = float(beta[f"{c}_R"]) * ws(c) + float(beta[f"{c}_P"]) * j[f"{c}_pts"].to_numpy().astype(np.float64)
        rows.append(dict(room="jade", year=year, **test1_like("frozen behaviour, regenerated table", y, L0, names)))
        L1 = {c: v.copy() for c, v in L0.items()}
        if len(aff):
            gid = j["game_id"].to_numpy()
            seat = j["seat"].to_numpy().astype(np.int64)
            pos = {g: i for i, g in enumerate(np.char.decode(gt["game_id"][aff].astype("S48"), "ascii"))}
            ri = np.array([pos.get(g, -1) for g in gid])
            m = ri >= 0
            for g in (0, 1):
                x = sum(dacc[:, C5.slot_id(0, g, 0, last)] for last in (0, 1))
                Rr, Pp = x[:, :16].reshape(-1, 4, 4), x[:, 16:]
                c = f"deal{g}"
                L1[c][m] += float(beta[f"{c}_R"]) * (Rr[ri[m], seat[m]] @ W) + float(beta[f"{c}_P"]) * Pp[ri[m], seat[m]]
        r = test1_like("red-five ties disabled", y, L1, names)
        r["note"] = f"{len(aff)} games, {nk} hands"
        rows.append(dict(room="jade", year=year, **r))


def restore_frozen_b_start_constants():
    """当时的 MS-5 起家常数（ms5/work/start_const.npz）在收尾清理时删了。若按新的时期规则重算，指定牌时期的对局集合略有不同，
    就不再是当时用的常数；所以从当时导出的开发期 B1 表反推（折 f 的对局用折 1 − f 的常数），写回原处，再让冻结脚本读它。"""
    from riichiskill.ms.luck import b5common as C5
    from riichiskill.ms.luck import b5stats as S
    from riichiskill.ms.luck import common as C4
    p = S.start_const_path()
    cols = ["game_id", "seat"] + [f"start_r{k}" for k in (1, 2, 3, 4)] + ["start_pts"]
    t = pl.read_parquet(C5.RUN / "corrections" / "B1_jade_2024.parquet", columns=cols)
    ug = t["game_id"].unique().to_list()
    fmap = dict(zip(ug, C4.folds_of(ug).tolist()))
    src = 1 - np.array([fmap[g] for g in t["game_id"].to_list()], np.int64)
    seat = t["seat"].to_numpy().astype(np.int64)
    Rr = np.column_stack([t[f"start_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)])
    Pp = t["start_pts"].to_numpy().astype(np.float64)
    rank, pts = np.zeros((2, 4, 4)), np.zeros((2, 4))
    for s0 in (0, 1):
        for s in range(4):
            m = (src == s0) & (seat == s)
            assert m.any() and np.ptp(Rr[m], axis=0).max() < 1e-6 and np.ptp(Pp[m]) < 1e-6, "起家常数在表里不一致"
            rank[s0, s], pts[s0, s] = Rr[m][0], Pp[m][0]
    if p.exists():
        z = np.load(p)
        R.note(f"起家常数文件已存在；与开发期 B1 表反推的差：名次 {np.abs(z['rank'] - rank).max():.2e}，素点 {np.abs(z['pts'] - pts).max():.2e}")
    else:
        np.savez(p, rank=rank, pts=pts, n=np.array([np.nan, np.nan]))
        R.note("起家常数文件已从开发期 B1 表反推并写回（n 未知，记为 NaN；导出只用 rank 与 pts）")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    restore_frozen_b_start_constants()
    ctx = M.authorize_sealed_majsoul_only()
    fmt_summary = json.loads((M.SEALED / "catalog_summary.json").read_text(encoding="utf-8"))
    active = M.stage_replay(fmt_summary, procs=3)
    M.stage_feats(active, procs=10)
    rows = []
    throne_2026(rows)
    pl.DataFrame(rows).write_csv(OUT / "sealed_effect.csv")
    jade_sealed(rows, ctx)
    pl.DataFrame(rows).write_csv(OUT / "sealed_effect.csv")
    R.note("封存部分完成")


if __name__ == "__main__":
    main()
