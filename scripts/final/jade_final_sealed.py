# -*- coding: utf-8 -*-
"""MS-FINAL 第六步（开封后的复核，不是新的盲测）：玉之间 2025、2026 封存对局以重建的终局成绩为结果量的方差比。

先在开发期数据上取好一切常数（起家常数、杠宝牌倾斜参数），再按冻结脚本的授权流程（ms_sealed_eval.authorize_sealed_majsoul_only）
放行封存包，用冻结脚本自己的 stage_replay、stage_feats 准备缓存。修正项用 2026-12-07 复核时按当时做法重新生成的封存 B1 表，
再加上赤五并列对局按新权重重算的配牌项差值（与 remeasure_20261207_sealed.py 同一算法），系数一律取 1，起家项同开发期。
同一批对局上并列报告截断成绩 + 系数 C（复现当时公布的 0.6203、0.6204）。只输出汇总：results/ms_final/jade_vr_sealed.csv。"""
import csv
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "ms_final"


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M = _load("ms_sealed_eval_frozen", "scripts/checks/ms_sealed_eval.py")
M.PROG_FILE = ROOT / "progress" / "MS-FINAL.txt"
RM = _load("remeasure_dev", "scripts/checks/remeasure_20261207_era_redfive.py")
JL = _load("jade_final_luck", "scripts/final/jade_final_luck.py")

from riichiskill.ms.final import reconstruct as RE  # noqa: E402
from riichiskill.ms.luck import export as EX  # noqa: E402

W = RE.W_JADE
CLS = JL.CLS
_YD = _TRI = _TILT = None


def _work(rng):
    a, b = rng
    return a, RE.reconstruct_chunk(_YD, a, b, np.arange(a, b), modes=("b",), w=W, triples=_TRI, kan_tilt=_TILT)


def reconstruct_year(yd, procs=10):
    global _YD, _TRI
    _YD = yd
    _TRI = RE.triple_rows(yd.yc)
    n = yd.n_games
    ranges = [(a, min(n, a + 2000)) for a in range(0, n, 2000)]
    parts = {}
    with mp.get_context("fork").Pool(procs) as pool:
        for a, o in pool.imap_unordered(_work, ranges):
            parts[a] = o
    return {k: np.concatenate([parts[a][k] for a, _ in ranges]) for k in parts[0]}


def red_five_delta(yd):
    """赤五并列对局：新旧两种配牌权重的配牌项差值 (受影响对局序号, (n, NSLOT, NVAL))，与复核脚本同一算法。"""
    from riichiskill.ms.luck import b5apply as BA
    from riichiskill.ms.luck import b5common as C5
    from riichiskill.ms.luck import b5net as BN
    gt = yd.gt
    amb, nk = RM.ambiguous_games(yd.yc, gt["keep"] & (gt["era"] == 0))
    aff = np.flatnonzero(amb)
    dacc = np.zeros((len(aff), C5.NSLOT, C5.NVAL))
    for G in (0, 1):
        sub = aff[gt["fold"][aff] == G]
        if not len(sub):
            continue
        vf, pts_fn, _ = BN.load_fold_nets(1 - G, set())
        ones = np.ones(yd.n_games, bool)
        kw = dict(cats=("deal",), twin=False, cells=False, workers=5)
        with RM._NoAmbiguity():
            ro = BA.apply_games(yd, vf, pts_fn, sub, ones, ones, **kw)
        rn = BA.apply_games(yd, vf, pts_fn, sub, ones, ones, **kw)
        dacc[np.searchsorted(aff, sub)] = rn["acc"] - ro["acc"]
    return aff, dacc, nk


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    global _TILT
    # 开发期常数（授权之前取）
    rpart = JL.start_rank_part()
    ppart = EX.start_pts_means().copy()
    _TILT = RE.load_kan_tilt("jade")
    ctx = M.authorize_sealed_majsoul_only()
    beta = ctx["b1_coef"]["coefficients"]["jade"]["C"]["beta"]
    fmt_summary = json.loads((M.SEALED / "catalog_summary.json").read_text(encoding="utf-8"))
    active = M.stage_replay(fmt_summary, procs=3)
    M.stage_feats(active, procs=10)
    from riichiskill.ms.luck import b5common as C5
    from riichiskill.ms.luck import b5data as BD
    rows = []
    for year in (2026, 2025):
        t0 = time.time()
        yd = BD.B5Year(year, need_feats=True)
        o = reconstruct_year(yd)
        gt = yd.gt
        keep = gt["keep"].astype(bool)
        st = o["b_status"]
        M.note(f"MS-FINAL 封存 jade-{year}：{yd.n_games:,} 局（keep {int(keep.sum()):,}），重建状态 " +
               ", ".join(f"{RE.STATUS_NAMES[s]} {int((keep & (st == s)).sum()):,}" for s in range(8) if (keep & (st == s)).any()) +
               f"，{time.time() - t0:.0f}s")
        ok = keep & (st <= RE.OK_ENUM)
        idx = np.flatnonzero(ok)
        gid = np.char.decode(gt["game_id"].astype("S48"), "ascii")
        pre_rank = gt["pre_rank"][idx].astype(np.int64)
        pre_pts = gt["pre_pts"][idx].astype(np.int64)
        ytr = -((-(pre_pts - 25000)) // 1000) + W[np.clip(pre_rank, 1, 4) - 1]
        of = pl.DataFrame(dict(game_id=np.repeat(gid[idx], 4), seat=np.tile(np.arange(4, dtype=np.int8), len(idx)),
                               fold=np.repeat(gt["fold"][idx].astype(np.int8), 4), yf=o["b_ey"][idx].reshape(-1), vf=o["b_vy"][idx].reshape(-1),
                               ytr=ytr.reshape(-1).astype(np.float64), gi=np.repeat(idx, 4)))
        lf = JL.luck_frame(str(C5.run_dir("corrections") / f"B1_jade_{year}.parquet"), beta)
        j = of.join(lf, on=["game_id", "seat"], how="inner").sort(["gi", "seat"])
        # 赤五并列：新权重的配牌项差值（系数 1 的终局口径与系数 C 的截断口径各加各的）
        aff, dacc, nk = red_five_delta(yd)
        pos = np.searchsorted(aff, j["gi"].to_numpy())
        hit = (pos < len(aff)) & (aff[np.minimum(pos, len(aff) - 1)] == j["gi"].to_numpy())
        seat = j["seat"].to_numpy().astype(np.int64)
        Ld = {}
        for g in (0, 1):
            x = sum(dacc[:, C5.slot_id(0, g, 0, last)] for last in (0, 1))
            Rr, Pp = x[:, :16].reshape(-1, 4, 4), x[:, 16:]
            dR = np.zeros(j.height)
            dP = np.zeros(j.height)
            dR[hit] = np.einsum("nr,r->n", Rr[pos[hit], seat[hit]], W)
            dP[hit] = Pp[pos[hit], seat[hit]]
            Ld[g] = (dR, dP)
        Lc_fix = j["L_trunc_C"].to_numpy() + sum(beta[f"deal{g}_R"] * Ld[g][0] + beta[f"deal{g}_P"] * Ld[g][1] for g in (0, 1))
        fold = j["fold"].to_numpy().astype(np.int64)
        Ls = rpart[seat] + ppart[1 - fold, seat]
        cls_vals = {c: j["L_" + c].to_numpy().copy() for c in CLS}
        for g in (0, 1):
            cls_vals[f"deal{g}"] = cls_vals[f"deal{g}"] + Ld[g][0] + Ld[g][1]
        Lf = Ls + sum(cls_vals.values())
        j = j.with_columns(pl.Series("L_start", Ls), pl.Series("L_final", Lf), pl.Series("L_trunc_C", Lc_fix),
                           pl.col("game_id").hash(seed=7).alias("gkey"), *[pl.Series("L_" + c, cls_vals[c]) for c in CLS])
        sdir = M.SEALED / "ms_final"                        # 逐（对局，座位）结果只留在封存目录（WSL），供不可预测检验用
        sdir.mkdir(parents=True, exist_ok=True)
        j.select(["game_id", "seat", "gi", "yf", "vf", "L_final", "ytr", "L_trunc_C"]).write_parquet(sdir / f"jade_final_rows_{year}.parquet")
        r = JL.summarize(f"sealed {year}", j)
        r["red_five_games"] = int(len(aff))
        r["red_five_hands"] = int(nk)
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(OUT / "jade_vr_sealed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    M.note("MS-FINAL 封存部分完成")


if __name__ == "__main__":
    main()
