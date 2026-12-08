#!/usr/bin/env python
"""CORE-6：整山检验的校准与阴性对照。

校准：用独立的均匀随机牌山（numba 的 np.random，固定种子）重复 R 次，每次 N 局，走与真数据完全相同的 WallTables 与 headline 检验；
      零假设下各检验的 p 值应当服从 U(0,1)（KS 检验 + 小于 0.01 / 0.05 的比例）。
阴性对照：错误的洗牌（每个位置与任意位置交换，已知有偏）N 局，检验应当拒绝。

用法：python scripts/wall/32_uniformity_montecarlo.py [--reps 24] [--n 400000] [--procs 3] [--naive-n 2000000]
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import sys
import time

import numpy as np
from scipy import stats as sps

from riichiskill.wall.tabulate import WallTables, naive_walls, random_walls
from riichiskill.wall.uniform_report import headline

ROOT = __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../.."))
OUT = os.path.join(ROOT, "results/wall_checks")
PROGRESS = os.path.join(ROOT, "progress/CORE-6.txt")
CH = 200_000


def note(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    try:
        with open(PROGRESS, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def tables_for(kind: str, n: int, seed: int) -> WallTables:
    t = WallTables()
    rng = np.random.default_rng(seed)
    for lo in range(0, n, CH):
        m = min(CH, n - lo)
        w = np.zeros((m + 3, 136), np.uint8)
        (random_walls if kind == "random" else naive_walls)(m + 3, seed * 1000 + lo // CH, w)
        game = (np.arange(lo, lo + m + 3) // 11).astype(np.int64)
        t.add(w[:m], rng.integers(0, 4, m), rng.integers(0, 6, m), rng.integers(0, 6, m), game[:m], ext_walls=w,
              ext_game=game)
    return t


def work(args):
    kind, n, seed = args
    t0 = time.time()
    t = tables_for(kind, n, seed)
    return kind, seed, headline(t), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--n", type=int, default=400_000)
    ap.add_argument("--naive-n", type=int, default=2_000_000)
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    if a.procs > 3:
        sys.exit("最多 3 个进程")
    # 预热编译
    tables_for("random", 2000, 1)
    jobs = [("random", a.n, 7000 + i) for i in range(a.reps)] + [("naive", a.naive_n, 99)]
    note(f"montecarlo: {a.reps} 次均匀随机牌山 × {a.n} 局；阴性对照 {a.naive_n} 局；进程数 {a.procs}")
    res = {"random": [], "naive": []}
    with mp.get_context("fork").Pool(a.procs) as pool:
        for kind, seed, rows, sec in pool.imap_unordered(work, jobs):
            res[kind].append(rows)
            note(f"montecarlo: {kind} 种子 {seed} 完成，耗时 {sec:.0f} 秒")
    names = [r["name"] for r in res["random"][0]]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "uniformity_montecarlo_calibration.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "n_reps", "n_walls_each", "min_p", "mean_p", "max_p", "frac_p_lt_0.05", "frac_p_lt_0.01", "ks_p_vs_uniform"])
        for nm in names:
            ps = np.array([next(r for r in rows if r["name"] == nm)["p"] for rows in res["random"]])
            ps = ps[~np.isnan(ps)]
            ks = sps.kstest(ps, "uniform").pvalue
            w.writerow([nm, len(ps), a.n, f"{ps.min():.4g}", f"{ps.mean():.4g}", f"{ps.max():.4g}", f"{(ps < 0.05).mean():.3f}",
                        f"{(ps < 0.01).mean():.3f}", f"{ks:.4g}"])
    with open(os.path.join(OUT, "uniformity_negative_control.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["test", "stat", "df", "p", "note"])
        for r in res["naive"][0]:
            w.writerow([r["name"], f"{r['stat']:.6g}", r["df"], f"{r['p']:.4g}", r["note"]])
    note("montecarlo: 完成，csv 在 results/wall_checks/uniformity_montecarlo_calibration.csv 与 uniformity_negative_control.csv")


if __name__ == "__main__":
    main()
