#!/usr/bin/env python
"""MS-2 对照组：在天凤的重放缓存（~/riichiskill/replay/<年份>/，只读）上做同一套细分层累计（杠宝牌两种放法、精确巡目×相对座位、
庄家第一张摸牌、开局配牌、开局宝牌指示牌），用来和雀魂并排。

每个年份是一个断点：~/riichiskill/ms/runs/ms2/fine_tenhou/tenhou-<年份>.npz/.json 都在 → 跳过（--force 重做）。
json 里有对账：细分层合回 CORE-1 的 225 个格子后与引擎内置的 ACC 逐项比较（O 必须逐项相等）；
并把全部年份合计的 O 与 CORE-1 发布的 results/replay_checks/calibration_cell_tile.csv 逐格逐牌比较（脚本 23 的 report 阶段做）。
最多 --procs 个进程（默认 5）；天凤缓存只读，不改任何天凤文件。

用法：bash py.sh 25_tenhou_fine.py [--years 2018,2019] [--procs 5] [--force] [--limit-games N] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

from riichiskill.ms.replay import common as CM
from riichiskill.ms.replay import fine as FN
from riichiskill.ms.replay import tenhou_fine as TF

OUT_DIR = os.path.join(CM.RUNS, "fine_tenhou")
OUT = {"dir": OUT_DIR}


def paths(year):
    base = os.path.join(OUT["dir"], f"tenhou-{year}")
    return base + ".npz", base + ".json"


def work(args):
    year, limit = args
    res = TF.run_year(year, limit_games=limit, progress=lambda m: CM.note("25_tenhou_fine: " + m, False))
    acc = res["acc"]
    cells = FN.to_cells(acc["all"].sum(axis=0))
    eng = res["engine_acc"]
    k0 = FN.kan_to_cells(acc["kan"], 0)
    k1 = FN.kan_to_cells(acc["kan"], 1)
    sl = slice(2 * 45, 4 * 45)
    meta = dict(
        room="tenhou", year=year, games=res["games"], kyoku=res["kyoku"], sink_rows=res["nodes"],
        kyoku_without_open_row=res["kyoku_without_open_row"], stats=[int(x) for x in acc["stats"]],
        engine_error_games=res["engine_error_games"],
        max_abs_diff_O=float(np.abs(cells[0] - eng[0]).max()),
        max_rel_diff_E=float(np.max(np.abs(cells[1] - eng[1]) / np.maximum(1.0, np.abs(eng[1])))),
        max_rel_diff_V=float(np.max(np.abs(cells[2] - eng[2]) / np.maximum(1.0, np.abs(eng[2])))),
        kan_max_abs_diff_O_vs_engine=float(np.abs(k0[0][sl] - eng[0][sl]).max()),
        kan_max_rel_diff_E_vs_engine=float(np.max(np.abs(k0[1][sl] - eng[1][sl]) / np.maximum(1.0, np.abs(eng[1][sl])))),
        kan_max_rel_diff_V_vs_engine=float(np.max(np.abs(k0[2][sl] - eng[2][sl]) / np.maximum(1.0, np.abs(eng[2][sl])))),
        kan_O_diff_between_placements=float(np.abs(k1[0] - k0[0]).max()),
        kan_pairs=int(acc["stats"][FN.ST_PAIRS]), kan_dora_alone=int(acc["stats"][FN.ST_KD_ALONE]),
        rinshan_alone=int(acc["stats"][FN.ST_R_ALONE]), kan_pair_vector_mismatch=int(acc["stats"][FN.ST_PAIR_MISMATCH]),
        nodes_engine=int(res["engine_nc"].sum()), nodes_fine=int(round(float(acc["all"][..., 0, :].sum()))),
        hand_cells=int(acc["hand_cnt"].sum()), n_kyoku=int(acc["n_kyoku_month"].sum()),
        games_era=[int(x) for x in acc["n_game_era"]], kyoku_era=[int(x) for x in acc["n_kyoku_era"]],
        t_total=res["t_total"], t_kernel=res["t_kernel"], t_agg=res["t_agg"])
    npz, js = paths(year)
    os.makedirs(OUT["dir"], exist_ok=True)
    np.savez_compressed(npz + ".tmp.npz", engine_acc=eng, **acc)
    os.replace(npz + ".tmp.npz", npz)
    with open(js + ".tmp", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(js + ".tmp", js)
    return year, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="all")
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit-games", type=int, default=None)
    ap.add_argument("--out-dir", default=OUT_DIR)
    a = ap.parse_args()
    OUT["dir"] = os.path.expanduser(a.out_dir)
    years = list(range(2009, 2025)) if a.years == "all" else [int(y) for y in a.years.split(",")]
    sizes = {}
    for y in years:
        with open(os.path.join(os.path.expanduser("~/riichiskill/replay"), str(y), "meta.json"), encoding="utf-8") as f:
            sizes[y] = int(json.load(f)["events"])
    todo = [y for y in years if a.force or not os.path.exists(paths(y)[1])]
    todo.sort(key=lambda y: -sizes[y])
    if not todo:
        CM.note("25_tenhou_fine: 无事可做")
        return
    CM.note(f"25_tenhou_fine: 待处理 {len(todo)} 个年份：{todo}，进程数 {min(a.procs, len(todo))}")
    os.makedirs(OUT["dir"], exist_ok=True)
    TF.run_year(todo[-1], limit_games=50)                       # 预热编译
    ctx = mp.get_context("fork")
    t0 = time.time()
    with ctx.Pool(min(a.procs, len(todo))) as pool:
        for year, m in pool.imap_unordered(work, [(y, a.limit_games) for y in todo], chunksize=1):
            CM.note(f"25_tenhou_fine: 天凤 {year} 完成：对局 {m['games']}，小局 {m['kyoku']}，节点行 {m['sink_rows']}，"
                    f"引擎出错对局 {m['engine_error_games']}，与引擎累计的 O 最大差 {m['max_abs_diff_O']:.3g}，"
                    f"杠宝牌与岭上牌成对 {m['kan_pairs']}，耗时 {m['t_total']:.0f} 秒")
    CM.note(f"25_tenhou_fine: 全部完成，总耗时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    sys.exit(main())
