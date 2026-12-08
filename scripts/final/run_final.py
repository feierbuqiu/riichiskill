# -*- coding: utf-8 -*-
"""MS-FINAL 全量运行：
  A：新格式（A 通道，王座之间 2019–2024 与玉之间 2019–2020）同时跑 x（用记录的杠宝牌与里宝）与 b（当作未知）两种模式，用来核对；
  B：旧格式（B 通道，玉之间 2019–2024）跑 b 模式，得到重建的终局成绩。
逐（对局，座位）的结果写在 WSL 的 ~/riichiskill/ms/runs/final/<通道>_<房间>_<年>.npz，不进项目文件夹。
用法：python run_final.py A|B [年份 ...] [--procs N]"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from riichiskill.ms.final import reconstruct as R
from riichiskill.ms.luck import b5data as BD
from riichiskill.replay import consts as RC

OUT = os.path.expanduser("~/riichiskill/ms/runs/final")
PROG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "progress", "MS-FINAL.txt")
_YD = _TRI = _MODES = _W = _TILT = None


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(PROG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _work(rng):
    a, b = rng
    return a, R.reconstruct_chunk(_YD, a, b, np.arange(a, b), modes=_MODES, w=_W, triples=_TRI, kan_tilt=_TILT)


def run_year(channel: str, room: str, year: int, procs: int, chunk: int = 2000) -> str:
    global _YD, _TRI, _MODES, _W, _TILT
    _TILT = R.load_kan_tilt(room)
    path = os.path.join(OUT, f"{channel}_{room}_{year}.npz")
    if os.path.exists(path):
        log(f"{channel} {room} {year}: 已有 {path}，跳过")
        return path
    t0 = time.time()
    _YD = BD.open_year(channel, room, year, need_feats=True)
    _TRI = R.triple_rows(_YD.yc)
    _MODES = ("x", "b") if channel == "A" else ("b",)
    _W = R.W_THRONE if room == "throne" else R.W_JADE
    n = _YD.n_games
    ranges = [(a, min(n, a + chunk)) for a in range(0, n, chunk)]
    parts = {}
    with mp.get_context("fork").Pool(procs) as pool:
        for a, o in pool.imap_unordered(_work, ranges):
            parts[a] = o
    out = {k: np.concatenate([parts[a][k] for a, _ in ranges]) for k in parts[0]}
    gt = _YD.gt
    out["keep"] = gt["keep"].astype(bool)
    out["fold"] = gt["fold"]
    out["game_id"] = gt["game_id"]
    if channel == "A":
        out["true_pts"] = gt["pts"].astype(np.int32)
        out["true_ranks"] = np.where(out["keep"][:, None], gt["ranks"].astype(np.int8) + 1, 0).astype(np.int8)
        out["pre_rank"] = _YD.pre_rank.astype(np.int8)
        out["pre_pts"] = np.where(np.isfinite(_YD.pre_pts), _YD.pre_pts, 0).astype(np.int32)
        out["use"] = _YD.use.astype(bool)
        last = _YD.g["kyoku_hi"].astype(np.int64) - 1
        dsum = np.zeros((n, 4), np.int32)
        has = _YD.g["kyoku_hi"] > _YD.g["kyoku_lo"]
        step = 200000
        for a in range(0, n, step):
            b = min(n, a + step)
            m = np.flatnonzero(has[a:b]) + a
            if len(m):
                lo, hi = int(last[m].min()), int(last[m].max()) + 1
                kh = _YD.yc.kyoku_headers(lo, hi)
                dsum[m] = kh[last[m] - lo, RC.KH_DSUM0:RC.KH_DSUM0 + 4]
        out["true_delta"] = dsum
    else:
        out["pre_rank"] = gt["pre_rank"].astype(np.int8)
        out["pre_pts"] = gt["pre_pts"].astype(np.int32)
        out["use"] = gt["keep"].astype(bool)
    os.makedirs(OUT, exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, path)
    st = out["b_status"][out["keep"]]
    log(f"{channel} {room} {year}: {n:,} 局（keep {int(out['keep'].sum()):,}），b 状态 " +
        ", ".join(f"{R.STATUS_NAMES[s]} {int((st == s).sum()):,}" for s in range(8) if (st == s).any()) + f"，{time.time() - t0:.0f}s")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("channel", choices=["A", "B"])
    ap.add_argument("years", nargs="*", type=int)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    if a.channel == "A":
        jobs = [("throne", y) for y in (a.years or range(2019, 2025))] + [("jade", y) for y in (a.years or (2019, 2020)) if y in (2019, 2020)]
    else:
        jobs = [("jade", y) for y in (a.years or range(2019, 2025))]
    for room, y in jobs:
        run_year(a.channel, room, y, a.procs)


if __name__ == "__main__":
    main()
