"""VAL-3a 第 0、1 级（VAL-2 的特征）：抽取训练样本（摸牌、指示牌、配牌三类节点），每年一个文件。

用法：run.sh 30_extract.py [--years 2009-2022] [--draw-frac 0.02] [--ind-frac 0.25] [--deal-frac 0.25] [--procs 5] [--force]
输出：~/riichiskill/runs/luck_big/samples/{train,val}_<年>.npz
  训练文件只含非验证集对局，验证文件只含验证集对局（对局编号哈希，约 5%）。样本按事件下标（摸牌）或小局行号（指示牌、配牌）的哈希确定性地抽取。
  记录里只有内核的整数输出和小局行号；训练目标（小局结束与开局的 G 值之差）在训练时按所用的 G 模型从 G 值表里取。
断点续做：已有文件的年份跳过。
"""
import argparse
import multiprocessing as mp
import os
import time

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2.prep import YearData, run_chunk


def _hash_rows(x: np.ndarray, salt: int) -> np.ndarray:
    z = (x.astype(np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    z ^= z >> np.uint64(29)
    z *= np.uint64(0xBF58476D1CE4E5B9)
    return ((z >> np.uint64(40)) & np.uint64(0xFFFF)).astype(np.int64)


def year_task(job):
    year, draw_frac, ind_frac, deal_frac, force = job
    outdir = C.run_dir("samples")
    pt, pv = outdir / f"train_{year}.npz", outdir / f"val_{year}.npz"
    if pt.exists() and pv.exists() and not force:
        return year, "skip", 0.0
    t0 = time.time()
    yd = YearData(year)
    q_draw = int(round(draw_frac * 65536))
    keys = ["d_ctx", "d_act", "d_krow", "d_leak", "i_ctx", "i_inc", "i_tile", "i_krow", "i_ev", "l_ctx", "l_kdeal", "l_krow"]
    acc = {"train": {k: [] for k in keys}, "val": {k: [] for k in keys}}
    for gi0, gi1 in yd.chunk_ranges(1500):
        out = run_chunk(yd, gi0, gi1, sample_q=q_draw, seed=1000 + year)
        assert out["status"] == 0
        isval = yd.gt["val"]
        kgame = out["k_game"]
        # 摸牌节点
        dg = np.searchsorted(yd.g["kyoku_lo"], out["d_krow"], side="right") - 1
        dval = isval[dg]
        ig = np.searchsorted(yd.g["kyoku_lo"], out["i_krow"], side="right") - 1
        ival = isval[ig]
        sel_i = (_hash_rows(out["i_krow"].astype(np.int64) * 8 + (out["i_ev"] >= 0), 7 + year) < int(ind_frac * 65536))
        # 配牌：每个小局一个（开局指示牌节点）
        is_open = out["i_ev"] < 0
        sel_l = is_open & (_hash_rows(out["i_krow"].astype(np.int64), 91 + year) < int(deal_frac * 65536))
        inc_act = out["i_inc"][np.arange(out["ni"]), out["i_tile"].astype(np.int64)]
        for tag, dm, im in (("train", ~dval, ~ival), ("val", dval, ival)):
            a = acc[tag]
            a["d_ctx"].append(out["d_ctx"][dm])
            a["d_act"].append(out["d_act"][dm])
            a["d_krow"].append(out["d_krow"][dm])
            a["d_leak"].append(out["d_leak"][dm])
            m = im & sel_i
            a["i_ctx"].append(out["i_ctx"][m])
            a["i_inc"].append(inc_act[m])
            a["i_tile"].append(out["i_tile"][m])
            a["i_krow"].append(out["i_krow"][m])
            a["i_ev"].append(out["i_ev"][m])
            m2 = im & sel_l
            a["l_ctx"].append(out["i_ctx"][m2])
            a["l_kdeal"].append(out["k_deal"][out["i_krow"][m2] - out["k_lo"]])
            a["l_krow"].append(out["i_krow"][m2])
    for tag, path in (("train", pt), ("val", pv)):
        a = acc[tag]
        np.savez(path, **{k: np.concatenate(v) for k, v in a.items()})
    return year, "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2009-2022")
    ap.add_argument("--draw-frac", type=float, default=0.02)
    ap.add_argument("--ind-frac", type=float, default=0.25)
    ap.add_argument("--deal-frac", type=float, default=0.25)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    years = [y for y in range(lo, hi + 1)]
    t0 = time.time()
    jobs = [(y, a.draw_frac, a.ind_frac, a.deal_frac, a.force) for y in reversed(years)]
    with mp.get_context("fork").Pool(min(a.procs, 6)) as pool:
        for y, st, dt in pool.imap_unordered(year_task, jobs):
            C.note(f"extract {y}: {st} ({dt:.0f} s)", progress=False)
    C.note(f"30_extract 完成：{years[0]}–{years[-1]}，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
