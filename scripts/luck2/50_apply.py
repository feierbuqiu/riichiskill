"""VAL-3a 第 0 级：把训练好的估值网络用在整年的对局上，得到每个小局的配牌、指示牌、摸牌修正项（里宝与起家见 20_ura.py / stats）。

用法：run.sh 50_apply.py --level L0 --set main|rep --pass val|eval [--years 2023-2024] [--net base|random|leak]
                         [--plant none|badcnt|leak|sign] [--subset 20000] [--tag 名字]
  --pass eval：评价期（main 为 2023–2024，rep 为 2021–2022）全部对局；--pass val：训练期年份里的验证集对局（用来拟合各类的缩放系数）
  --subset N：每年只取缓存顺序里前 N 个保留的对局（植入错误对照用）
  --plant：植入错误（badcnt 他家手牌当作未见牌；leak 摸牌网络看到下一次摸牌；leaknow 摸牌网络看到这一次要摸的牌的类别；sign 摸牌项符号取反）
输出：~/riichiskill/runs/luck_big/corr/<tag>_<年>.npz（tag 默认 <级>_<集合>_<val|eval>）（rows、deal、ind、draw、格子累计量、相邻节点乘积累计量、统计）
断点续做：已有文件的年份跳过。
"""
import argparse
import json
import time

import numpy as np
import torch

from riichiskill.luck2 import common as C
from riichiskill.luck2 import nets as NT
from riichiskill.luck2.apply import apply_year
from riichiskill.luck2.prep import YearData

DEV = "cuda"


def load_vf(level: str, set_name: str, kind: str, half: bool = False) -> NT.ValueFunction:
    d = str(C.run_dir("nets", level, set_name))
    if kind == "random":
        return NT.ValueFunction(NT.random_net("draw", 1), NT.random_net("ind", 2), NT.random_net("deal", 3), DEV, half)
    draw = NT.load_net(f"{d}/draw_{kind}.pt" if kind in ("leak", "leaknow") else f"{d}/draw.pt", DEV)
    return NT.ValueFunction(draw, NT.load_net(f"{d}/ind.pt", DEV), NT.load_net(f"{d}/deal.pt", DEV), DEV, half)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--pass", dest="which", default="eval", choices=["val", "eval"])
    ap.add_argument("--years", default=None)
    ap.add_argument("--net", default="base", choices=["base", "random", "leak"])
    ap.add_argument("--plant", default="none", choices=["none", "badcnt", "leak", "leaknow", "sign"])
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--null-twin", action="store_true", help="同时累计零假设孪生的格子统计（只用于没有植入错误的运行）")
    ap.add_argument("--half", action="store_true", help="网络前向用半精度（第 1 级起的大网络；概率加权求和仍是单精度）")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    if a.years:
        lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
        years = list(range(lo, hi + 1))
    else:
        years = list(cfg["eval"] if a.which == "eval" else cfg["train"])
    tag = a.tag or f"{a.level}_{a.set}_{a.which}"
    vf = load_vf(a.level, a.set, a.plant if a.plant in ("leak", "leaknow") else a.net, a.half)
    outdir = C.run_dir("corr")
    t0 = time.time()
    for y in years:
        p = outdir / f"{tag}_{y}.npz"
        if p.exists() and not a.force:
            continue
        yd = YearData(y)
        if a.which == "val":
            sel = yd.gt["val"].copy()
        else:
            sel = np.ones(yd.n_games, bool)
        if a.subset:
            idx = np.nonzero(sel & yd.gt["keep"])[0][:a.subset]
            sel = np.zeros(yd.n_games, bool)
            sel[idx] = True
        res = apply_year(yd, vf, sel, plant=None if a.plant == "none" else a.plant, workers=a.workers, log=C.note,
                         null_twin=a.null_twin)
        st = res.pop("stats")
        np.savez(p, stats=json.dumps(st), **res)
        C.note(f"50_apply {tag} {y}: 对局 {st['games']}，摸牌节点 {st['nodes_draw']}，指示牌节点 {st['nodes_ind']}，配牌节点 {st['nodes_deal']}，"
               f"用时 {st['seconds']} 秒（等内核 {st['wait_for_kernel_seconds']} 秒）", progress=False)
    C.note(f"50_apply {tag} 完成，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
