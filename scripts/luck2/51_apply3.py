"""VAL-3a 第 2 级起：把训练好的估值网络（摸牌 CandNet3，指示牌 / 配牌可为旧式 CandNet 或第 4 级的新网络）用在整年的对局上。

用法：run.sh 51_apply3.py --level L2|L3|L4|... --set main|rep --pass val|eval [--years 2023-2024] [--plant none|badcnt|leak|sign]
                           [--subset 20000] [--tag 名字] [--null-twin] [--fallback-level L1] [--draw-state L2|L3]
  --draw-state：摸牌网络的节点状态向量（L2 只用 ctx 特征；L3 起全部桌面信息），默认等于 --level（L4、学习曲线、集成要显式给 L3）
  --fallback-level：本级目录里没有 ind.pt / deal.pt 时，从该级目录读取（第 2、3 级沿用第 1 级的指示牌与配牌网络）
输出：~/riichiskill/runs/luck_big/corr/<tag>_<年>.npz，格式同 50_apply.py（tag 默认 <级>_<集合>_<val|eval>）。已有文件的年份跳过。
"""
import argparse
import json
import os
import time

import numpy as np
import torch

# 与训练脚本相同：RS_GPU_FRACTION 给本进程的显存设上限。同一块显卡上总显存接近 8 GB 时（含 Windows 一侧占用）所有进程会慢到约 1/1000，
# 评价推断不设上限时曾占到 4 GB（缓存块碎片），所以与训练并行跑时要设上限。
if os.environ.get("RS_GPU_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["RS_GPU_FRACTION"]))

from riichiskill.luck2 import common as C
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT
from riichiskill.luck2.apply3 import apply_year3
from riichiskill.luck2.prep import YearData

DEV = "cuda"


def _load_any(path: str):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if "cls" in d:
        return N3.load_net3(path, DEV), True
    return NT.load_net(path, DEV), False


def load_vf3(level: str, set_name: str, fallback: str | None, draw_state: str, leak: bool = False) -> N3.ValueFunction3:
    d = C.run_dir("nets", level, set_name)
    draw = N3.load_net3(str(d / ("draw_leak.pt" if leak else "draw.pt")), DEV)

    def find(name):
        if (d / name).exists():
            return d / name
        if fallback:
            p = C.run_dir("nets", fallback, set_name) / name
            if p.exists():
                C.note(f"{level} {set_name}: {name} 取自 {fallback}", progress=False)
                return p
        raise FileNotFoundError(f"{d / name}（回退级 {fallback}）")
    ind, ind_new = _load_any(str(find("ind.pt")))
    deal, deal_new = _load_any(str(find("deal.pt")))
    old = NT.ValueFunction(None, ind if not ind_new else None, deal if not deal_new else None, DEV, half=True)    # 与第 1 级的评价（--half）同一口径
    return N3.ValueFunction3(draw, ind, deal, level=draw_state, ind_new=ind_new, deal_new=deal_new, leak=leak, device=DEV, old=old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L2")
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--pass", dest="which", default="eval", choices=["val", "eval"])
    ap.add_argument("--years", default=None)
    ap.add_argument("--plant", default="none", choices=["none", "badcnt", "leak", "sign"])
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--null-twin", action="store_true")
    ap.add_argument("--fallback-level", default=None)
    ap.add_argument("--draw-state", default=None, choices=["L2", "L3"])
    ap.add_argument("--cats", default="deal,ind,draw")
    ap.add_argument("--node-batch", type=int, default=16384)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    if a.years:
        lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
        years = list(range(lo, hi + 1))
    else:
        years = list(cfg["eval"] if a.which == "eval" else cfg["train"])
    tag = a.tag or f"{a.level}_{a.set}_{a.which}"
    draw_state = a.draw_state or ("L2" if a.level == "L2" else "L3")
    vf = load_vf3(a.level, a.set, a.fallback_level, draw_state, leak=a.plant == "leak")
    outdir = C.run_dir("corr")
    cats = tuple(a.cats.split(","))
    t0 = time.time()
    for y in years:
        p = outdir / f"{tag}_{y}.npz"
        if p.exists() and not a.force:
            continue
        yd = YearData(y)
        sel = yd.gt["val"].copy() if a.which == "val" else np.ones(yd.n_games, bool)
        if a.subset:
            idx = np.nonzero(sel & yd.gt["keep"])[0][:a.subset]
            sel = np.zeros(yd.n_games, bool)
            sel[idx] = True
        res = apply_year3(yd, vf, sel, plant=None if a.plant == "none" else a.plant, workers=a.workers, log=lambda m: C.note(m, progress=False),
                          null_twin=a.null_twin, cats=cats, node_batch=a.node_batch)
        st = res.pop("stats")
        np.savez(p, stats=json.dumps(st), **res)
        C.note(f"51_apply3 {tag} {y}: 对局 {st['games']}，摸牌节点 {st['nodes_draw']}，指示牌节点 {st['nodes_ind']}，配牌节点 {st['nodes_deal']}，"
               f"用时 {st['seconds']} 秒（等内核 {st['wait_for_kernel_seconds']} 秒）", progress=False)
    C.note(f"51_apply3 {tag} 完成，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
