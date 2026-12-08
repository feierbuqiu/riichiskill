"""VAL-3a：把 66_timing.sh 的 TIME_* 结果文件里的用时与节点数写成 results/luck_big/summary/timing.csv，并删掉这些结果文件。"""
import csv
import glob
import json
import os

import numpy as np

from riichiskill.luck2 import common as C

BIG = os.path.expanduser("~/riichiskill/runs/luck_big")
NAMES = {"L0": "第 0 级（VAL-2 的 16 万参数网络，12 类）", "L1": "第 1 级（535 万参数类别网络，12 类，fp16）", "L1cls": "类别网络按 37 种牌精确求期望（同第 1 级的网络）",
         "L5cb": "第 5 级的类别网络（37 种牌）", "L2": "第 2 级（类别分支 + 候选头 37 种牌）", "L3": "第 3 级（类别分支 + 候选头，整个桌面输入）",
         "L4d": "第 4 级的配牌网络（只算配牌节点，2 个工作线程、节点批 2048）"}
rows = []
for p in sorted(glob.glob(os.path.join(BIG, "corr", "TIME_*_main_eval_2023.npz"))):
    key = os.path.basename(p)[len("TIME_"):].split("_main_eval")[0]
    st = json.loads(str(np.load(p)["stats"]))
    nd = st["nodes_draw"]
    sec = float(st["seconds"])
    rows.append([NAMES.get(key, key), st["games"], nd, st["nodes_ind"] + st["nodes_deal"], f"{sec:.1f}", f"{st['wait_for_kernel_seconds']:.1f}",
                 f"{sec / nd * 1e6:.2f}" if nd else "", f"{sec / st['games'] * 1000:.1f}"])
    os.remove(p)
out = C.RESULTS / "summary"
out.mkdir(parents=True, exist_ok=True)
with open(out / "timing.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["评价网络", "对局数", "摸牌节点", "指示牌与配牌节点", "用时秒", "其中等内核秒", "微秒/摸牌节点", "毫秒/对局"])
    w.writerows(rows)
for r in rows:
    print(r)
