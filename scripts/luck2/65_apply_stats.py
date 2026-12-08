"""VAL-3a：把评价推断的用时与节点数从 corr/<级>_<集合>_<val|eval>_<年>.npz 抄进 results/luck_big/<级>/apply_stats.csv。
（npz 文件占磁盘，各级做完检验后会删掉旧级的 npz；90_summary.py 的推断用时在 npz 已删时读这张表。）

用法：run.sh 65_apply_stats.py --levels L0,L1
  子集版评价的标签是 LC_<级>_<集合>_<段>（99_run_sub.sh），一并抄入（“标签”列区分）。
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

from riichiskill.luck2 import common as C

BIG = os.path.expanduser("~/riichiskill/runs/luck_big")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", required=True)
    a = ap.parse_args()
    for L in a.levels.split(","):
        rows = []
        for p in sorted(glob.glob(os.path.join(BIG, "corr", f"{L}_*_*_*.npz")) + glob.glob(os.path.join(BIG, "corr", f"LC_{L}_*_*_*.npz"))):
            m = re.match(rf"((?:LC_)?{re.escape(L)}_(main|rep)_(val|eval))_(\d{{4}})\.npz$", os.path.basename(p))
            if not m:
                continue
            st = json.loads(str(np.load(p)["stats"]))
            rows.append([m.group(2), m.group(3), int(m.group(4)), st.get("games"), st.get("nodes_draw"), st.get("nodes_ind"),
                         st.get("nodes_deal"), st.get("seconds"), st.get("wait_for_kernel_seconds"), m.group(1)])
        if not rows:
            print(f"{L}: 没有 npz，跳过")
            continue
        d = C.RESULTS / L
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "apply_stats.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["集合", "段", "年", "对局数", "摸牌节点", "指示牌节点", "配牌节点", "用时秒", "等内核秒", "标签"])
            w.writerows(rows)
        print(f"{L}: {len(rows)} 个 npz → {d / 'apply_stats.csv'}")


if __name__ == "__main__":
    main()
