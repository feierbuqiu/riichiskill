"""VAL-3a：在验证样本（训练期里留出的对局，网络没有训练过）上给出各摸牌网络的方差缩减量（gain）与最优 β、代理方差比。

用法：run.sh 64_val_gain.py --set main --nets LCcb_d125,LCcb_d250,L1cls --state L2 [--nmax 400000] [--out results/luck_big/LC/val_gain_main.csv]
  gain = 2·E[uL] − E[L²]（β = 1，每个摸牌节点×座位，平均顺位尺度），gain_opt = E[uL]²/E[L²]，beta_opt = E[uL]/E[L²]，
  proxy_ratio = 1 − 493·gain/1.25（整局方差比的粗略估计，只用来比较网络；正式数字来自评价期）。
  学习曲线里用均方误差选模型的网络（LCcb_*）训练记录里没有 gain，用这个脚本补上；所有点用同一批验证样本（前 nmax 个）。
"""
import argparse
import csv
import time

import torch

from riichiskill.luck2 import common as C
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import train3 as T3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--nets", required=True)
    ap.add_argument("--state", default="L2", choices=["L2", "L3"])
    ap.add_argument("--nmax", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    vblk = T3.load_val("draw", list(cfg["train"]), cfg["G"])
    rows = []
    for nm in a.nets.split(","):
        t0 = time.time()
        path = C.run_dir("nets", nm, a.set) / "draw.pt"
        if not path.exists():
            C.note(f"64_val_gain {a.set} {nm}: 没有网络文件，跳过", progress=False)
            continue
        net = N3.load_net3(str(path), T3.DEV)
        r = T3.evaluate_gain(net, vblk, a.state, nmax=a.nmax)
        rows.append([nm, r["gain"], r["gain_opt"], r["beta_opt"], r["proxy_ratio"], r["rms_L"], len(vblk["y"]) if a.nmax is None else min(a.nmax, len(vblk["y"]))])
        C.note(f"64_val_gain {a.set} {nm}：gain {r['gain']:.4e}，上界 {r['gain_opt']:.4e}，最优 β {r['beta_opt']:.3f}，代理方差比 {r['proxy_ratio']:.4f}，"
               f"{time.time() - t0:.0f} 秒", progress=False)
        del net
        torch.cuda.empty_cache()
    out = a.out or str(C.RESULTS / "LC" / f"val_gain_{a.set}.csv")
    C.RESULTS.joinpath("LC").mkdir(parents=True, exist_ok=True)
    old = {}
    try:
        with open(out, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                old[r["网络"]] = r
    except FileNotFoundError:
        pass
    for r in rows:
        old[r[0]] = {"网络": r[0], "gain": f"{r[1]:.4e}", "gain上界(最优β)": f"{r[2]:.4e}", "最优β": f"{r[3]:.3f}", "代理方差比": f"{r[4]:.4f}",
                     "修正项均方根": f"{r[5]:.5f}", "验证样本数": r[6]}
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["网络", "gain", "gain上界(最优β)", "最优β", "代理方差比", "修正项均方根", "验证样本数"])
        w.writeheader()
        for k in sorted(old):
            w.writerow(old[k])
    C.note(f"64_val_gain 完成：{out}")


if __name__ == "__main__":
    main()
