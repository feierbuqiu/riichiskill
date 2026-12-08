"""VAL-3a 第 5 级：把若干个独立训练的摸牌网络（不同种子、同样的配方）合成平均网络，并在验证样本上给出各成员与平均网络的方差缩减代理值。

用法：run.sh 42_ensemble.py --set main|rep --members L3,L5_s1,L5_s2 --out L5 [--state L3]
  成员取自 nets/<名字>/<集合>/draw.pt；平均网络存成 nets/<out>/<集合>/draw.pt（类 EnsembleNet3）与 draw_curve.json（成员清单、参数量、训练样本数、
  训练用时合计、验证代理值）。平均仍满足每个候选的输出行和、列和为 0，所以修正项的期望仍为 0。
"""
import argparse
import json
import time

import torch

from riichiskill.luck2 import common as C
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import train3 as T3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--members", required=True)
    ap.add_argument("--out", default="L5")
    ap.add_argument("--state", default="L3", choices=["L2", "L3"])
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    names = a.members.split(",")
    nets, infos = [], []
    for nm in names:
        d = C.run_dir("nets", nm, a.set)
        nets.append(N3.load_net3(str(d / "draw.pt"), T3.DEV))
        with open(d / "draw_curve.json", encoding="utf-8") as f:
            infos.append(json.load(f))
    vblk = T3.load_val("draw", list(cfg["train"]), cfg["G"])
    rows = []
    for nm, net in zip(names, nets):
        r = T3.evaluate_gain(net, vblk, a.state)
        rows.append((nm, r))
        C.note(f"42_ensemble {a.set} 成员 {nm}：gain {r['gain']:.4e}，最优 β {r['beta_opt']:.3f}，代理方差比 {r['proxy_ratio']:.4f}", progress=False)
    ens = N3.EnsembleNet3([n for n in nets]).to(T3.DEV).eval()
    r = T3.evaluate_gain(ens, vblk, a.state)
    C.note(f"42_ensemble {a.set} 平均网络（{len(nets)} 个成员）：gain {r['gain']:.4e}，最优 β {r['beta_opt']:.3f}，代理方差比 {r['proxy_ratio']:.4f}")
    d = C.run_dir("nets", a.out, a.set)
    N3.save_net3(ens, str(d / "draw.pt"), extra=dict(set=a.set, members=names, params=N3.count_params(ens), level=a.state))
    curve = [dict(epoch=1, val_gain=r["gain"], val_proxy_ratio=r["proxy_ratio"], val_beta_opt=r["beta_opt"], val_mse=float("nan"),
                  val_r2=float("nan"), train_loss=float("nan"), lr=0.0, seconds=0.0, samples=0)]
    with open(d / "draw_curve.json", "w", encoding="utf-8") as f:
        json.dump(dict(kind="draw", params=N3.count_params(ens), n_train=infos[0]["n_train"], n_val=int(len(vblk["y"])), G=cfg["G"],
                       train_seconds=float(sum(i["train_seconds"] for i in infos)), curve=curve, members=names, spec=ens.spec(),
                       member_proxy=[dict(name=nm, **rr) for nm, rr in rows], ensemble_proxy=r, select="gain", loss="mse"),
                  f, ensure_ascii=False, indent=1)
    C.note(f"42_ensemble {a.set}：保存 {d / 'draw.pt'}")


if __name__ == "__main__":
    main()
