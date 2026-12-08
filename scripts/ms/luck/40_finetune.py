"""MS-4 第二步：在一折上微调网络（交叉拟合）。网络存到 ~/riichiskill/ms/runs/ms4/nets/<标签>/f<折>/{draw,ind,deal}.pt，记录 train_fold。

用法（run.sh 40_finetune.py ...）：--tag FT1 --fold 0 --nets draw[,ind,deal] [--max-train N]（小试验限制训练样本数）
"""
import argparse
import json
import time

import torch

from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT
from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import finetune as FTN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="FT1")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--nets", default="draw")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--select", default="gain")
    a = ap.parse_args()
    log = lambda m: C.note(m, progress=False)
    out = C.run_dir("nets", a.tag, f"f{a.fold}")
    for kind in a.nets.split(","):
        t0 = time.time()
        kw = {}
        if a.lr:
            kw["lr"] = a.lr
        if a.epochs:
            kw["max_epochs"] = a.epochs
        if kind == "draw":
            net, meta, curve = FTN.finetune_draw(a.fold, log, select=a.select, max_train=a.max_train, **kw)
            N3.save_net3(net, str(out / "draw.pt"), extra=meta)
        elif kind == "deal":
            net, meta, curve = FTN.finetune_deal(a.fold, log, **kw)
            N3.save_net3(net, str(out / "deal.pt"), extra=meta)
        elif kind == "ind":
            net, meta, curve = FTN.finetune_ind(a.fold, log, **kw)
            NT.save_net(net, str(out / "ind.pt"), extra=meta)
        else:
            raise SystemExit(f"未知网络 {kind}")
        (out / f"{kind}_curve.json").write_text(json.dumps(dict(meta=meta, curve=curve), ensure_ascii=False, indent=1))
        b = meta.get("baseline") or {}
        C.note(f"40_finetune {a.tag} 折{a.fold} {kind}: 训练样本 {meta['n_train']}，验证样本 {meta['n_val']}，起点 val mse "
               f"{b.get('val_mse', float('nan')):.6f} → 最佳 {meta['val_mse']:.6f}，R2 {meta['val_r2']:.5f}，{meta['epochs']} 轮，用时 {time.time() - t0:.0f} 秒")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
