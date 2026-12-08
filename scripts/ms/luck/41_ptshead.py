"""MS-4 素点部分：训练素点头（ptshead.py，预测小局点数变动，千点），躯干冻结，只在一折的训练样本上训练（交叉拟合：用在另一折上）。

用法（run.sh 41_ptshead.py ...）：
  --tag PTS0 --fold 0 [--body tenhou|<微调标签>] [--kinds draw,ind,deal] [--max-train N]
  --body tenhou：躯干是天凤的 L5 网络原样（第二步小试验没有通过阈值时的做法）；
  --body FT2：躯干是 40_finetune.py 在同一折上微调出来的网络（nets/FT2/f<折>/{draw,ind,deal}.pt，缺哪个就用天凤的）。
输出 ~/riichiskill/ms/runs/ms4/nets/<标签>/f<折>/{draw,ind,deal}_pts.pt（extra 里记 train_fold）与 <类>_pts_curve.json。
"""
import argparse
import json
import time

import torch

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import nets as N
from riichiskill.ms.luck import ptshead as PH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="PTS0")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--body", default="tenhou")
    ap.add_argument("--kinds", default="draw,ind,deal")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    log = lambda m: C.note(m, progress=False)
    paths = {}
    if a.body != "tenhou":
        d = C.RUN / "nets" / a.body / f"f{a.fold}"
        for k in ("draw", "ind", "deal"):
            if (d / f"{k}.pt").exists():
                paths[k] = str(d / f"{k}.pt")
    # 躯干若是微调网络，只能用在训练折自己的样本上训练头（头也是在这一折上训练），这里不需要交叉拟合检查；用到另一折时由 10_apply.py 检查
    vf = N.load_vf(paths.get("draw"), paths.get("ind"), paths.get("deal"))
    out = C.run_dir("nets", a.tag, f"f{a.fold}")
    for kind in a.kinds.split(","):
        t0 = time.time()
        head, meta, curve = PH.train_head(kind, a.fold, vf, log, lr=a.lr, max_epochs=a.epochs, max_train=a.max_train)
        meta["body"] = a.body
        meta["body_paths"] = paths
        PH.save_head(head, out / f"{kind}_pts.pt", meta)
        (out / f"{kind}_pts_curve.json").write_text(json.dumps(dict(meta=meta, curve=curve), ensure_ascii=False, indent=1))
        C.note(f"41_ptshead {a.tag} 折{a.fold} {kind}: 躯干 {a.body}，训练样本 {meta['n_train']}，验证样本 {meta['n_val']}，验证 mse {meta['val_mse']:.5f}"
               f"（零预测 {meta['val_mse_zero']:.5f}，R2 {meta['val_r2']:.4f}），{meta['epochs']} 轮，用时 {time.time() - t0:.0f} 秒")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
