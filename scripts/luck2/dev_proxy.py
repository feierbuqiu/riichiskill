"""VAL-3a 开发用：对 VAL-2 式摸牌网络（12 类候选，第 0、1 级）在样本池的验证样本上算与 train3.evaluate_gain 同口径的方差缩减代理值，
用来核对“代理值 ↔ 评价期正式方差比”的对应关系，并在训练新网络之前比较不同级别的网络。

用法：run.sh dev_proxy.py --set main --nets L0,L1 [--new P2_A,P3_B ...]
  --nets：VAL-2 式网络所在的级（nets/<级>/<集合>/draw.pt，CandNet）；--new：CandNet3 所在的目录名与状态级（名字:L2|L3）。
"""
import argparse

import torch

from riichiskill.luck2 import common as C
from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import feat3 as F3
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT
from riichiskill.luck2 import train3 as T3

DEV = "cuda"


def gain_old(net, vblk, bs=2048):
    net.eval()
    n = len(vblk["y"])
    w = torch.tensor(T3.WRANK, device=DEV)
    ktab = torch.as_tensor(FT.CLS_TABLE, device=DEV)
    s_ul = s_ll = 0.0
    cnt_all = 0
    with torch.no_grad():
        for a in range(0, n, bs):
            idx = torch.arange(a, min(a + bs, n), device=DEV)
            b = {k: v[idx] for k, v in vblk.items() if k != "y"}
            y = vblk["y"][idx].float()
            n37 = F3.unpack_n37(b["n37p"])
            D = F3.prep_state(b, n37)
            N = n37.shape[0]
            cidx = torch.arange(37, device=DEV)[None, :].expand(N, 37)
            f = F3.cand_feats(D, cidx, "L3")
            imp, dm_c, red = f[..., 2], f[..., 19] * 2.0, f[..., 20]
            hot = f[..., 21:30].reshape(N, 37, 3, 3)[..., 0]
            reach = D["reach"][:, 1:4] >= 1
            lvl = torch.where(reach[:, None, :] & (hot > 0), 2, torch.where(hot > 0, 1, 0)).max(-1).values
            cls = (imp > 0).long() * 6 + (((dm_c + red) > 0).long()) * 3 + lvl                 # (N,37) 12 类
            cnt = torch.zeros(N, 12, device=DEV)
            cnt.scatter_add_(1, cls, n37)
            p = cnt / cnt.sum(1, keepdim=True)
            x = FT.ctx_features(b["ctx"])
            with torch.autocast("cuda", dtype=torch.float16):
                out = net.forward_table(x, ktab)
            out = out.float()
            bar = (p[:, :, None] * out).sum(1)
            act = cls.gather(1, b["tile"].long()[:, None])[:, 0]
            L = out[torch.arange(N, device=DEV), act] - bar
            yy = FT.to_rel(y.reshape(-1, 4, 4), D["a"]).reshape(-1, 16)
            u = (yy.reshape(-1, 4, 4) * w).sum(-1)
            lw = (L.reshape(-1, 4, 4) * w).sum(-1)
            s_ul += float((u * lw).sum())
            s_ll += float((lw * lw).sum())
            cnt_all += u.numel()
    e_ul, e_ll = s_ul / cnt_all, s_ll / cnt_all
    gain = 2 * e_ul - e_ll
    return dict(gain=gain, gain_opt=e_ul * e_ul / e_ll, beta_opt=e_ul / e_ll, proxy_ratio=1.0 - 493.0 * gain / 1.25, rms_L=e_ll ** 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main")
    ap.add_argument("--nets", default="L0,L1")
    ap.add_argument("--new", default="")
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    vblk = T3.load_val("draw", list(cfg["train"]), cfg["G"])
    for lv in [x for x in a.nets.split(",") if x]:
        net = NT.load_net(str(C.run_dir("nets", lv, a.set) / "draw.pt"), DEV)
        r = gain_old(net, vblk)
        C.note(f"dev_proxy {a.set} {lv}（VAL-2 式 12 类）：gain {r['gain']:.4e}，上界 {r['gain_opt']:.4e}，最优 β {r['beta_opt']:.3f}，"
               f"代理方差比 {r['proxy_ratio']:.4f}", progress=False)
    for item in [x for x in a.new.split(",") if x]:
        name, _, lvl = item.partition(":")
        lvl = lvl or "L3"
        net = N3.load_net3(str(C.run_dir("nets", name, a.set) / "draw.pt"), DEV)
        r = T3.evaluate_gain(net, vblk, lvl)
        C.note(f"dev_proxy {a.set} {name}（CandNet3，状态 {lvl}）：gain {r['gain']:.4e}，上界 {r['gain_opt']:.4e}，最优 β {r['beta_opt']:.3f}，"
               f"代理方差比 {r['proxy_ratio']:.4f}", progress=False)


if __name__ == "__main__":
    main()
