"""MS-5 的估值函数：MS-4 的交叉微调网络（FT2）与素点头（PTS1），按折装载；摸牌节点的名次部分与素点部分共用同一次躯干计算。

与 MS-4 的差别只有一处：MS-4 的 ValueFunction3.draw_L（名次）与 PtsFunction.draw_L（素点）各自算一遍躯干最后一层的隐藏特征 cand_hidden；
这里算一遍，名次部分取 dc_project(cb.out(h))，素点部分取 heads["draw"](h)。两处的输入、精度（半精度推断、单精度求概率加权）、类别筛选
（有未见牌的类别加实际牌所属的类别）都与原来逐位相同，所以结果与 MS-4 的 A1 相同（tests/ms/luck5 里有逐项核对）。
"""
from __future__ import annotations

from pathlib import Path

import torch

from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import feat3 as F3
from riichiskill.luck2 import kernel as K
from riichiskill.luck2.net3 import ValueFunction3, _batch_to, hand37
from riichiskill.luck2.nets import dc_project
from riichiskill.ms.luck import nets as N
from riichiskill.ms.luck import ptshead as PH

from . import b5common as C


def load_fold_nets(train_fold: int, eval_folds: set, device: str = "cuda"):
    """折 train_fold 上训练的 FT2 三个网络与 PTS1 的三个头。eval_folds：要评价的对局的折号集合（A 通道 = {1 − train_fold}；B 通道的对局从没进过任何训练，
    传空集合）。check_crossfit 在 train_fold ∈ eval_folds 时抛出错误。返回 (vf, pts_fn, 各网络文件记录的训练折)。"""
    d = C.NETS_FT2 / f"f{train_fold}"
    p = C.NETS_PTS1 / f"f{train_fold}"
    paths = [d / "draw.pt", d / "ind.pt", d / "deal.pt"]
    heads = [p / "draw_pts.pt", p / "ind_pts.pt", p / "deal_pts.pt"]
    info = N.check_crossfit(paths + heads, set(eval_folds))
    for h in heads:
        meta = (torch.load(str(h), map_location="cpu", weights_only=False).get("extra") or {})
        kind = h.name.split("_")[0]
        want = (meta.get("body_paths") or {}).get(kind)
        have = str(d / f"{kind}.pt")
        if want != have:
            raise RuntimeError(f"素点头 {h} 挂在躯干 {want} 上训练，现在给的躯干是 {have}")
    vf = N.load_vf(str(paths[0]), str(paths[1]), str(paths[2]), device=device)
    pts_fn = PH.PtsFunction(vf, {k: PH.load_head(str(p / f"{k}_pts.pt"), device) for k in ("draw", "ind", "deal")})
    return vf, pts_fn, {str(k): v for k, v in info.items()}


@torch.no_grad()
def draw_L_both(vf: ValueFunction3, head, b: dict, gen: torch.Generator | None = None, plant: str | None = None):
    """摸牌节点一批：返回 (Lr (N,4,4), Lp (N,4)) 绝对座位；gen 给出时再返回孪生 (Lr2, Lp2)（同一个抽样结果）。
    plant="badcnt"：把他家手牌当作未见牌（概率权重 = 未见牌 + 他家手牌），这时 12 类全算（与 ValueFunction3.draw_L 的同名植入错误相同）。"""
    dev = vf.device
    b = _batch_to(b, dev)
    n37 = F3.unpack_n37(b["n37p"])
    D = F3.prep_state(b, n37)
    s = F3.state_vec(D, vf.level)
    N_ = s.shape[0]
    cidx = torch.arange(37, device=dev)[None, :].expand(N_, 37)
    f = F3.cand_feats(D, cidx, "L2" if vf.level == "L2" else "L3")
    tile = b["tile"].long()
    net = vf.draw
    cls = f[..., net.d_cand].long().clamp(0, 11)                               # (N,37)
    x = s[:, :FT.FC]
    ar = torch.arange(N_, device=dev)
    if plant == "badcnt":
        ni = ar.repeat_interleave(12)
        ci = torch.arange(12, device=dev).repeat(N_)
    else:
        cnt = torch.zeros(N_, 12, device=dev)
        cnt.scatter_add_(1, cls, (f[..., 0] > 0).float())
        cnt[ar, cls.gather(1, tile[:, None])[:, 0]] += 1.0
        ni, ci = (cnt > 0).nonzero(as_tuple=True)
    with torch.autocast("cuda", dtype=torch.float16):
        h = PH.cand_hidden(net.cb, x[ni], net.ktab[ci][:, None, :])[:, 0]
        o_r = dc_project(net.cb.out(h))                                          # 与 CandNet.forward 同一计算
    o_p = head(h)                                                                # (P,4) 相对座位
    base_r = torch.zeros(N_, 12, 16, device=dev, dtype=o_r.dtype)
    base_r[ni, ci] = o_r
    base_p = torch.zeros(N_, 12, 4, device=dev, dtype=o_p.dtype)
    base_p[ni, ci] = o_p
    out_r = base_r.gather(1, cls[..., None].expand(-1, -1, 16)).float()         # (N,37,16)
    out_p = base_p.gather(1, cls[..., None].expand(-1, -1, 4)).float()          # (N,37,4)
    w = n37
    if plant == "badcnt":
        h37 = hand37(b["hand"])
        oth = h37.sum(1) - h37[ar, D["a"]]
        w = n37 + oth
    p = w / w.sum(1, keepdim=True)
    bar_r = (p[:, :, None] * out_r).sum(1)
    bar_p = (p[:, :, None] * out_p).sum(1)
    a = D["a"]
    Lr = FT.to_abs((out_r[ar, tile] - bar_r).reshape(-1, 4, 4), a)
    Lp = FT.to_abs(out_p[ar, tile] - bar_p, a)
    if gen is None:
        return Lr, Lp
    act2 = torch.multinomial(p, 1, generator=gen)[:, 0]
    Lr2 = FT.to_abs((out_r[ar, act2] - bar_r).reshape(-1, 4, 4), a)
    Lp2 = FT.to_abs(out_p[ar, act2] - bar_p, a)
    return Lr, Lp, Lr2, Lp2


@torch.no_grad()
def ind_L_both(vf: ValueFunction3, head, b: dict, gen: torch.Generator | None = None):
    """开局宝牌指示牌节点（第 1 级的旧式网络 vf.old.ind）：名次部分与素点部分，孪生共用同一个抽样的指示牌。b：ctx、n (N,37)、inc (N,37,4)、tile。"""
    dev = vf.device
    b = _batch_to(b, dev)
    ctx = b["ctx"]
    n37 = b["n"].float()
    a = ctx[:, K.C_SEAT].long().clamp(0, 3)
    x = FT.ctx_features(ctx)
    k = FT.ind_cands(b["inc"], a)
    net = vf.old.ind
    with torch.autocast("cuda", dtype=torch.float16):
        h = PH.cand_hidden(net, x, k)                                            # (N,37,W)
        o_r = dc_project(net.out(h))                                             # (N,37,16)
    o_p = head(h)                                                                # (N,37,4)
    out_r = o_r.float()
    p = n37 / n37.sum(1, keepdim=True)
    bar_r = (p[:, :, None] * out_r).sum(1)
    bar_p = (p[:, :, None] * o_p).sum(1)
    ar = torch.arange(out_r.shape[0], device=dev)
    t = b["tile"].long()
    Lr = FT.to_abs((out_r[ar, t] - bar_r).reshape(-1, 4, 4), a)
    Lp = FT.to_abs(o_p[ar, t] - bar_p, a)
    if gen is None:
        return Lr, Lp
    t2 = torch.multinomial(p, 1, generator=gen)[:, 0]
    return Lr, Lp, FT.to_abs((out_r[ar, t2] - bar_r).reshape(-1, 4, 4), a), FT.to_abs(o_p[ar, t2] - bar_p, a)


@torch.no_grad()
def deal_L_both(vf: ValueFunction3, head, b: dict, w: torch.Tensor, gen: torch.Generator | None = None):
    """配牌节点（DealNet3）：w (N,24) 分配权重（apply.deal_weights），均值只在 w > 0 的分配上按 w 取。名次部分 (N,4,4)、素点部分 (N,4)，都是绝对座位。"""
    dev = vf.device
    b = _batch_to(b, dev)
    x = FT.deal_ctx_features(b["ctx"])
    hf = F3.deal_hand_feats(b["hand"], b["mask"], b["kdeal"])
    perms = torch.as_tensor(FT.PERMS, device=x.device)
    with torch.autocast("cuda", dtype=torch.float16):
        h = PH.deal_hidden(vf.deal, x, hf, perms)                                # (N,24,W)
        o_r = dc_project(vf.deal.out(h))                                         # (N,24,16)
    o_p = head(h)                                                                # (N,24,4)
    out_r = o_r.float()
    w = w.to(dev)
    p = w / w.sum(1, keepdim=True)
    mean_r = (p[:, :, None] * out_r).sum(1)
    mean_p = (p[:, :, None] * o_p).sum(1)
    Lr = (out_r[:, 0] - mean_r).reshape(-1, 4, 4)
    Lp = o_p[:, 0] - mean_p
    if gen is None:
        return Lr, Lp
    j = torch.multinomial(p, 1, generator=gen)[:, 0]
    ar = torch.arange(out_r.shape[0], device=dev)
    return Lr, Lp, (out_r[ar, j] - mean_r).reshape(-1, 4, 4), o_p[ar, j] - mean_p
