"""素点部分（王座之间规则里除名次点之外的“终局点数 − 25000 取整”部分）的修正项：在估值网络上加一个预测小局点数变动（千点）的输出。

做法与名次部分相同：每个随机节点的修正项 L_pts = f_pts(实际结果) − Σ 概率 × f_pts(各候选)，f_pts 是“该候选发生后这个小局里各座位的点数变动（千点）”的预测，
对任何固定的 f_pts，修正项的条件期望为 0。预测值取自网络躯干（名次部分的三个网络，冻结）最后一层隐藏特征上的一个小头：
  隐藏特征 → 线性(宽度, 256) → SiLU → 线性(256, 4)（末层初值 0）→ 减去四个座位的平均值（零和：四个座位的修正项合计为 0，与名次部分一致）。
输出是相对座位（先动座位 = 摸牌者 / 亲家为 0）的 4 个数；用 FT.to_abs 换成绝对座位。

训练目标 yp = 小局点数变动 dpts（千点，绝对座位，gtab 的 dpts），同样减去四个座位平均值后换成相对座位。头只在训练折上训练，用在另一折上（交叉拟合）。
躯干冻结：天凤的网络原样（没有微调时），或交叉拟合微调后的网络（微调了躯干时）。
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import feat3 as F3
from riichiskill.luck2 import kernel as K
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT
from riichiskill.luck2.net3 import _batch_to, hand37  # noqa: F401

from . import common as C
from . import finetune as FTU

DEV = "cuda"


class PtsHead(nn.Module):
    def __init__(self, width: int, hidden: int = 256):
        super().__init__()
        self.width, self.hidden = width, hidden
        self.l1 = nn.Linear(width, hidden)
        self.l2 = nn.Linear(hidden, 4)
        self.act = nn.SiLU()
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        o = self.l2(self.act(self.l1(h.float()))).float()
        return o - o.mean(-1, keepdim=True)

    def spec(self) -> dict:
        return dict(width=self.width, hidden=self.hidden)


def save_head(head: PtsHead, path, extra: dict) -> None:
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(spec=head.spec(), state={k: v.detach().cpu() for k, v in head.state_dict().items()}, extra=extra), str(path))


def load_head(path, device: str = DEV) -> PtsHead:
    d = torch.load(str(path), map_location="cpu", weights_only=False)
    h = PtsHead(**d["spec"])
    h.load_state_dict(d["state"])
    return h.to(device).eval()


# ---------------------------------------------------------------- 躯干的最后一层隐藏特征
def cand_hidden(cb, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """VAL-2 式 CandNet（摸牌的类别分支、指示牌网络）的最后一层隐藏特征 (N,K,宽度)，与 CandNet.forward 同一计算，只是停在输出层之前。"""
    h = cb.act(cb.lin_c(x)[:, None, :] + cb.lin_k(k))
    for l in cb.hid:
        h = cb.act(l(h))
    return h


def deal_hidden(net: N3.DealNet3, x: torch.Tensor, hf: torch.Tensor, perms: torch.Tensor) -> torch.Tensor:
    """DealNet3 的 LayerNorm 之后、输出层之前的特征 (N,K,宽度)。"""
    e = net.psi(hf)
    g = e[:, perms, :].reshape(e.shape[0], perms.shape[0], 4 * net.emb)
    z = net.act(net.ctx(x)[:, None, :] + net.comb(g))
    for b in net.blocks:
        z = b(z)
    return net.ln(z)


def body_width(kind: str, vf: N3.ValueFunction3) -> int:
    if kind == "draw":
        return vf.draw.cb.width
    if kind == "ind":
        return (vf.old.ind if not vf.ind_new else vf.ind).width
    return vf.deal.width


# ---------------------------------------------------------------- 应用：各类节点的素点修正项
class PtsFunction:
    """vf：名次部分用的 ValueFunction3（躯干）；heads：{"draw","ind","deal"} → PtsHead（同一折的头）。
    draw_L / ind_L / deal_L 的输入与 ValueFunction3 的同名方法相同，返回绝对座位的 (N,4) 修正项（千点）。"""

    def __init__(self, vf: N3.ValueFunction3, heads: dict):
        self.vf, self.heads, self.device = vf, heads, vf.device

    @torch.no_grad()
    def draw_L(self, b: dict, gen: torch.Generator | None = None):
        vf = self.vf
        b = _batch_to(b, self.device)
        n37 = F3.unpack_n37(b["n37p"])
        D = F3.prep_state(b, n37)
        s = F3.state_vec(D, vf.level)
        N = s.shape[0]
        cidx = torch.arange(37, device=s.device)[None, :].expand(N, 37)
        f = F3.cand_feats(D, cidx, "L2" if vf.level == "L2" else "L3")
        tile = b["tile"].long()
        net = vf.draw
        cls = f[..., net.d_cand].long().clamp(0, 11)                                   # (N,37)
        x = s[:, :FT.FC]
        cnt = torch.zeros(N, 12, device=s.device)
        cnt.scatter_add_(1, cls, (f[..., 0] > 0).float())
        cnt[torch.arange(N, device=s.device), cls.gather(1, tile[:, None])[:, 0]] += 1.0
        ni, ci = (cnt > 0).nonzero(as_tuple=True)
        with torch.autocast("cuda", dtype=torch.float16):
            h = cand_hidden(net.cb, x[ni], net.ktab[ci][:, None, :])[:, 0]
        o = self.heads["draw"](h)                                                       # (P,4) 相对座位
        base = torch.zeros(N, 12, 4, device=s.device)
        base[ni, ci] = o
        out = base.gather(1, cls[..., None].expand(-1, -1, 4))                          # (N,37,4)
        p = n37 / n37.sum(1, keepdim=True)
        bar = (p[:, :, None] * out).sum(1)
        ar = torch.arange(N, device=s.device)
        a = D["a"]
        L = FT.to_abs(out[ar, tile] - bar, a)
        if gen is None:
            return L
        act2 = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, FT.to_abs(out[ar, act2] - bar, a)

    @torch.no_grad()
    def ind_L(self, b: dict, gen: torch.Generator | None = None):
        """指示牌节点：b 含 ctx、n (N,37)、inc (N,37,4)、tile（ValueFunction3.old.ind_L 的输入，第 1 级的旧式网络）。"""
        vf = self.vf
        b = _batch_to(b, self.device)
        ctx = b["ctx"]
        n37 = b["n"].float()
        a = ctx[:, K.C_SEAT].long().clamp(0, 3)
        x = FT.ctx_features(ctx)
        k = FT.ind_cands(b["inc"], a)
        net = vf.old.ind
        with torch.autocast("cuda", dtype=torch.float16):
            h = cand_hidden(net, x, k)
        out = self.heads["ind"](h)                                                      # (N,37,4)
        p = n37 / n37.sum(1, keepdim=True)
        bar = (p[:, :, None] * out).sum(1)
        ar = torch.arange(out.shape[0], device=out.device)
        L = FT.to_abs(out[ar, b["tile"].long()] - bar, a)
        if gen is None:
            return L
        t2 = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, FT.to_abs(out[ar, t2] - bar, a)

    @torch.no_grad()
    def deal_L(self, b: dict, w: torch.Tensor, gen: torch.Generator | None = None):
        """配牌节点：b 含 ctx、hand、mask、kdeal；w (N,24) 分配权重（apply.deal_weights）。"""
        vf = self.vf
        b = _batch_to(b, self.device)
        ctx = b["ctx"]
        x = FT.deal_ctx_features(ctx)
        hf = F3.deal_hand_feats(b["hand"], b["mask"], b["kdeal"])
        perms = torch.as_tensor(FT.PERMS, device=x.device)
        with torch.autocast("cuda", dtype=torch.float16):
            h = deal_hidden(vf.deal, x, hf, perms)                                      # (N,24,W)
        out = self.heads["deal"](h)                                                     # (N,24,4)
        w = w.to(out.device)
        p = w / w.sum(1, keepdim=True)
        mean = (p[:, :, None] * out).sum(1)
        L = out[:, 0] - mean                                                            # 配牌网络的输出就是绝对座位
        if gen is None:
            return L
        j = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, out[torch.arange(out.shape[0], device=out.device), j] - mean


# ---------------------------------------------------------------- 训练：冻结躯干，只训练头
def _target_rel(yp: torch.Tensor, a: torch.Tensor | None) -> torch.Tensor:
    """yp (N,4) 绝对座位的点数变动（千点）→ 减平均 → 相对座位（a 为 None 时保持绝对座位：配牌网络的输出就是绝对座位）。"""
    y = yp.float()
    y = y - y.mean(-1, keepdim=True)
    return y if a is None else FT.to_rel(y, a)


def _hidden_and_target(kind: str, vf: N3.ValueFunction3, blk: dict, idx: torch.Tensor):
    """一批样本：冻结躯干在“实际候选”上的最后一层隐藏特征 (N,宽度) 与目标 (N,4)（相对座位）。"""
    b = {k: v[idx] for k, v in blk.items() if k not in ("y", "yp")}
    yp = blk["yp"][idx]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        if kind == "draw":
            n37 = F3.unpack_n37(b["n37p"])
            D = F3.prep_state(b, n37)
            s = F3.state_vec(D, vf.level)
            cidx = b["tile"].long()[:, None]
            f = F3.cand_feats(D, cidx, "L2" if vf.level == "L2" else "L3")
            cls = f[..., vf.draw.d_cand].long().clamp(0, 11)
            h = cand_hidden(vf.draw.cb, s[:, :FT.FC], vf.draw.ktab[cls])[:, 0]
            a = D["a"]
        elif kind == "ind":
            a = b["ctx"][:, K.C_SEAT].long().clamp(0, 3)
            x = FT.ctx_features(b["ctx"])
            k = FT.ind_cands(b["inc"][:, None, :], a)
            h = cand_hidden(vf.old.ind, x, k)[:, 0]
        else:
            x = FT.deal_ctx_features(b["ctx"])
            hf = F3.deal_hand_feats(b["hand"], b["mask"], b["kdeal"])
            perms = torch.arange(4, device=x.device)[None, :]
            h = deal_hidden(vf.deal, x, hf, perms)[:, 0]
            a = None                                                                    # 配牌网络的输出是绝对座位
    return h.float(), _target_rel(yp, a)


@torch.no_grad()
def _eval(kind, vf, head, vblk, bs: int = 8192):
    n = len(vblk["yp"])
    se = s0 = 0.0
    head.eval()
    for a0 in range(0, n, bs):
        idx = torch.arange(a0, min(a0 + bs, n), device=DEV)
        h, y = _hidden_and_target(kind, vf, vblk, idx)
        o = head(h)
        se += float(((o - y) ** 2).sum())
        s0 += float((y ** 2).sum())
    return se / (n * 4), s0 / (n * 4)


def train_head(kind: str, fold: int, vf: N3.ValueFunction3, log, rooms_years=None, lr: float = 1e-3, batch: int = 8192,
               max_epochs: int = 6, patience: int = 2, max_train: int | None = None, nblk: int = 8, seed: int = 0, hidden: int = 256):
    """在折 fold 的训练样本上训练某一类节点的素点头（躯干 vf 冻结）；返回 (head, meta, curve)。"""
    t0 = time.time()
    dtr = FTU.load_pool(kind, fold, "train", rooms_years)
    dva = FTU.load_pool(kind, fold, "val", rooms_years)
    if max_train and len(dtr["krow"]) > max_train:
        sel = np.random.default_rng(seed).permutation(len(dtr["krow"]))[:max_train]
        dtr = {k: v[sel] for k, v in dtr.items()}
    for d in (dtr, dva):
        d["yp"] = d["yp"].astype(np.float16)
    log(f"pts/{kind} 折{fold}: 训练样本 {len(dtr['krow'])}，验证样本 {len(dva['krow'])}，载入 {time.time() - t0:.0f} 秒")
    blocks = FTU.split_blocks(dtr, nblk, seed)
    vblk = FTU.to_blk(dva)
    del dtr
    head = PtsHead(body_width(kind, vf), hidden).to(DEV)
    ema = copy.deepcopy(head).eval()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1, min_lr=lr * 0.05, threshold=1e-6, threshold_mode="abs")
    mse0, z0 = _eval(kind, vf, ema, vblk)
    best = (mse0, copy.deepcopy(ema.state_dict()))
    log(f"pts/{kind} 折{fold}: 起点 val mse {mse0:.5f}（零预测 {z0:.5f}）")
    rng = np.random.default_rng(seed)
    step = 0
    bad = 0
    curve = []
    for ep in range(max_epochs):
        head.train()
        tot = 0.0
        nb = 0
        t1 = time.time()
        for bi in rng.permutation(len(blocks)):
            blk = blocks[int(bi)]
            n = len(blk["yp"])
            perm = torch.randperm(n, device=DEV)
            for a0 in range(0, n - batch + 1, batch):
                if step < 200:
                    for g in opt.param_groups:
                        g["lr"] = lr * (step + 1) / 200
                idx = perm[a0:a0 + batch]
                h, y = _hidden_and_target(kind, vf, blk, idx)
                loss = ((head(h) - y) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                d = min(0.999, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), head.parameters()):
                        pe.mul_(d).add_(pn.detach(), alpha=1 - d)
                tot += float(loss.detach())
                nb += 1
                step += 1
        mse, _ = _eval(kind, vf, ema, vblk)
        curve.append(dict(epoch=ep + 1, train_loss=tot / max(nb, 1), val_mse=mse, seconds=time.time() - t1))
        log(f"pts/{kind} 折{fold} epoch {ep + 1}/{max_epochs}: train {tot / max(nb, 1):.5f}, val mse {mse:.5f}（R² {1 - mse / z0:.4f}）")
        if mse < best[0] - 1e-6:
            best = (mse, copy.deepcopy(ema.state_dict()))
            bad = 0
        else:
            bad += 1
        sched.step(mse)
        if bad >= patience:
            break
    ema.load_state_dict(best[1])
    ema.eval()
    meta = dict(train_fold=int(fold), kind=kind, task="MS-4", target="小局点数变动（千点，减座位平均，相对座位）", n_train=int(sum(len(b["yp"]) for b in blocks)),
                n_val=int(len(vblk["yp"])), val_mse=best[0], val_mse_zero=z0, val_r2=1.0 - best[0] / z0, epochs=len(curve), lr=lr, batch=batch,
                seconds=time.time() - t0)
    return ema, meta, curve
