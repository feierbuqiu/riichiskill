"""小估值网络与统一的估值函数接口。

CandNet：一个共享躯干的多层感知机，输入 = 上下文特征 x 与候选特征 k，输出 16 个数（4 个相对座位 × 4 个名次，
行和列和都投影成 0）。每一类随机节点各有一个网络：
  g_draw   候选 = 12 个摸牌类别（imp × dd × hot）
  F_ind    候选 = 37 种指示牌（特征 = 各座位的宝牌增量）
  f_deal   候选 = 24 种“四副手牌分给四个座位”的分配（特征 = 各座位拿到的手牌特征）
训练目标是小局结束时的 G 值减去小局开局时的 G 值（座位 × 名次的 4×4 表，已是行列和为 0）。

ValueFunction 给出“给定估值函数求修正项”的统一接口：draw_L / ind_L / deal_L 返回绝对座位的 (N, 4, 4) 修正项
L = f(实际结果) − Σ 概率 × f(各候选)。换成更大的网络只要换这个类。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from . import feat as FT
from . import kernel as K


def dc_project(o: torch.Tensor) -> torch.Tensor:
    """最后一维 16 个数当作 4×4，投影到“行和、列和都为 0”的子空间。"""
    s = o.shape
    m = o.float().reshape(*s[:-1], 4, 4)          # 投影（求平均）一律用单精度
    m = m - m.mean(-1, keepdim=True) - m.mean(-2, keepdim=True) + m.mean((-1, -2), keepdim=True)
    return m.reshape(s)


class CandNet(nn.Module):
    def __init__(self, fc: int, fk: int, width: int = 256, depth: int = 3):
        super().__init__()
        self.fc, self.fk, self.width, self.depth = fc, fk, width, depth
        self.lin_c = nn.Linear(fc, width)
        self.lin_k = nn.Linear(fk, width, bias=False)
        self.hid = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.out = nn.Linear(width, 16)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """x (N, fc)，k (N, K, fk) → (N, K, 16)。"""
        h = self.act(self.lin_c(x)[:, None, :] + self.lin_k(k))
        for l in self.hid:
            h = self.act(l(h))
        return dc_project(self.out(h))

    def forward_table(self, x: torch.Tensor, ktab: torch.Tensor) -> torch.Tensor:
        """候选特征对所有样本相同（摸牌类别表）：ktab (K, fk) → (N, K, 16)。"""
        kemb = self.lin_k(ktab)
        h = self.act(self.lin_c(x)[:, None, :] + kemb[None])
        for l in self.hid:
            h = self.act(l(h))
        return dc_project(self.out(h))

    def spec(self) -> dict:
        return dict(fc=self.fc, fk=self.fk, width=self.width, depth=self.depth)


def save_net(net: CandNet, path: str, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(spec=net.spec(), state={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    extra=extra or {}), path)


def load_net(path: str, device: str = "cuda") -> CandNet:
    d = torch.load(path, map_location="cpu", weights_only=False)
    net = CandNet(**d["spec"])
    net.load_state_dict(d["state"])
    return net.to(device).eval()


def random_net(kind: str, seed: int, device: str = "cuda", width: int = 256, depth: int = 3) -> CandNet:
    """未训练的随机网络（反向对照：任何函数的修正项都应零均值）。"""
    torch.manual_seed(seed)
    fk = dict(draw=FT.FK_DRAW, ind=FT.FK_IND, deal=FT.FK_DEAL)[kind]
    net = CandNet(FT.FC, fk, width, depth)
    return net.to(device).eval()


def _amp(half: bool):
    """half 为真时网络前向用半精度（自动混合精度）；概率加权求和、softmax 仍在单精度里做（调用处把网络输出转成 float32）。"""
    return torch.autocast("cuda", dtype=torch.float16, enabled=half)


@dataclass
class ValueFunction:
    """三个网络 + 设备。draw_L / ind_L / deal_L 的输入输出见各方法。half=True：网络前向用半精度（第 1 级起的大网络）。"""
    draw: CandNet
    ind: CandNet
    deal: CandNet
    device: str = "cuda"
    half: bool = False

    @torch.no_grad()
    def draw_L(self, ctx: torch.Tensor, cnt: torch.Tensor, act: torch.Tensor, extra: torch.Tensor | None = None,
               gen: torch.Generator | None = None):
        """摸牌节点：ctx (N,48) int16，cnt (N,12) int16 候选类别的未见枚数，act (N,) 实际类别 → (N, 4, 4) 绝对座位。
        extra：植入错误的对照用（把额外特征拼到上下文特征后面）。
        gen 给定时同时返回“零假设孪生”：按同一组概率另抽一个类别 act2 ~ p，算同样的修正项 L2（用来校准 z 检验自身的分布）。"""
        x = FT.ctx_features(ctx)
        if extra is not None:
            x = torch.cat([x, extra], dim=1)
        ktab = torch.as_tensor(FT.CLS_TABLE, device=x.device)
        with _amp(self.half):
            out = self.draw.forward_table(x, ktab)                          # (N, 12, 16)
        out = out.float()
        p = cnt.float() / cnt.float().sum(1, keepdim=True)
        bar = (p[:, :, None] * out).sum(1)
        ar = torch.arange(out.shape[0], device=out.device)
        a = ctx[:, K.C_SEAT].long().clamp(0, 3)
        L = FT.to_abs((out[ar, act.long()] - bar).reshape(-1, 4, 4), a)
        if gen is None:
            return L
        act2 = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, FT.to_abs((out[ar, act2] - bar).reshape(-1, 4, 4), a)

    @torch.no_grad()
    def ind_L(self, ctx: torch.Tensor, n37: torch.Tensor, inc: torch.Tensor, tile: torch.Tensor,
              gen: torch.Generator | None = None):
        """指示牌节点：n37 (N,37) 候选的未见枚数，inc (N,37,4) 宝牌增量，tile (N,) 实际翻出的牌（type37）。gen 的含义同 draw_L。"""
        x = FT.ctx_features(ctx)
        a = ctx[:, K.C_SEAT].long().clamp(0, 3)
        k = FT.ind_cands(inc, a)
        with _amp(self.half):
            out = self.ind(x, k)                                            # (N, 37, 16)
        out = out.float()
        p = n37.float() / n37.float().sum(1, keepdim=True)
        bar = (p[:, :, None] * out).sum(1)
        ar = torch.arange(out.shape[0], device=out.device)
        L = FT.to_abs((out[ar, tile.long()] - bar).reshape(-1, 4, 4), a)
        if gen is None:
            return L
        t2 = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, FT.to_abs((out[ar, t2] - bar).reshape(-1, 4, 4), a)

    @torch.no_grad()
    def deal_L(self, ctx: torch.Tensor, kdeal: torch.Tensor, gen: torch.Generator | None = None):
        """配牌：ctx 是该小局开局指示牌节点的上下文（只取局序、本场、供托、亲家、点数），kdeal (N,32) int16。
        gen 给定时同时返回孪生：24 种分配里均匀另取一种。"""
        x = FT.deal_ctx_features(ctx)
        hf = FT.hand_features(kdeal)
        k = FT.deal_cands(hf)
        with _amp(self.half):
            out = self.deal(x, k)                                           # (N, 24, 16)
        out = out.float()
        mean = out.mean(1)
        L = (out[:, 0] - mean).reshape(-1, 4, 4)
        if gen is None:
            return L
        j = torch.randint(0, out.shape[1], (out.shape[0],), generator=gen, device=out.device)
        return L, (out[torch.arange(out.shape[0], device=out.device), j] - mean).reshape(-1, 4, 4)
