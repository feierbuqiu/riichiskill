"""第 2 级起的估值网络与估值函数接口。

CandNet3（摸牌、指示牌）：躯干（节点状态向量 → 残差 MLP）+ 候选头（候选特征 + 候选牌嵌入 + 躯干输出 → 残差 MLP → 16 个数）。
  躯干对每个节点只算一次，候选头对 K 个候选各算一次（训练时 K = 1，只取实际结果；推断时 K = 37）。
DealNet3（配牌）：先把四副手牌各自编码，再按 24 种“手牌分给座位”的分配拼起来，与局面上下文一起过残差 MLP。
输出 16 个数 = 4 个相对座位 × 4 个名次，投影到行和、列和都为 0（dc_project，同 VAL-2）。

ValueFunction3.draw_L / ind_L / deal_L 的输出与 luck/nets.ValueFunction 相同（绝对座位的 (N,4,4) 修正项 L = f(实际) − Σ 概率 × f(各候选)），
概率加权和 softmax 一律用单精度；网络本身在半精度下推断。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from . import feat as FT
from . import feat3 as F3
from . import kernel as K
from .nets import dc_project


class ResBlock(nn.Module):
    def __init__(self, w: int, p: float = 0.0):
        super().__init__()
        self.ln = nn.LayerNorm(w)
        self.l1 = nn.Linear(w, w)
        self.l2 = nn.Linear(w, w)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(p) if p > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.l2(self.drop(self.act(self.l1(self.ln(x)))))


def ragged_cb_table(cb, ktab: torch.Tensor, x: torch.Tensor, cls: torch.Tensor, f0: torch.Tensor,
                    need: torch.Tensor | None = None) -> torch.Tensor:
    """类别分支 cb（VAL-2 式 CandNet）在 12 个类别上的输出 (N,12,16)，只算每个节点里“有未见牌”的类别（f0 > 0 的候选所属的类别；平均 12 类里只有
    3.65 类），其余类别填 0——它们的概率权重是 0，修正项里用不到。need (N,) 是实际候选的位置，它所属的类别一定会算。"""
    N = cls.shape[0]
    cnt = torch.zeros(N, 12, device=cls.device)
    cnt.scatter_add_(1, cls, (f0 > 0).float())
    if need is not None:
        cnt[torch.arange(N, device=cls.device), cls.gather(1, need[:, None])[:, 0]] += 1.0
    ni, ci = (cnt > 0).nonzero(as_tuple=True)
    o = cb(x[ni], ktab[ci][:, None, :])[:, 0]                                       # (P,16)
    base = torch.zeros(N, 12, 16, device=o.device, dtype=o.dtype)
    base[ni, ci] = o
    return base


class CandNet3(nn.Module):
    """躯干（状态向量）+ 候选头（每个候选牌）；cls_width > 0 时再加一个“类别分支”：VAL-2 式的小网络（输入 ctx 80 个特征 + 12 个候选类别的特征，
    输出每个类别的 16 个数），候选 c 的输出 = 候选头输出 + 类别分支在 c 所属类别上的输出。类别分支从训练一开始就能学到类别层面的主要结构，
    候选头（输出层初值为 0）只需要学类别分支之外的、牌种层面与更多输入带来的部分。f 的最后一列（第 d_cand 列）是类别编号，只给类别分支用。"""

    def __init__(self, d_state: int, d_cand: int, width: int = 768, nblk: int = 3, hc: int = 256, hblk: int = 2,
                 n_emb: int = 37, drop: float = 0.0, cls_width: int = 0, cls_depth: int = 4):
        super().__init__()
        self.d_state, self.d_cand, self.width, self.nblk, self.hc, self.hblk, self.n_emb = d_state, d_cand, width, nblk, hc, hblk, n_emb
        self.drop, self.cls_width, self.cls_depth = drop, cls_width, cls_depth
        self.inp = nn.Linear(d_state, width)
        self.blocks = nn.ModuleList([ResBlock(width, drop) for _ in range(nblk)])
        self.proj_t = nn.Linear(width, hc)
        self.proj_c = nn.Linear(d_cand, hc, bias=False)
        self.emb = nn.Embedding(n_emb, hc)
        self.hblocks = nn.ModuleList([ResBlock(hc, drop) for _ in range(hblk)])
        self.ln = nn.LayerNorm(hc)
        self.out = nn.Linear(hc, 16)
        self.act = nn.SiLU()
        self.cb = None
        if cls_width > 0:
            from .nets import CandNet
            self.cb = CandNet(FT.FC, FT.FK_DRAW, cls_width, cls_depth)
            self.register_buffer("ktab", torch.as_tensor(FT.CLS_TABLE, dtype=torch.float32))
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def trunk(self, s: torch.Tensor) -> torch.Tensor:
        h = self.act(self.inp(s))
        for b in self.blocks:
            h = b(h)
        return self.proj_t(h)

    def head(self, ht: torch.Tensor, f: torch.Tensor, cidx: torch.Tensor) -> torch.Tensor:
        z = self.act(ht[:, None, :] + self.proj_c(f) + self.emb(cidx))
        for b in self.hblocks:
            z = b(z)
        return dc_project(self.out(self.ln(z)))

    def forward_head(self, s: torch.Tensor, f: torch.Tensor, cidx: torch.Tensor) -> torch.Tensor:
        """候选头的输出（不含类别分支）(N,K,16)。类别分支冻结、输出已预先算好（train3.cb_offsets）时，训练只需要这一部分。"""
        return self.head(self.trunk(s), f[..., :self.d_cand], cidx)

    def cb_out(self, s: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        """类别分支在 f 的各候选（训练时 K = 1，即实际候选）所属类别上的输出 (N,K,16)，K < 12。"""
        cls = f[..., self.d_cand].long().clamp(0, 11)
        return self.cb(s[:, :FT.FC], self.ktab[cls])

    def cb_table(self, s: torch.Tensor, f: torch.Tensor, need: torch.Tensor | None = None) -> torch.Tensor:
        """推断时（K ≥ 12 个候选）类别分支在 12 个类别上的输出 (N,12,16)：只算每个节点里“有未见牌”的类别（见 ragged_cb_table）；
        ragged = False 时（测试用）12 类全算。"""
        x = s[:, :FT.FC]
        if not self.ragged:
            return self.cb.forward_table(x, self.ktab)
        cls = f[..., self.d_cand].long().clamp(0, 11)                               # (N,K)
        return ragged_cb_table(self.cb, self.ktab, x, cls, f[..., 0], need)         # f 的第 0 列是未见枚数 / 4

    ragged = True

    def forward(self, s: torch.Tensor, f: torch.Tensor, cidx: torch.Tensor, need: torch.Tensor | None = None) -> torch.Tensor:
        """s (N, d_state)，f (N,K,d_cand 或 d_cand+1)，cidx (N,K) long → (N,K,16)。need：推断时实际候选的位置 (N,)（见 cb_table）。"""
        out = self.forward_head(s, f, cidx)
        if self.cb is not None:
            if f.shape[1] < 12:                                                     # 训练时只有实际候选：只算这一类
                out = out + self.cb_out(s, f)
            else:                                                                   # 推断时 37 个候选：只算有未见牌的类别再按类取
                cls = f[..., self.d_cand].long().clamp(0, 11)
                base = self.cb_table(s, f, need)
                out = out + base.gather(1, cls[..., None].expand(-1, -1, 16))
        return out

    def spec(self) -> dict:
        d = dict(d_state=self.d_state, d_cand=self.d_cand, width=self.width, nblk=self.nblk, hc=self.hc, hblk=self.hblk,
                 n_emb=self.n_emb)
        if self.drop > 0:
            d["drop"] = self.drop
        if self.cls_width > 0:
            d["cls_width"], d["cls_depth"] = self.cls_width, self.cls_depth
        return d


class ClsNet3(nn.Module):
    """只有类别分支的网络（VAL-2 式 12 类网络，输入与 CandNet3 相同的 (s, f, cidx)，只用 s 的前 80 列与 f 的类别编号）。
    学习曲线里用它在不同数据量上训练类别分支（41_train3.py --cls-only），训练后的 cb 以 VAL-2 格式另存，供 CandNet3 的 --cls-init 使用。"""

    def __init__(self, cls_width: int = 1024, cls_depth: int = 6, d_cand: int = F3.F_CAND_CONT, leak: bool = False):
        super().__init__()
        from .nets import CandNet
        self.cls_width, self.cls_depth, self.d_cand, self.leak = cls_width, cls_depth, d_cand, leak
        # leak = True（植入错误“摸牌网络看到下一次摸牌”的对照网络）：s 的最后 5 列是泄漏特征（ValueFunction3 / train3 把它们接在状态向量后面），
        # 类别分支多看这 5 列，与 VAL-2 的泄漏网络同一做法（泄漏特征与类别描述在网络里直接交互）
        self.cb = CandNet(FT.FC + (5 if leak else 0), FT.FK_DRAW, cls_width, cls_depth)
        self.register_buffer("ktab", torch.as_tensor(FT.CLS_TABLE, dtype=torch.float32))

    ragged = True

    def forward(self, s: torch.Tensor, f: torch.Tensor, cidx: torch.Tensor, need: torch.Tensor | None = None) -> torch.Tensor:
        cls = f[..., self.d_cand].long().clamp(0, 11)
        x = torch.cat([s[:, :FT.FC], s[:, -5:]], dim=1) if self.leak else s[:, :FT.FC]
        if cls.shape[1] < 12:
            return self.cb(x, self.ktab[cls])
        if self.ragged:
            base = ragged_cb_table(self.cb, self.ktab, x, cls, f[..., 0], need)
        else:
            base = self.cb.forward_table(x, self.ktab)
        return base.gather(1, cls[..., None].expand(-1, -1, 16))

    def spec(self) -> dict:
        d = dict(cls_width=self.cls_width, cls_depth=self.cls_depth, d_cand=self.d_cand)
        if self.leak:
            d["leak"] = True
        return d


class DealNet3(nn.Module):
    def __init__(self, d_ctx: int = FT.FC, d_hand: int = F3.F_DEAL_HAND, emb: int = 128, width: int = 512, nblk: int = 3,
                 drop: float = 0.0):
        super().__init__()
        self.d_ctx, self.d_hand, self.emb, self.width, self.nblk, self.drop = d_ctx, d_hand, emb, width, nblk, drop
        self.psi = nn.Sequential(nn.Linear(d_hand, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.ctx = nn.Linear(d_ctx, width)
        self.comb = nn.Linear(4 * emb, width, bias=False)
        self.blocks = nn.ModuleList([ResBlock(width, drop) for _ in range(nblk)])
        self.ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, 16)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, hf: torch.Tensor, perms: torch.Tensor) -> torch.Tensor:
        """x (N,d_ctx)，hf (N,4,d_hand) 实际发到各座位的手牌特征，perms (K,4) long → (N,K,16)。
        分配 j：座位 s 拿到原来第 perms[j,s] 副手牌。"""
        e = self.psi(hf)                                                    # (N,4,E)
        g = e[:, perms, :].reshape(e.shape[0], perms.shape[0], 4 * self.emb)   # (N,K,4E)
        z = self.act(self.ctx(x)[:, None, :] + self.comb(g))
        for b in self.blocks:
            z = b(z)
        return dc_project(self.out(self.ln(z)))

    def spec(self) -> dict:
        d = dict(d_ctx=self.d_ctx, d_hand=self.d_hand, emb=self.emb, width=self.width, nblk=self.nblk)
        if self.drop > 0:
            d["drop"] = self.drop
        return d


class EnsembleNet3(nn.Module):
    """若干个 CandNet3 的平均：同一个状态向量、同一组候选特征，输出取算术平均。平均仍满足“行和列和为 0”，修正项的期望仍为 0。"""

    def __init__(self, members: list):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, s: torch.Tensor, f: torch.Tensor, cidx: torch.Tensor, need: torch.Tensor | None = None) -> torch.Tensor:
        out = self.members[0](s, f, cidx, need=need)
        for m in self.members[1:]:
            out = out + m(s, f, cidx, need=need)
        return out / len(self.members)

    def spec(self) -> dict:
        return dict(members=[m.spec() for m in self.members])


def count_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def save_net3(net: nn.Module, path: str, extra: dict | None = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cls = type(net).__name__
    torch.save(dict(cls=cls, spec=net.spec(), state={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    extra=extra or {}), path)


def load_net3(path: str, device: str = "cuda") -> nn.Module:
    d = torch.load(path, map_location="cpu", weights_only=False)
    if d["cls"] == "EnsembleNet3":
        net = EnsembleNet3([CandNet3(**sp) for sp in d["spec"]["members"]])
    else:
        net = {"CandNet3": CandNet3, "DealNet3": DealNet3, "ClsNet3": ClsNet3}[d["cls"]](**d["spec"])
    net.load_state_dict(d["state"])
    return net.to(device).eval()


# ------------------------------------------------------------------ 估值函数接口
def _batch_to(b: dict, device: str) -> dict:
    return {k: (v if isinstance(v, torch.Tensor) and v.device.type == device else torch.as_tensor(v).to(device, non_blocking=True))
            for k, v in b.items()}


@dataclass
class ValueFunction3:
    """draw：CandNet3（摸牌，level L2 或 L3 决定节点状态向量）；ind：CandNet3 或 VAL-2 的 CandNet；deal：DealNet3 或 CandNet。
    ind_new / deal_new 为 True 表示用第 4 级的新网络与新输入，否则沿用第 1 级的 CandNet 与旧输入（接口见 luck/nets.ValueFunction）。"""
    draw: nn.Module
    ind: nn.Module
    deal: nn.Module
    level: str = "L3"
    ind_new: bool = False
    deal_new: bool = False
    leak: bool = False
    device: str = "cuda"
    old: object = field(default=None)       # 旧式 ValueFunction（用旧输入的指示牌 / 配牌网络），ind_new / deal_new 为假时使用

    @torch.no_grad()
    def draw_L(self, b: dict, gen: torch.Generator | None = None, plant: str | None = None):
        """b：摸牌节点一批字段（ctx、hand、meld、rflag、recent、riich、dora、mask、n37p、tile、leak，np 或 torch）。"""
        b = _batch_to(b, self.device)
        n37 = F3.unpack_n37(b["n37p"])
        D = F3.prep_state(b, n37)
        s = F3.state_vec(D, self.level)
        if self.leak:
            s = torch.cat([s, _leak_feats(b["leak"])], dim=1)
        N = s.shape[0]
        cidx = torch.arange(37, device=s.device)[None, :].expand(N, 37)
        f = F3.cand_feats(D, cidx, "L2" if self.level == "L2" else "L3")
        tile = b["tile"].long()
        rag = getattr(self.draw, "ragged", None)
        if plant == "badcnt" and rag is not None:
            self.draw.ragged = False          # 植入“他家手牌当作未见牌”时，权重不为 0 的类别可能没有未见牌：这时 12 类全算，保证只错在权重上
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                out = self.draw(s, f, cidx, need=tile)
        finally:
            if rag is not None:
                self.draw.ragged = rag
        out = out.float()
        w = n37
        if plant == "badcnt":
            h37 = hand37(b["hand"])
            a = D["a"]
            oth = h37.sum(1) - h37[torch.arange(N, device=s.device), a]
            w = n37 + oth
        p = w / w.sum(1, keepdim=True)
        bar = (p[:, :, None] * out).sum(1)
        ar = torch.arange(N, device=s.device)
        a = D["a"]
        L = FT.to_abs((out[ar, tile] - bar).reshape(-1, 4, 4), a)
        if gen is None:
            return L
        act2 = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, FT.to_abs((out[ar, act2] - bar).reshape(-1, 4, 4), a)

    @torch.no_grad()
    def ind_L(self, b: dict, gen: torch.Generator | None = None):
        """b：指示牌节点一批字段（ctx、hand、…、mask、n (N,37)、inc (N,37,4)、tile）。"""
        b = _batch_to(b, self.device)
        n37 = b["n"].float()
        D = F3.prep_state(b, n37)
        N = n37.shape[0]
        cidx = torch.arange(37, device=n37.device)[None, :].expand(N, 37)
        s = F3.state_vec(D, self.level)
        f = F3.ind_cand_feats(D, b["inc"], cidx)
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.ind(s, f, cidx)
        out = out.float()
        p = n37 / n37.sum(1, keepdim=True)
        bar = (p[:, :, None] * out).sum(1)
        ar = torch.arange(N, device=n37.device)
        a = D["a"]
        L = FT.to_abs((out[ar, b["tile"].long()] - bar).reshape(-1, 4, 4), a)
        if gen is None:
            return L
        t2 = torch.multinomial(p, 1, generator=gen)[:, 0]
        return L, FT.to_abs((out[ar, t2] - bar).reshape(-1, 4, 4), a)

    @torch.no_grad()
    def deal_L(self, b: dict, gen: torch.Generator | None = None):
        """b：配牌节点一批字段（ctx、hand (N,4,13)、mask (N,4)、kdeal (N,32)）。"""
        b = _batch_to(b, self.device)
        x = FT.deal_ctx_features(b["ctx"])
        hf = F3.deal_hand_feats(b["hand"], b["mask"], b["kdeal"])
        perms = torch.as_tensor(FT.PERMS, device=x.device)
        with torch.autocast("cuda", dtype=torch.float16):
            out = self.deal(x, hf, perms)
        out = out.float()
        mean = out.mean(1)
        L = (out[:, 0] - mean).reshape(-1, 4, 4)
        if gen is None:
            return L
        j = torch.randint(0, out.shape[1], (out.shape[0],), generator=gen, device=out.device)
        return L, (out[torch.arange(out.shape[0], device=out.device), j] - mean).reshape(-1, 4, 4)


def hand37(hand: torch.Tensor) -> torch.Tensor:
    """(N,4,13) uint8 → (N,4,37) float 按 type37 的计数（绝对座位）。"""
    N = hand.shape[0]
    idx = hand.long().clamp(max=37)
    cnt = torch.zeros(N, 4, 38, device=hand.device)
    cnt.scatter_add_(2, idx, torch.ones_like(idx, dtype=torch.float))
    return cnt[:, :, :37]


def _leak_feats(leak: torch.Tensor) -> torch.Tensor:
    """(N,2) int8 → (N,5)：标记、下一位摸牌者的相对座位（相对于当前摸牌者）独热。"""
    l = leak.long()
    oh = torch.nn.functional.one_hot(l[:, 1].clamp(0, 3), 4).float()
    return torch.cat([l[:, :1].float(), oh], dim=1)
