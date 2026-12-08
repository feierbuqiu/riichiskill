"""第 2 级起的 GPU 特征：把内核记录里的整数字段（手牌、副露、牌河、最近舍牌、立直巡目、宝牌指示牌、有效进张掩码、未见牌）
变成节点状态向量和“候选牌”特征。座位一律换成相对座位（参照座位 = 摸牌者 / 开杠者 / 开局时的亲家）。

节点状态向量（draw / ind）：ctx 特征 80 + 手牌计数 + 副露 + 牌河（打过哪些牌种）+ 最近 6 张 + 立直巡目 + 宝牌 + 有效进张掩码 + 未见牌。
level="L2" 时只用 ctx 特征 80（候选特征仍是 37 种牌各自的精确特征）。
候选特征（draw）：37 种牌（赤五单列）各自的 未见枚数、是否进张（摸到之后向听数下降）、摸到之后的向听数（-1 = 自摸和了）、
自己手里这一牌种的枚数与同花色左右各两格的枚数、同一窗口里的未见枚数、宝牌增量、他家听牌面 / 现物 / 立直后现物、被打出过的人数。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from riichiskill.tiles import dora_of_indicator, to34

from . import feat as FT
from . import kernel as K

T34 = torch.tensor([to34(t) for t in range(37)], dtype=torch.long)
DORA_NEXT = torch.tensor([dora_of_indicator(i) for i in range(34)], dtype=torch.long)
RED_KIND = torch.tensor([4, 13, 22], dtype=torch.long)

F_CAND_CONT = 32               # 候选的连续特征个数
F_CAND = F_CAND_CONT + 1       # 第 33 列：12 类候选类别的编号（imp×6 + dd×3 + 他家听牌面等级），供网络里的“类别分支”取用，不当作数值特征
F_STATE_L3 = 80 + 4 * 37 + 4 * 34 + 4 * 5 + 4 * 34 + 4 * 34 + 4 * 3 + 4 * 3 + 35 + 4 * 34 + 37
F_STATE_L2 = 80


def _win_table() -> torch.Tensor:
    """(34, 5)：牌种 t 同花色左右各两格的牌种下标（超出花色或字牌为 34 = 填充位）。第 2 列是 t 自己。"""
    w = np.full((34, 5), 34, np.int64)
    for t in range(34):
        w[t, 2] = t
        if t < 27:
            pos = t % 9
            for j, off in enumerate((-2, -1, 1, 2)):
                if 0 <= pos + off <= 8:
                    w[t, (0, 1, 3, 4)[j]] = t + off
    return torch.as_tensor(w)


WIN = _win_table()


_DEV_CACHE: dict = {}


def _dev(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """常量表放到 ref 所在的设备（每个设备只复制一次）。"""
    key = (id(t), str(ref.device))
    v = _DEV_CACHE.get(key)
    if v is None:
        v = t.to(ref.device)
        _DEV_CACHE[key] = v
    return v


def bits34(x: torch.Tensor) -> torch.Tensor:
    """int64 位掩码 (...) → (..., 34) 0/1 float。"""
    sh = torch.arange(34, device=x.device)
    return ((x.long()[..., None] >> sh) & 1).float()


def unpack_n37(p: torch.Tensor) -> torch.Tensor:
    """(N,19) uint8 半字节压缩 → (N,37) float。第 c 种牌在第 c//2 个字节里，偶数在低四位，奇数在高四位。"""
    q = p.to(torch.int16)
    lo, hi = q & 15, (q >> 4) & 15
    return torch.stack([lo, hi], dim=2).reshape(q.shape[0], 38)[:, :37].float()


def hand_counts(hand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,4,13) uint8（空位 255）→ 牌种计数 (N,4,34)（赤五计入五）与赤五标记 (N,4,3)。"""
    N = hand.shape[0]
    idx = hand.long().clamp(max=37)
    cnt = torch.zeros(N, 4, 38, device=hand.device)
    cnt.scatter_add_(2, idx, torch.ones_like(idx, dtype=torch.float))
    t34 = _dev(T34, hand)
    c34 = torch.zeros(N, 4, 34, device=hand.device)
    c34.index_add_(2, t34, cnt[:, :, :37])
    red = cnt[:, :, 34:37].clone()
    return c34, red


def meld_counts(meld: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,4,4) uint8 副露码 → 副露里各牌种的枚数 (N,4,34)、各种类的个数 (N,4,5)（吃、碰、大明杠、暗杠、加杠）。"""
    v = meld.long() - 1
    valid = (v >= 0).float()
    v = v.clamp(min=0)
    typ = v // 34
    kind = v % 34
    oh = F.one_hot(kind, 34).float() * valid[..., None]                     # (N,4,4,34)
    mult = torch.tensor([0.0, 3.0, 4.0, 4.0, 4.0], device=meld.device)[typ]    # 吃单列
    ischi = ((typ == 0).float() * valid)[..., None]
    chi = ischi * (oh + torch.roll(oh, 1, dims=-1) + torch.roll(oh, 2, dims=-1))
    other = oh * mult[..., None] * (typ != 0).float()[..., None]
    mc = (chi + other).sum(2)
    tc = F.one_hot(typ, 5).float() * valid[..., None]
    return mc, tc.sum(2)


def recent_feats(recent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,4,6) uint8 → 最近 6 张里各牌种的枚数 (N,4,34)、(有效张数, 摸切张数, 被鸣张数)/6 (N,4,3)。"""
    v = recent.long() - 1
    valid = (v >= 0).float()
    v = v.clamp(min=0)
    kind = v % 34
    called = ((v // 34) % 2).float() * valid
    tsumo = (v // 68).float() * valid
    rk = (F.one_hot(kind, 34).float() * valid[..., None]).sum(2)
    rs = torch.stack([valid.sum(2), tsumo.sum(2), called.sum(2)], dim=2) / 6.0
    return rk, rs


def dora_mult(dora: torch.Tensor) -> torch.Tensor:
    """(N,5) uint8 指示牌的牌种（255 = 空）→ 宝牌牌种的重数 (N,34)。"""
    v = dora.long()
    valid = (v < 34).float()
    nxt = _dev(DORA_NEXT, dora)[v.clamp(max=33)]
    return (F.one_hot(nxt, 34).float() * valid[..., None]).sum(1)


def prep_state(b: dict, n37: torch.Tensor) -> dict:
    """b：一批节点的整数字段（已在 GPU 上；键见 pool.py：ctx、hand、meld、rflag、recent、riich、dora、mask）。n37 (N,37) float 未见牌。
    返回相对座位的派生量（字典），state_vec / cand_feats 都用它。"""
    ctx = b["ctx"]
    c = ctx.long()
    a = c[:, K.C_SEAT].clamp(0, 3)
    c34, red = hand_counts(b["hand"])
    mc, tc = meld_counts(b["meld"])
    rb = bits34(b["rflag"])
    rk, rs = recent_feats(b["recent"])
    mb = bits34(b["mask"])
    nd = c[:, K.C_NDISC:K.C_NDISC + 4].float()
    ri = b["riich"].float()
    decl = (ri < 255).float()
    rr = torch.stack([decl, decl * ri / 20.0, decl * ((nd - ri).clamp(0, 12) / 10.0)], dim=2)      # (N,4,3)
    D = dict(a=a, ctx=ctx, n37=n37)
    for name, x in (("c34", c34), ("red", red), ("mc", mc), ("tc", tc), ("rb", rb), ("rk", rk), ("rs", rs), ("rr", rr), ("mb", mb)):
        D[name] = FT.to_rel(x, a)
    D["dm"] = dora_mult(b["dora"])
    D["sh"] = FT.to_rel(c[:, K.C_SH:K.C_SH + 4].float(), a)
    D["fur"] = FT.to_rel(c[:, K.C_FUR:K.C_FUR + 4].float(), a)
    D["reach"] = FT.to_rel(c[:, K.C_REACH:K.C_REACH + 4].float(), a)
    n34 = torch.zeros(n37.shape[0], 34, device=n37.device)
    n34.index_add_(1, _dev(T34, n37), n37)
    D["n34"] = n34
    return D


def state_vec(D: dict, level: str = "L3") -> torch.Tensor:
    """节点状态向量：L2 只含 ctx 特征（80），L3 起含全部桌面信息。"""
    x = FT.ctx_features(D["ctx"])
    if level == "L2":
        return x
    N = x.shape[0]
    parts = [x,
             (D["c34"] / 4.0).reshape(N, -1), D["red"].reshape(N, -1),
             (D["mc"] / 4.0).reshape(N, -1), (D["tc"] / 4.0).reshape(N, -1),
             D["rb"].reshape(N, -1), (D["rk"] / 3.0).reshape(N, -1), D["rs"].reshape(N, -1), D["rr"].reshape(N, -1),
             D["dm"] / 2.0, (D["dm"].sum(1, keepdim=True) / 5.0),
             D["mb"].reshape(N, -1), D["n37"] / 4.0]
    out = torch.cat(parts, dim=1)
    assert out.shape[1] == F_STATE_L3, out.shape
    return out


def _gather_pad(x34: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x34 (N,34)，idx (N,K,5)（34 = 填充）→ (N,K,5)，填充位取 0。"""
    xp = F.pad(x34, (0, 1))
    N, Kc, w = idx.shape
    return xp.gather(1, idx.reshape(N, Kc * w)).reshape(N, Kc, w)


L2_ZERO_COLS = [22, 23, 25, 26, 28, 29, 30, 31]      # 第 2 级不含牌河信息：他家现物、立直后现物、被打出过的人数（第 3 级起才有）
_L2_MASK = torch.ones(F_CAND_CONT)
_L2_MASK[L2_ZERO_COLS] = 0.0


def cand_feats(D: dict, cidx: torch.Tensor, level: str = "L3") -> torch.Tensor:
    """摸牌节点的候选特征：cidx (N,K) 候选牌（type37）→ (N,K,F_CAND)。
    level="L2"：与第 3 级同一套特征，但把依赖牌河的 8 列（L2_ZERO_COLS）置 0，第 2 级的输入因此只有“手牌与未见牌的精确特征 + 他家听牌面”。"""
    dev = cidx.device
    N, Kc = cidx.shape
    t34 = _dev(T34, cidx)[cidx]                                                # (N,K)
    red = (cidx >= 34).float()
    n37 = D["n37"]
    n_c = n37.gather(1, cidx) / 4.0
    n_kind = D["n34"].gather(1, t34) / 4.0
    imp = D["mb"][:, 0, :].gather(1, t34)
    sh0 = D["sh"][:, 0:1]
    win = imp * (sh0 == 0).float()
    sh_after = (sh0 - imp).clamp(-1, 3)
    sh_oh = F.one_hot((sh_after + 1).long(), 5).float()
    win_idx = _dev(WIN, cidx)[t34]                                              # (N,K,5)
    own = _gather_pad(D["c34"][:, 0, :], win_idx) / 4.0
    unseen = _gather_pad(D["n34"], win_idx) / 4.0
    dm = D["dm"].gather(1, t34) / 2.0
    opp = []
    lvl = torch.zeros_like(imp)
    for j in (1, 2, 3):
        hot = D["mb"][:, j, :].gather(1, t34) * (D["sh"][:, j:j + 1] == 0).float() * (1.0 - D["fur"][:, j:j + 1])
        gen = D["rb"][:, j, :].gather(1, t34)
        rg = gen * (D["reach"][:, j:j + 1] >= 1).float()
        opp += [hot, gen, rg]
        lvl = torch.maximum(lvl, hot * (1.0 + (D["reach"][:, j:j + 1] >= 1).float()))          # 听牌面 1、立直中的听牌面 2
    anyd = D["rb"].sum(1).gather(1, t34)
    cls = (imp > 0).float() * 6.0 + (((dm * 2.0 + red) > 0).float()) * 3.0 + lvl                # VAL-2 的 12 个候选类别
    f = torch.cat([n_c[..., None], n_kind[..., None], imp[..., None], win[..., None], sh_oh, own, unseen, dm[..., None],
                   red[..., None], torch.stack(opp, dim=-1), (anyd / 3.0)[..., None], (anyd > 0).float()[..., None]], dim=-1)
    assert f.shape[-1] == F_CAND_CONT, f.shape
    if level == "L2":
        f = f * _dev(_L2_MASK, f)
    return torch.cat([f, cls[..., None]], dim=-1)


def ind_cand_feats(D: dict, inc: torch.Tensor, cidx: torch.Tensor) -> torch.Tensor:
    """指示牌节点的候选特征：inc (N,K,4) int8（绝对座位）、cidx (N,K) → (N,K,F_IND)：宝牌增量（相对座位）与合计、未见枚数、牌种窗口里的未见枚数。"""
    a = D["a"]
    base = FT.ind_cands(inc, a)                                                # (N,K,6)
    t34 = _dev(T34, cidx)[cidx]
    n_c = D["n37"].gather(1, cidx)[..., None] / 4.0
    n_kind = D["n34"].gather(1, t34)[..., None] / 4.0
    return torch.cat([base, n_c, n_kind], dim=-1)


F_IND = FT.FK_IND + 2


def deal_hand_feats(hand: torch.Tensor, mask: torch.Tensor, kdeal: torch.Tensor) -> torch.Tensor:
    """配牌：四副手牌（绝对座位）的特征 (N,4,79)：牌种计数 34 + 赤五标记 3 + 有效进张位 34 + 配牌摘要 8。"""
    c34, red = hand_counts(hand)
    mb = bits34(mask)
    hf = FT.hand_features(kdeal)                                                # (N,4,8)
    return torch.cat([c34 / 4.0, red, mb, hf], dim=2)


F_DEAL_HAND = 34 + 3 + 34 + 8
