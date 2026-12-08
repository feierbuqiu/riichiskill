"""GPU 上的特征构造：内核输出的整数记录 → 小网络的输入。

所有座位相关的量都换成“相对参照座位”的顺序（参照座位：摸牌者 / 开杠者 / 开局时的亲家；配牌节点用绝对座位）：
相对座位 j 对应绝对座位 (参照 + j) mod 4；网络输出的 4×4 表（相对座位 × 名次）用 unrotate 换回绝对座位。
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F

from . import kernel as K

FC = 80                      # 上下文特征数
FK_DRAW = 5                  # 摸牌候选类别特征数：imp、dd、hot 的三个取值
FK_IND = 6                   # 指示牌候选特征数
FK_DEAL = 32                 # 配牌候选特征数（四副手牌各 8 个特征）
PERMS = np.array(list(itertools.permutations(range(4))), np.int64)        # 24 种分配，第 0 个是恒等


def _cls_table() -> np.ndarray:
    t = np.zeros((K.N_CLS, FK_DRAW), np.float32)
    for c in range(K.N_CLS):
        imp, dd, hot = c // 6, (c // 3) % 2, c % 3
        t[c, 0] = imp
        t[c, 1] = dd
        t[c, 2 + hot] = 1.0
    return t


CLS_TABLE = _cls_table()


def rot_idx(a: torch.Tensor) -> torch.Tensor:
    return (a[:, None] + torch.arange(4, device=a.device)[None, :]) % 4


def to_rel(x4: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """(N, 4, ...) 绝对座位 → 相对座位。"""
    idx = rot_idx(a)
    if x4.dim() == 2:
        return x4.gather(1, idx)
    shape = idx.shape + (1,) * (x4.dim() - 2)
    return x4.gather(1, idx.view(shape).expand(-1, -1, *x4.shape[2:]))


def to_abs(x4: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """相对座位 → 绝对座位：绝对座位 s 的值是相对座位 (s − a) mod 4 的值。"""
    idx = (torch.arange(4, device=a.device)[None, :] - a[:, None]) % 4
    if x4.dim() == 2:
        return x4.gather(1, idx)
    shape = idx.shape + (1,) * (x4.dim() - 2)
    return x4.gather(1, idx.view(shape).expand(-1, -1, *x4.shape[2:]))


def ctx_features(ctx: torch.Tensor) -> torch.Tensor:
    """(N, 48) int16 → (N, FC) float32。"""
    c = ctx.long()
    a = c[:, K.C_SEAT].clamp(0, 3)
    ridx = c[:, K.C_RIDX].clamp(0, 15)
    pts_abs = c[:, K.C_PTS:K.C_PTS + 4].float()
    rank_abs = (pts_abs[:, None, :] > pts_abs[:, :, None]).sum(-1).float()
    def blk(col, cast=True):
        return to_rel(c[:, col:col + 4], a)
    pts = to_rel(pts_abs, a)
    rank = to_rel(rank_abs, a)
    reach = blk(K.C_REACH).clamp(0, 2)
    sh = blk(K.C_SH).clamp(-1, 6)
    parts = [
        F.one_hot(c[:, K.C_KIND].clamp(0, 3), 4).float(),
        F.one_hot((ridx // 4).clamp(max=3), 4).float(),
        F.one_hot(ridx % 4, 4).float(),
        (ridx.float() / 15.0)[:, None],
        (c[:, K.C_HONBA].clamp(0, 8).float() / 4.0)[:, None],
        (c[:, K.C_KYOTAKU].clamp(0, 8).float() / 4.0)[:, None],
        (c[:, K.C_NRCH].clamp(0, 4).float() / 4.0)[:, None],
        F.one_hot((c[:, K.C_OYA] - a) % 4, 4).float(),
        ((pts - 250.0) / 100.0).clamp(-3, 6),
        rank / 3.0,
        (c[:, K.C_WALL].float() / 70.0)[:, None],
        (c[:, K.C_TURN].clamp(0, 25).float() / 20.0)[:, None],
        (c[:, K.C_NKAN].clamp(0, 4).float() / 4.0)[:, None],
        (c[:, K.C_TOTAL].float() / 84.0)[:, None],
        F.one_hot(reach, 3).float().reshape(-1, 12),
        blk(K.C_NMELD).clamp(0, 4).float() / 4.0,
        blk(K.C_NOPEN).clamp(0, 4).float() / 4.0,
        (sh.float() + 1.0) / 7.0,
        F.one_hot(sh[:, 0] + 1, 8).float(),
        blk(K.C_EFF).clamp(0, 100).float() / 50.0,
        blk(K.C_DORA).clamp(0, 12).float() / 6.0,
        blk(K.C_FUR).clamp(0, 1).float(),
        blk(K.C_NDISC).clamp(0, 25).float() / 20.0,
    ]
    out = torch.cat(parts, dim=1)
    assert out.shape[1] == FC, out.shape
    return out


def deal_ctx_features(ctx: torch.Tensor) -> torch.Tensor:
    """配牌节点：用绝对座位（参照座位 = 0），只保留配牌之前已知的量：局序、本场、供托、亲家、点数。"""
    c = ctx.clone()
    c[:, K.C_SEAT] = 0
    for col, n in ((K.C_REACH, 4), (K.C_NMELD, 4), (K.C_NOPEN, 4), (K.C_SH, 4), (K.C_EFF, 4), (K.C_DORA, 4),
                   (K.C_FUR, 4), (K.C_NDISC, 4)):
        c[:, col:col + n] = 0
    c[:, K.C_WALL] = 70
    c[:, K.C_TURN] = 0
    c[:, K.C_NKAN] = 0
    c[:, K.C_TOTAL] = 84
    c[:, K.C_NRCH] = 0
    c[:, K.C_KIND] = 2
    return ctx_features(c)


def hand_features(kd: torch.Tensor) -> torch.Tensor:
    """(N, 32) int16 配牌特征 → (N, 4, 8) float32（按发到的座位的顺序）。"""
    h = kd.float().reshape(-1, 4, K.DF)
    sc = torch.tensor([1 / 6.0, 1 / 50.0, 1 / 3.0, 1 / 6.0, 1 / 3.0, 1 / 13.0, 1 / 13.0, 1 / 13.0], device=kd.device)
    return h * sc


def deal_cands(hf: torch.Tensor) -> torch.Tensor:
    """(N, 4, 8) → (N, 24, 32)：每种分配下各座位拿到的手牌特征（分配 j：座位 s 拿到原来第 PERMS[j, s] 副手牌）。"""
    P = torch.as_tensor(PERMS, device=hf.device)
    g = hf[:, P, :]                      # (N, 24, 4, 8)
    return g.reshape(hf.shape[0], 24, 32)


def ind_cands(inc: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """(N, 37, 4) int8 每种候选指示牌带来的各座位宝牌增量（绝对座位）→ (N, 37, FK_IND) float32（相对座位）。"""
    x = inc.float()
    idx = rot_idx(a)[:, None, :].expand(-1, x.shape[1], -1)
    xr = x.gather(2, idx)
    tot = xr.sum(-1, keepdim=True)
    return torch.cat([xr / 3.0, (tot > 0).float(), tot / 6.0], dim=2)
