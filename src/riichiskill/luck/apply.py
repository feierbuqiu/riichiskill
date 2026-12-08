"""把估值函数用在一整年的对局上：每个随机节点的修正项 L，按小局累加成 (行数, 4, 4)，并累计每个格子的零均值检验量。

流水线：线程池里的内核（Numba，释放 GIL）按块产出整数记录 → 主线程把记录送上显卡，用估值函数算 L →
按小局行号累加（float64）。格子 = 节点种类（6）× 巡目段（5）× 摸牌者状态（3）× 他家立直数（3）× 参照座位的向听数（5）；
配牌节点的格子换成发牌之前就知道的量（deal_cell），因为发牌后的向听数是发牌结果本身，不能拿来分格。
每个格子对每个相对座位（0 = 参照座位）累计两个标量的 Σ L、Σ L² 与个数：标量 0 = 平均顺位尺度 Σ_r (r+1) L[r]，标量 1 = 一位概率的修正项。
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import common as C
from . import feat as FT
from . import kernel as K
from .nets import ValueFunction
from .prep import YearData, run_chunk

NTYPE = 6                       # 0 开局宝牌指示牌 1 摸牌 2 岭上牌 3 杠宝牌指示牌 4 里宝 5 配牌
N_CELL = NTYPE * 5 * 3 * 3 * 5
KIND_TO_TYPE = torch.tensor([1, 2, 0, 3])
W_RANK = torch.tensor([1.0, 2.0, 3.0, 4.0])


def cell_of(ctx: torch.Tensor, ntype: torch.Tensor) -> torch.Tensor:
    c = ctx.long()
    a = c[:, K.C_SEAT].clamp(0, 3)
    turn = c[:, K.C_TURN]
    seg = ((turn - 1).clamp(min=0) // 3).clamp(max=4)
    reach = c[:, K.C_REACH:K.C_REACH + 4]
    ra = reach.gather(1, a[:, None])[:, 0]
    nop = c[:, K.C_NOPEN:K.C_NOPEN + 4].gather(1, a[:, None])[:, 0]
    pst = torch.where(ra >= 1, torch.ones_like(ra), torch.where(nop > 0, torch.full_like(ra, 2), torch.zeros_like(ra)))
    oth = ((reach >= 1).long().sum(1) - (ra >= 1).long()).clamp(max=2)
    sh = c[:, K.C_SH:K.C_SH + 4].gather(1, a[:, None])[:, 0].clamp(0, 4)
    return (((ntype * 5 + seg) * 3 + pst) * 3 + oth) * 5 + sh


def deal_cell(ctx: torch.Tensor) -> torch.Tensor:
    """配牌节点的格子：只用发牌之前就知道的量（局序所在的风、本场数、供托数、局序内的亲家位置）。
    其余节点的格子里有“参照座位的向听数”，对配牌节点那是发牌的结果本身，不能用来分格。"""
    c = ctx.long()
    ridx = c[:, K.C_RIDX]
    seg = (ridx // 4).clamp(0, 4)
    pst = c[:, K.C_HONBA].clamp(0, 2)
    oth = c[:, K.C_KYOTAKU].clamp(0, 2)
    sh = (ridx % 4).clamp(0, 4)
    return (((5 * 5 + seg) * 3 + pst) * 3 + oth) * 5 + sh


class CellAcc:
    """格子累计量（显卡上，float64）：n (T,)，s1、s2 (T, 4, 2)。"""

    def __init__(self, device: str = "cuda"):
        self.n = torch.zeros(N_CELL, dtype=torch.float64, device=device)
        self.s1 = torch.zeros(N_CELL, 4, 2, dtype=torch.float64, device=device)
        self.s2 = torch.zeros(N_CELL, 4, 2, dtype=torch.float64, device=device)
        self.w = W_RANK.to(device)

    def add(self, cell: torch.Tensor, L_rel: torch.Tensor) -> None:
        """L_rel (N, 4, 4)：相对座位 × 名次。"""
        L = L_rel.double()
        v = torch.stack([(L * self.w.double()).sum(-1), L[:, :, 0]], dim=-1)          # (N, 4, 2)
        self.n.index_add_(0, cell, torch.ones_like(cell, dtype=torch.float64))
        self.s1.index_add_(0, cell, v)
        self.s2.index_add_(0, cell, v * v)

    def numpy(self) -> dict:
        return dict(cell_n=self.n.cpu().numpy(), cell_s1=self.s1.cpu().numpy(), cell_s2=self.s2.cpu().numpy())


def apply_year(yd: YearData, vf: ValueFunction, game_sel: np.ndarray | None = None, plant: str | None = None,
               workers: int = 5, chunk_games: int = 1500, cats=("deal", "ind", "draw"), device: str = "cuda",
               node_batch: int = 32768, log=None, max_chunks: int | None = None, null_twin: bool = False) -> dict:
    """返回 dict(rows=选中对局的整年小局行号, deal/ind/draw=(n,4,4) float32, cell_*=格子累计量, stats=...)。
    null_twin=True（只用于没有植入错误的运行）：每个节点另按同一组概率抽一个“孪生”结果，算同样的修正项，累计到 sim_cell_*；
    孪生满足零假设，用来校准格子 z 检验自身的分布（重尾格子里 z 的离散度本来就大于 1）。
    plant：None 或 "badcnt"（候选质量把他家手牌也当作未见牌）、"leak"（摸牌网络看到下一次摸牌的信息，需要 leak 网络）、
    "leaknow"（摸牌网络看到这一次要摸的牌的类别，需要 leaknow 网络）、"sign"（摸牌项符号取反）。"""
    t0 = time.time()
    keep = yd.gt["keep"] if game_sel is None else (yd.gt["keep"] & game_sel)
    rowmask = np.repeat(keep, yd.cnt)
    rows = np.nonzero(rowmask)[0]
    row_pos = np.full(len(rowmask), -1, np.int64)
    row_pos[rows] = np.arange(len(rows))
    row_pos_t = torch.from_numpy(row_pos).to(device)
    n_sel = len(rows)
    acc = {c: torch.zeros((n_sel, 4, 4), dtype=torch.float64, device=device) for c in cats}
    cells = CellAcc(device)
    twin = None
    if null_twin and plant is None:
        twin = dict(cells=CellAcc(device), gen=torch.Generator(device=device).manual_seed(20260000 + yd.year))
    ranges = yd.chunk_ranges(chunk_games, mask=keep)
    if max_chunks is not None:
        ranges = ranges[:max_chunks]
    track = plant == "badcnt"
    stats = dict(nodes_draw=0, nodes_ind=0, nodes_deal=0, kernel_bad_kyoku=0, overflow=0)
    adj = np.zeros(3)

    def produce(rg):
        gi0, gi1 = rg
        return run_chunk(yd, gi0, gi1, sample_q=65536, game_sel=keep[gi0:gi1], track_hands=track)

    wait = 0.0
    with ThreadPoolExecutor(workers) as ex:
        it = iter(ranges)
        futs = deque()
        for _ in range(workers + 2):
            rg = next(it, None)
            if rg is not None:
                futs.append(ex.submit(produce, rg))
        while futs:
            tw = time.time()
            out = futs.popleft().result()
            wait += time.time() - tw
            rg = next(it, None)
            if rg is not None:
                futs.append(ex.submit(produce, rg))
            stats["kernel_bad_kyoku"] += int(((out["sel"] == 1) & (out["k_ok"] == 0)).sum())
            stats["overflow"] += int(out["status"])
            _consume(out, vf, acc, cells, row_pos_t, plant, device, node_batch, stats, cats, adj, twin)
    res = dict(rows=rows, stats=stats, adj=adj)
    for c in cats:
        res[c] = acc[c].float().cpu().numpy()
    res.update(cells.numpy())
    if twin is not None:
        res.update({"sim_" + k: v for k, v in twin["cells"].numpy().items()})
    stats["seconds"] = round(time.time() - t0, 1)
    stats["wait_for_kernel_seconds"] = round(wait, 1)
    stats["games"] = int(keep.sum())
    if log:
        log(f"apply {yd.year}: {stats}")
    return res


def _to_t(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


def _consume(out, vf, acc, cells, row_pos_t, plant, device, B, stats, cats, adj, twin=None):
    kt = KIND_TO_TYPE.to(device)
    w64 = W_RANK.to(device).double()
    if "draw" in cats and out["nd"]:
        nd = out["nd"]
        carry_u = carry_k = None
        for s in range(0, nd, B):
            sl = slice(s, min(s + B, nd))
            ctx = _to_t(out["d_ctx"][sl], device)
            cnt = _to_t(out["d_cntbad"][sl] if plant == "badcnt" else out["d_cnt"][sl], device)
            act = _to_t(out["d_act"][sl], device)
            extra = None
            if plant == "leak":
                lk = _to_t(out["d_leak"][sl], device).long()
                extra = torch.cat([lk[:, :1].float(), torch.nn.functional.one_hot(lk[:, 1].clamp(0, 3), 4).float()], 1)
            elif plant == "leaknow":
                extra = torch.nn.functional.one_hot(act.long(), K.N_CLS).float()
            L = vf.draw_L(ctx, cnt, act, extra, gen=None if twin is None else twin["gen"])
            if twin is not None:
                L, L2 = L
            if plant == "sign":
                L = -L
            kr = _to_t(out["d_krow"][sl], device).long()
            rows = row_pos_t[kr]
            acc["draw"].index_add_(0, rows, L.double())
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)
            ntype = kt[ctx[:, K.C_KIND].long()]
            cells.add(cell_of(ctx, ntype), FT.to_rel(L, a))
            if twin is not None:
                twin["cells"].add(cell_of(ctx, ntype), FT.to_rel(L2, a))
            # 相邻摸牌节点的修正项乘积（跨节点不相关的检验）：同一小局内相邻两个摸牌节点各座位平均顺位尺度修正项之积的座位合计
            U = (L.double() * w64).sum(-1)
            if carry_u is not None:
                U = torch.cat([carry_u, U])
                kr = torch.cat([carry_k, kr])
            P = (U[:-1] * U[1:]).sum(1)
            same = kr[:-1] == kr[1:]
            P = P[same]
            adj[0] += float(P.numel())
            adj[1] += float(P.sum())
            adj[2] += float((P * P).sum())
            carry_u, carry_k = U[-1:], kr[-1:]
        stats["nodes_draw"] += nd
    if "ind" in cats and out["ni"]:
        ni = out["ni"]
        for s in range(0, ni, B // 8):
            sl = slice(s, min(s + B // 8, ni))
            ctx = _to_t(out["i_ctx"][sl], device)
            L = vf.ind_L(ctx, _to_t(out["i_n"][sl], device), _to_t(out["i_inc"][sl], device),
                         _to_t(out["i_tile"][sl], device), gen=None if twin is None else twin["gen"])
            if twin is not None:
                L, L2 = L
            rows = row_pos_t[_to_t(out["i_krow"][sl], device).long()]
            acc["ind"].index_add_(0, rows, L.double())
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)
            ntype = kt[ctx[:, K.C_KIND].long()]
            cells.add(cell_of(ctx, ntype), FT.to_rel(L, a))
            if twin is not None:
                twin["cells"].add(cell_of(ctx, ntype), FT.to_rel(L2, a))
        stats["nodes_ind"] += ni
    if "deal" in cats and out["ni"]:
        m = out["i_ev"] < 0
        if m.any():
            ctx = _to_t(out["i_ctx"][m], device)
            kk = out["i_krow"][m]
            kd = _to_t(out["k_deal"][kk - out["k_lo"]], device)
            L = vf.deal_L(ctx, kd, gen=None if twin is None else twin["gen"])
            if twin is not None:
                L, L2 = L
            rows = row_pos_t[_to_t(kk, device).long()]
            acc["deal"].index_add_(0, rows, L.double())
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)          # 亲家
            cells.add(deal_cell(ctx), FT.to_rel(L, a))
            if twin is not None:
                twin["cells"].add(deal_cell(ctx), FT.to_rel(L2, a))
            stats["nodes_deal"] += int(m.sum())
