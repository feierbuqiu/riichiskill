"""第 2 级起：把估值函数（ValueFunction3）用在一整年的对局上。与 apply.py 同一套累计与格子（CellAcc、cell_of、deal_cell），
差别只在：内核换成 kernel3（多输出整个桌面），摸牌节点按 37 种牌各算一次（候选头），指示牌 / 配牌节点按第 4 级的新输入或沿用旧输入。
输出的字典格式与 apply.apply_year 相同（rows、deal、ind、draw、cell_*、adj、stats），60_stats.py 直接读取。"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import common as C
from . import feat as FT
from . import kernel as K
from .apply import CellAcc, KIND_TO_TYPE, W_RANK, cell_of, deal_cell
from .net3 import ValueFunction3
from .prep import YearData, run_chunk3

DRAW_KEYS = ("ctx", "hand", "meld", "rflag", "recent", "riich", "dora", "mask", "n37p", "tile", "leak")
IND_KEYS = ("ctx", "hand", "meld", "rflag", "recent", "riich", "dora", "mask", "n", "inc", "tile")


def apply_year3(yd: YearData, vf: ValueFunction3, game_sel: np.ndarray | None = None, plant: str | None = None,
                workers: int = 5, chunk_games: int = 1500, cats=("deal", "ind", "draw"), device: str = "cuda",
                node_batch: int = 16384, log=None, max_chunks: int | None = None, null_twin: bool = False) -> dict:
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
    stats = dict(nodes_draw=0, nodes_ind=0, nodes_deal=0, kernel_bad_kyoku=0, overflow=0)
    adj = np.zeros(3)

    def produce(rg):
        gi0, gi1 = rg
        return run_chunk3(yd, gi0, gi1, sample_q=65536, game_sel=keep[gi0:gi1])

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
            _consume3(out, vf, acc, cells, row_pos_t, plant, device, node_batch, stats, cats, adj, twin)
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
        log(f"apply3 {yd.year}: {stats}")
    return res


def _t(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


def _consume3(out, vf: ValueFunction3, acc, cells, row_pos_t, plant, device, B, stats, cats, adj, twin=None):
    kt = KIND_TO_TYPE.to(device)
    w64 = W_RANK.to(device).double()
    if "draw" in cats and out["nd"]:
        nd = out["nd"]
        carry_u = carry_k = None
        for s in range(0, nd, B):
            sl = slice(s, min(s + B, nd))
            batch = {k: _t(out["d_" + k][sl], device) for k in DRAW_KEYS}
            res = vf.draw_L(batch, gen=None if twin is None else twin["gen"], plant=plant)
            L, L2 = res if twin is not None else (res, None)
            if plant == "sign":
                L = -L
            ctx = batch["ctx"]
            kr = _t(out["d_krow"][sl], device).long()
            rows = row_pos_t[kr]
            acc["draw"].index_add_(0, rows, L.double())
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)
            ntype = kt[ctx[:, K.C_KIND].long()]
            cells.add(cell_of(ctx, ntype), FT.to_rel(L, a))
            if twin is not None:
                twin["cells"].add(cell_of(ctx, ntype), FT.to_rel(L2, a))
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
        for s in range(0, ni, B // 4):
            sl = slice(s, min(s + B // 4, ni))
            ctx = _t(out["i_ctx"][sl], device)
            gen = None if twin is None else twin["gen"]
            if vf.ind_new:
                batch = {k: _t(out["i_" + k][sl], device) for k in IND_KEYS}
                res = vf.ind_L(batch, gen=gen)
            else:
                res = vf.old.ind_L(ctx, _t(out["i_n"][sl], device), _t(out["i_inc"][sl], device), _t(out["i_tile"][sl], device), gen=gen)
            L, L2 = res if twin is not None else (res, None)
            rows = row_pos_t[_t(out["i_krow"][sl], device).long()]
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
            ctx_m, kk_m = out["i_ctx"][m], out["i_krow"][m]
            kd_m = out["k_deal"][kk_m - out["k_lo"]]
            hand_m, mask_m = (out["i_hand"][m], out["i_mask"][m]) if vf.deal_new else (None, None)
            nm = len(kk_m)
            # 第 4 级的配牌网络（DealNet3）一个批次的激活 = 节点数 × 24 种分配 × 宽度，整块（一个区块约 1.6 万个节点）算会占 0.5 GB 以上，
            # 所以按节点批 B 分批（数值与整块算相同，只差半精度舍入）；旧式网络（VAL-2 的 CandNet）保持整块。
            step = max(int(B), 1) if vf.deal_new else max(nm, 1)
            gen = None if twin is None else twin["gen"]
            for s in range(0, nm, step):
                sl = slice(s, min(s + step, nm))
                ctx = _t(ctx_m[sl], device)
                kk = kk_m[sl]
                kd = _t(kd_m[sl], device)
                if vf.deal_new:
                    batch = dict(ctx=ctx, hand=_t(hand_m[sl], device), mask=_t(mask_m[sl], device), kdeal=kd)
                    res = vf.deal_L(batch, gen=gen)
                else:
                    res = vf.old.deal_L(ctx, kd, gen=gen)
                L, L2 = res if twin is not None else (res, None)
                rows = row_pos_t[_t(kk, device).long()]
                acc["deal"].index_add_(0, rows, L.double())
                a = ctx[:, K.C_SEAT].long().clamp(0, 3)
                cells.add(deal_cell(ctx), FT.to_rel(L, a))
                if twin is not None:
                    twin["cells"].add(deal_cell(ctx), FT.to_rel(L2, a))
            stats["nodes_deal"] += int(m.sum())


# ------------------------------------------------------------------ 合并：摸牌项取自一个结果，指示牌与配牌项取自另一个结果
DRAW_TYPES = (1, 2)                    # 格子里的节点种类：1 摸牌、2 岭上牌（其余：0 开局指示牌、3 杠指示牌、4 里宝、5 配牌）
IND_TYPES = (0, 3)                     # 开局指示牌、杠指示牌


def merge_results(a: dict, b: dict, c: dict | None = None) -> dict:
    """a：摸牌项的评价结果（cats 含 draw），b：配牌项（与 c 为空时的指示牌项）的评价结果，c：指示牌项的评价结果（可选，默认取 b）；都对应同一年的同一批对局。
    返回与 apply_year3 输出相同格式的字典（摸牌项、相邻摸牌乘积与摸牌类格子取自 a；配牌项与配牌格子取自 b；指示牌项与指示牌格子取自 c，没有 c 时取自 b）。
    用途：第 4 级只换了指示牌与配牌网络，摸牌网络与第 3 级相同，没有必要把 K = 37 的摸牌推断再做一遍；最终模型的配牌项与指示牌项可以取自不同的网络（按验证集挑选）。"""
    if c is None:
        c = b
    assert np.array_equal(a["rows"], b["rows"]) and np.array_equal(a["rows"], c["rows"]), "结果的小局行不一致"
    out = dict(rows=a["rows"], adj=a["adj"], draw=a["draw"], ind=c["ind"], deal=b["deal"])
    types = np.arange(a["cell_n"].shape[0]) // 225                         # 每个节点种类占 5×3×3×5 = 225 个格子
    take_a = np.isin(types, DRAW_TYPES)
    take_c = np.isin(types, IND_TYPES)
    for pre in ("", "sim_"):
        for k in ("cell_n", "cell_s1", "cell_s2"):
            key = pre + k
            if key in a and key in b and key in c:
                sh = (-1,) + (1,) * (a[key].ndim - 1)
                out[key] = np.where(take_a.reshape(sh), a[key], np.where(take_c.reshape(sh), c[key], b[key]))
    sa, sb, sc = dict(a["stats"]), dict(b["stats"]), dict(c["stats"])
    st = dict(sa)
    st["nodes_ind"], st["nodes_deal"] = sc["nodes_ind"], sb["nodes_deal"]
    srcs = (sa, sb) if c is b else (sa, sb, sc)
    st["seconds"] = round(sum(float(x.get("seconds", 0)) for x in srcs), 1)
    st["wait_for_kernel_seconds"] = round(sum(float(x.get("wait_for_kernel_seconds", 0)) for x in srcs), 1)
    st["merged"] = True
    out["stats"] = st
    return out
