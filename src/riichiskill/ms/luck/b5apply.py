"""MS-5：把 MS-4 的估值函数用在一批对局上，按（对局，槽）累计每个随机节点的修正项。

与 riichiskill.ms.luck.apply.apply_year（MS-4，只读）同一套流水线（kernel3 取节点 → 显卡上算修正项 L → 累加 float64），差别：
  1. 累计单位是（对局，槽）：槽 = 类别（配牌 / 开局宝牌指示牌 / 摸牌）× 组（局序 < 7：南四局之前 = 0；局序 ≥ 7：南四局及以后 = 1）
     × 开杠之后（节点发生之前本小局已经有人开过杠）× 是不是对局里最后一个小局（只给“植入错误”的对照用，不进入任何筛选）；
     每槽 20 个数 = 16 个名次分量（绝对座位 × 名次）+ 4 个素点分量（绝对座位，千点）。
  2. 一个节点“算不算进去”只看它发生之前的信息：开杠之前（ctx 的 C_NKAN == 0）算；局序决定组。开杠之后的节点默认不上显卡（B 通道必须这样：
     旧格式看不到杠宝牌指示牌），个数照记；A 通道的对照（eval_after_kan）才把它们也算出来。
  3. 摸牌节点的名次部分与素点部分共用一次躯干计算（b5net.draw_L_both），孪生（零假设）用同一个抽样结果。
  4. 庄家第一摸、开局宝牌指示牌的未见牌、配牌权重的处理与 MS-4 相同（apply.era_adjust / apply.deal_weights），另可把 A 通道的真实摸牌时期对局按
     “指定牌”的办法处理（first_dropped：丢掉庄家第一摸、开局指示牌的未见牌去掉这张牌；配牌权重只在 deal_desig 的对局里取指定牌时期的权重，否则均匀）。
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import kernel as K
from riichiskill.luck2.apply import KIND_TO_TYPE, W_RANK, CellAcc, cell_of, deal_cell
from riichiskill.luck2.apply3 import DRAW_KEYS
from riichiskill.luck2.prep import run_chunk3
from riichiskill.ms.luck.apply import deal_weights, era_adjust

from . import b5common as C
from . import b5net as BN

IND_KEYS5 = ("ctx", "n", "inc", "tile")


def _t(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


class _State:
    """一次 apply_games 调用里的累计量。"""

    def __init__(self, ng, device, twin, cells, seed):
        self.ng = ng
        self.acc = torch.zeros((ng * C.NSLOT, C.NVAL), dtype=torch.float64, device=device)
        self.accT = torch.zeros_like(self.acc) if twin else None
        self.cnt = np.zeros((ng, 3, 2, 2), np.int64)                      # [对局, 类别, 组, 开杠之后]：节点个数（算出来的与略去的都记）
        self.cells = [CellAcc(device), CellAcc(device)] if cells else None
        self.cellsT = [CellAcc(device), CellAcc(device)] if (cells and twin) else None
        self.gen = torch.Generator(device=device).manual_seed(seed) if twin else None
        self.adj = np.zeros(3)
        self.carry = None
        self.stats = dict(nodes_draw=0, nodes_draw_after_kan=0, nodes_ind=0, nodes_ind_after_kan=0, nodes_deal=0, kernel_bad_kyoku=0, kernel_kyoku=0,
                          overflow=0, first_dropped=0, first_seat_mismatch=0, ind_adjusted=0, deal_nodes_desig=0, deal_perms_removed=0,
                          deal_incompatible=0, draw_eval=0, ind_eval=0)


def _add(st: _State, gl: np.ndarray, slot: np.ndarray, Lr, Lp, Lr2, Lp2, device: str):
    idx = _t(gl * C.NSLOT + slot, device)
    st.acc.index_add_(0, idx, torch.cat([Lr.reshape(-1, 16), Lp], 1).double())
    if st.accT is not None:
        st.accT.index_add_(0, idx, torch.cat([Lr2.reshape(-1, 16), Lp2], 1).double())


def _cells(st: _State, cidx, Lr_rel, Lr2_rel, grp_t, counted_t):
    if st.cells is None:
        return
    for g in (0, 1):
        m = counted_t & (grp_t == g)
        if bool(m.any()):
            st.cells[g].add(cidx[m], Lr_rel[m])
            if st.cellsT is not None:
                st.cellsT[g].add(cidx[m], Lr2_rel[m])


def _consume(out, vf, pts_fn, yd, gpos, deal_desig_g, st: _State, plant, eval_after, device, B, DB, cats, only_after=False, cells_after=False):
    kt = KIND_TO_TYPE.to(device)
    w64 = W_RANK.to(device).double()
    k_lo = out["k_lo"]
    khi_g = yd.g["kyoku_hi"].astype(np.int64)
    twin = st.accT is not None
    # ---------------------------------------------------------------- 摸牌节点
    nd = out["nd"]
    if "draw" in cats and nd:
        krow = out["d_krow"].astype(np.int64)
        kg = out["k_game"][krow - k_lo].astype(np.int64)
        gl = gpos[kg]
        assert (gl >= 0).all()
        ctx_all = out["d_ctx"]
        after = ctx_all[:, K.C_NKAN] > 0
        grp = (ctx_all[:, K.C_RIDX] >= C.GROUP_RIDX).astype(np.int64)
        last = (krow == khi_g[kg] - 1).astype(np.int64)
        flat = ((gl * 3 + 2) * 2 + grp) * 2 + after.astype(np.int64)
        st.cnt += np.bincount(flat, minlength=st.ng * 12).reshape(st.ng, 3, 2, 2)
        st.stats["nodes_draw"] += int((~after).sum())
        st.stats["nodes_draw_after_kan"] += int(after.sum())
        ev_idx = np.flatnonzero(after) if only_after else np.flatnonzero((~after) | eval_after)
        st.stats["draw_eval"] += len(ev_idx)
        slot_all = C.slot_id(2, grp, after.astype(np.int64), last)
        for s in range(0, len(ev_idx), B):
            ii = ev_idx[s:s + B]
            batch = {k: _t(out["d_" + k][ii], device) for k in DRAW_KEYS}
            res = BN.draw_L_both(vf, pts_fn.heads["draw"], batch, gen=st.gen, plant=plant)
            Lr, Lp = res[0], res[1]
            Lr2, Lp2 = (res[2], res[3]) if twin else (None, None)
            _add(st, gl[ii], slot_all[ii], Lr, Lp, Lr2, Lp2, device)
            ctx = batch["ctx"]
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)
            counted_t = _t((after if cells_after else ~after)[ii], device)             # cells_after：格子检验与相邻乘积用开杠之后的节点（植入错误四的对照）
            grp_t = _t(grp[ii], device)
            cidx = cell_of(ctx, kt[ctx[:, K.C_KIND].long()])
            _cells(st, cidx, FT.to_rel(Lr, a), FT.to_rel(Lr2, a) if twin else None, grp_t, counted_t)
            # 相邻摸牌节点的修正项乘积（只用算进去的节点；同一小局里相邻）
            kr = _t(krow[ii], device)
            U = (Lr.double() * w64).sum(-1)
            U, kr = U[counted_t], kr[counted_t]
            if st.carry is not None:
                U = torch.cat([st.carry[0], U])
                kr = torch.cat([st.carry[1], kr])
            if U.shape[0] > 1:
                P = (U[:-1] * U[1:]).sum(1)[kr[:-1] == kr[1:]]
                st.adj += [float(P.numel()), float(P.sum()), float((P * P).sum())]
            if U.shape[0] > 0:
                st.carry = (U[-1:], kr[-1:])
    # ---------------------------------------------------------------- 开局宝牌指示牌节点与杠宝牌指示牌节点
    ni = out["ni"]
    if ni:
        ikrow = out["i_krow"].astype(np.int64)
        kloc_i = ikrow - k_lo
        kg = out["k_game"][kloc_i].astype(np.int64)
        gl = gpos[kg]
        assert (gl >= 0).all()
        ictx = out["i_ctx"]
        opening = out["i_ev"] < 0
        iafter = ictx[:, K.C_NKAN] > 0
        if (opening & iafter).any() or ((~opening) & (~iafter)).any():
            raise RuntimeError("开局指示牌节点必须没有杠，杠宝牌指示牌节点必须在开杠之后")
        grp = (ictx[:, K.C_RIDX] >= C.GROUP_RIDX).astype(np.int64)
        last = (ikrow == khi_g[kg] - 1).astype(np.int64)
        if "ind" in cats:
            flat = ((gl * 3 + 1) * 2 + grp) * 2 + iafter.astype(np.int64)
            st.cnt += np.bincount(flat, minlength=st.ng * 12).reshape(st.ng, 3, 2, 2)
            st.stats["nodes_ind"] += int((~iafter).sum())
            st.stats["nodes_ind_after_kan"] += int(iafter.sum())
            ev_idx = np.flatnonzero((~iafter) | eval_after)
            st.stats["ind_eval"] += len(ev_idx)
            slot_all = C.slot_id(1, grp, iafter.astype(np.int64), last)
            for s in range(0, len(ev_idx), B // 4):
                ii = ev_idx[s:s + B // 4]
                batch = {k: _t(out["i_" + k][ii], device) for k in IND_KEYS5}
                res = BN.ind_L_both(vf, pts_fn.heads["ind"], batch, gen=st.gen)
                Lr, Lp = res[0], res[1]
                Lr2, Lp2 = (res[2], res[3]) if twin else (None, None)
                _add(st, gl[ii], slot_all[ii], Lr, Lp, Lr2, Lp2, device)
                ctx = batch["ctx"]
                a = ctx[:, K.C_SEAT].long().clamp(0, 3)
                cidx = cell_of(ctx, kt[ctx[:, K.C_KIND].long()])
                _cells(st, cidx, FT.to_rel(Lr, a), FT.to_rel(Lr2, a) if twin else None, _t(grp[ii], device), _t(~iafter[ii], device))
        if "deal" in cats:
            m = np.flatnonzero(opening)
            if len(m):
                kk_m = out["i_krow"][m]
                kloc = kk_m.astype(np.int64) - k_lo
                kd_m = out["k_deal"][kloc]
                ctx_m, hand_m, mask_m = ictx[m], out["i_hand"][m], out["i_mask"][m]
                kgm = out["k_game"][kloc].astype(np.int64)
                desig = out["desig_k"][kloc] & (out["t_first"][kloc] >= 0) & deal_desig_g[kgm]
                oya = ctx_m[:, K.C_OYA].astype(np.int64)
                W = deal_weights(hand_m, oya, np.maximum(out["t_first"][kloc], 0), desig)
                st.stats["deal_nodes_desig"] += int(desig.sum())
                st.stats["deal_perms_removed"] += int((W == 0).sum())
                bad = W[:, 0] <= 0
                if bad.any():
                    # 实际分配不相容（指定牌时期的假设不成立）：这样的小局的配牌节点改用均匀权重，个数记下来
                    st.stats["deal_incompatible"] += int(bad.sum())
                    W[bad] = 1.0
                glm = gpos[kgm]
                grpm = (ctx_m[:, K.C_RIDX] >= C.GROUP_RIDX).astype(np.int64)
                lastm = (kk_m.astype(np.int64) == khi_g[kgm] - 1).astype(np.int64)
                flat = ((glm * 3 + 0) * 2 + grpm) * 2 + 0
                st.cnt += np.bincount(flat, minlength=st.ng * 12).reshape(st.ng, 3, 2, 2)
                slot_m = C.slot_id(0, grpm, 0, lastm)
                for s in range(0, len(m), DB):
                    sl = slice(s, min(s + DB, len(m)))
                    ctx = _t(ctx_m[sl], device)
                    batch = dict(ctx=ctx, hand=_t(hand_m[sl], device), mask=_t(mask_m[sl], device), kdeal=_t(kd_m[sl], device))
                    res = BN.deal_L_both(vf, pts_fn.heads["deal"], batch, _t(W[sl], device), gen=st.gen)
                    Lr, Lp = res[0], res[1]
                    Lr2, Lp2 = (res[2], res[3]) if twin else (None, None)
                    _add(st, glm[sl], slot_m[sl], Lr, Lp, Lr2, Lp2, device)
                    a = ctx[:, K.C_SEAT].long().clamp(0, 3)
                    cidx = deal_cell(ctx)
                    _cells(st, cidx, FT.to_rel(Lr, a), FT.to_rel(Lr2, a) if twin else None, _t(grpm[sl], device),
                           torch.ones(len(Lr), dtype=torch.bool, device=device))
                st.stats["nodes_deal"] += len(m)


def apply_games(yd, vf, pts_fn, games: np.ndarray, first_dropped: np.ndarray, deal_desig: np.ndarray, *, plant: str | None = None,
                eval_after_kan: bool = False, twin: bool = False, cells: bool = True, cats=("deal", "ind", "draw"), workers: int = 5,
                chunk_games: int = 1500, node_batch: int = 16384, deal_batch: int = 2048, device: str = "cuda", seed: int = 0,
                max_chunks: int | None = None, log=None, only_after_kan: bool = False, cells_after: bool = False) -> dict:
    """yd：A5Year 或 B5Year；games：要处理的对局序号（升序，调用方保证它们都是可用的对局）；
    first_dropped (n_games,) bool：把庄家第一摸当作“指定牌”处理（丢掉这个摸牌节点、开局指示牌的未见牌去掉这张牌）；
    deal_desig (n_games,) bool：配牌权重取指定牌时期的权重（B 通道与 A 通道的指定牌时期对局为真；A 通道真实摸牌时期对局为假）。
    返回 dict(games, acc (ng, NSLOT, NVAL) float64, cnt (ng,3,2,2), accT, cells/cellsT 的累计量, adj, stats)。"""
    t0 = time.time()
    games = np.asarray(games, np.int64)
    ng = len(games)
    keep = np.zeros(yd.n_games, bool)
    keep[games] = True
    gpos = np.full(yd.n_games, -1, np.int64)
    gpos[games] = np.arange(ng)
    era_arr = np.where(np.asarray(first_dropped, bool), 0, 1).astype(np.int8)
    deal_desig = np.asarray(deal_desig, bool)
    st = _State(ng, device, twin, cells, 20260500 + 1000 * int(yd.year) + seed)
    ranges = yd.chunk_ranges(chunk_games, mask=keep)
    if max_chunks is not None:
        ranges = ranges[:max_chunks]

    def produce(rg):
        gi0, gi1 = rg
        out = run_chunk3(yd, gi0, gi1, sample_q=65536, game_sel=keep[gi0:gi1])
        return out, era_adjust(out, era_arr)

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
            out, est = futs.popleft().result()
            wait += time.time() - tw
            rg = next(it, None)
            if rg is not None:
                futs.append(ex.submit(produce, rg))
            for k, v in est.items():
                st.stats[k] += v
            st.stats["kernel_bad_kyoku"] += int(((out["sel"] == 1) & (out["k_ok"] == 0)).sum())
            st.stats["kernel_kyoku"] += int((out["sel"] == 1).sum())
            st.stats["overflow"] += int(out["status"])
            _consume(out, vf, pts_fn, yd, gpos, deal_desig, st, plant, eval_after_kan, device, node_batch, deal_batch, cats, only_after_kan, cells_after)
    res = dict(games=games, acc=st.acc.cpu().numpy().reshape(ng, C.NSLOT, C.NVAL), cnt=st.cnt, adj=st.adj, stats=st.stats)
    if st.accT is not None:
        res["accT"] = st.accT.cpu().numpy().reshape(ng, C.NSLOT, C.NVAL)
    if st.cells is not None:
        for g in (0, 1):
            for k, v in st.cells[g].numpy().items():
                res[f"{k}_g{g}"] = v
            if st.cellsT is not None:
                for k, v in st.cellsT[g].numpy().items():
                    res[f"sim_{k}_g{g}"] = v
    st.stats["seconds"] = round(time.time() - t0, 1)
    st.stats["wait_for_kernel_seconds"] = round(wait, 1)
    st.stats["games"] = int(ng)
    if log:
        log(f"apply5 {getattr(yd, 'room', '')}-{yd.year}: {st.stats}")
    return res
