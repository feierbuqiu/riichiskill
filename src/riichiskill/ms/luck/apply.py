"""把估值函数（摸牌、指示牌、配牌三个网络）用在一个（房间，年份）的对局上：每个随机节点的修正项按小局累加。

与 riichiskill.luck2.apply3.apply_year3 同一套流水线（kernel3 取节点 → 显卡上算 L → 按小局行号累加 float64 → 格子累计量），差别只有三处：
  1. 庄家第一摸在“指定牌”时期（era = 0，由对局表给出；2026-12-07 起只按对局日期判定，见 fine.era_of_game_id）不是随机节点：
     内核给出的庄家第一摸的摸牌节点整个丢掉；开局宝牌指示牌节点的未见牌向量里去掉这张牌（n[牌] −= 1，总数 −1）；
  2. 配牌节点：指定牌时期里，24 种分配的权重 ∝ 相容指示 × 1/(1 + c)（见 deal_weights：相容指 庄家手牌的最大牌种不超过指定牌的牌种，
     c 是庄家手牌里与指定牌同 type37 的枚数），实际分配一定相容；指定牌是五、而四副手牌里有同花色红黑不同的五时，
     转换工具取哪一枚无法确定，这个配牌节点整个停用（权重只留实际分配，修正项为 0）；
  3. 格子累计量按时期分开（era 0 / era 1），合计另给；输出的是整年每个被选小局一行的 (n,4,4)。
era 数组缺省全为 1（真实摸牌），此时与 apply_year3 的结果逐位相同（天凤的复现检验用这条路径）。
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import feat3 as F3
from riichiskill.luck2 import kernel as K
from riichiskill.luck2.apply import KIND_TO_TYPE, W_RANK, CellAcc, cell_of, deal_cell
from riichiskill.luck2.apply3 import DRAW_KEYS, IND_KEYS
from riichiskill.luck2.net3 import ValueFunction3, _batch_to
from riichiskill.luck2.prep import run_chunk3
from riichiskill.replay import consts as RC

# type37 → type34（赤五按五算）；填充值（> 36）→ −1
T34 = np.full(256, -1, np.int64)
for _t in range(37):
    T34[_t] = _t if _t < 34 else 4 + 9 * (_t - 34)


def era_adjust(out: dict, era_g: np.ndarray) -> dict:
    """指定牌时期的小局：丢掉庄家第一摸的摸牌节点，开局宝牌指示牌节点的未见牌去掉这张牌。就地改 out，返回统计。
    给 out 加两个键：desig_k (nk,) 每个小局是否属于指定牌时期（且被选中）、t_first (nk,) 庄家第一摸的牌（type37，没有为 −1）。"""
    k_lo = out["k_lo"]
    nk = out["k_hi"] - k_lo
    kh = out["kh"]
    desig_k = (era_g[out["k_game"]] == 0) & (out["sel"] == 1)
    t_first = np.full(nk, -1, np.int64)
    st = dict(first_dropped=0, first_seat_mismatch=0, ind_adjusted=0)
    if desig_k.any() and out["nd"]:
        first_ev = kh[:, RC.KH_EV_LO].astype(np.int64) + out["e_lo"]
        kr = out["d_krow"].astype(np.int64) - k_lo
        drop = (out["d_ev"].astype(np.int64) == first_ev[kr]) & desig_k[kr]
        if drop.any():
            seat = out["d_ctx"][drop, K.C_SEAT].astype(np.int64)
            st["first_seat_mismatch"] = int((seat != kh[kr[drop], RC.KH_OYA]).sum())
            t_first[kr[drop]] = out["d_tile"][drop]
            st["first_dropped"] = int(drop.sum())
            keepn = ~drop
            for key in list(out.keys()):
                if key.startswith("d_") and isinstance(out[key], np.ndarray) and out[key].shape[:1] == (out["nd"],):
                    out[key] = out[key][keepn]
            out["nd"] = int(keepn.sum())
    if desig_k.any() and out["ni"]:
        ikr = out["i_krow"].astype(np.int64) - k_lo
        m = (out["i_ev"] < 0) & desig_k[ikr] & (t_first[ikr] >= 0)
        if m.any():
            idx = np.nonzero(m)[0]
            out["i_n"][idx, t_first[ikr[idx]]] -= 1
            st["ind_adjusted"] = int(m.sum())
    out["desig_k"] = desig_k
    out["t_first"] = t_first
    return st


def deal_weights(hand: np.ndarray, oya: np.ndarray, t_first37: np.ndarray, desig: np.ndarray) -> np.ndarray:
    """(N,24) 的分配权重（float32，不要求和为 1）。hand (N,4,13) 各座位配牌（type37），oya (N,) 亲家座位，t_first37 (N,) 庄家第一摸的牌（type37），
    desig (N,) 是否指定牌时期。非指定牌时期全为 1（天凤式：四副 13 枚的手牌可以任意分给四个座位，概率相等）。
    指定牌时期（转换工具把庄家 14 张里最大的一张指定为第一摸）：庄家的 14 枚 = 手牌 H + 第一摸 t，在“四副手牌 + t”这个集合已知的条件下，
    分配 j（座位 s 拿到原来第 PERMS[j,s] 副手牌）的概率 ∝ 相容指示 × 1/(1 + c)：
      相容指示：庄家座位拿到的手牌 H 的最大牌种（type34，赤五按五算）≤ t 的牌种（否则转换工具不会把 t 指定为第一摸）；
      1/(1 + c)：c = H 里与 t 同 type37 的枚数——牌的实际枚数有限（同一种牌只有 4 枚，赤五 1 枚），把 t 放进一副含 c 枚同种牌的手牌的实现方式数
      比放进不含的少 (1 + c) 倍（多元超几何的阶乘因子；其余三个座位的因子在各分配里相同）。
    这两条的检验：天凤式的“全部 24 种等概率”下，庄家手牌里字牌枚数的 z = −110；只加相容指示时 z = −17；两条都加时 z = −0.1（见 results/ms4/deal_node_check.csv）。
    赤五与普通五并列（2026-12-07 起）：指定牌的牌种是五、而四副手牌里有同花色、红黑不同的五时，转换工具在同一牌种里取哪一枚取决于它给红黑两种五
    的排序，而这无法从现有资料确定；这时整行权重只留实际分配（第 0 种，恒等分配），配牌修正项为 0。判据只看“四副手牌 + 指定牌”这个集合，
    不随分配改变，所以停用不引入偏差（见 deal_ambiguous）。"""
    N = hand.shape[0]
    w = np.ones((N, 24), np.float32)
    if not desig.any():
        return w
    idx = np.nonzero(desig)[0]
    hh = hand[idx].astype(np.int64)                                   # (n,4,13)
    h34 = T34[np.minimum(hh, 255)]
    mx = h34.max(axis=2)                                              # (n,4)
    t37 = t_first37[idx].astype(np.int64)
    t34 = T34[t37]
    ct = (hh == t37[:, None, None]).sum(axis=2)                       # (n,4) 每副手牌里与第一摸同 type37 的枚数
    perms = FT.PERMS                                                  # (24,4)
    o = oya[idx].astype(np.int64)
    hid = perms[:, o].T                                               # (n,24) 庄家座位拿到的手牌编号
    ok = np.take_along_axis(mx, hid, axis=1) <= t34[:, None]
    mult = 1.0 / (1.0 + np.take_along_axis(ct, hid, axis=1))
    w[idx] = (ok * mult).astype(np.float32)
    amb = deal_ambiguous(hh, t37)
    if amb.any():
        e0 = np.zeros(24, np.float32)
        e0[0] = 1.0
        w[idx[amb]] = e0
    return w


FIVE34 = np.array([4, 13, 22], np.int64)                              # 五万、五筒、五索的 type34


def deal_ambiguous(hands37: np.ndarray, t37: np.ndarray) -> np.ndarray:
    """(n,) bool：指定牌（type37）是五，并且四副手牌 hands37 (n,4,13) 里有同花色、红黑与它不同的五。
    这样的配牌节点无法确定条件概率（取决于转换工具怎样给赤五与普通五排序），整个停用。
    只用“四副手牌 + 指定牌”这个与分配无关的集合判定。"""
    t37 = np.asarray(t37, np.int64)
    t34 = T34[np.minimum(t37, 255)]
    five = np.isin(t34, FIVE34)
    # 指定牌是赤五（type37 34/35/36）→ 找普通五（type37 = t34）；指定牌是普通五 → 找同花色赤五（type37 = 34 + 花色）
    other = np.where(t37 >= 34, t34, 34 + np.maximum(t34, 0) // 9)
    has_other = (np.asarray(hands37, np.int64) == other[:, None, None]).any(axis=(1, 2))
    return five & has_other


@torch.no_grad()
def deal_L_masked(vf: ValueFunction3, b: dict, w: torch.Tensor, gen: torch.Generator | None = None):
    """ValueFunction3.deal_L（配牌网络 DealNet3）的带相容权重版：均值只在 w > 0 的分配上取。w (N,24)；w 全为 1 时与 deal_L 相同。"""
    b = _batch_to(b, vf.device)
    x = FT.deal_ctx_features(b["ctx"])
    hf = F3.deal_hand_feats(b["hand"], b["mask"], b["kdeal"])
    perms = torch.as_tensor(FT.PERMS, device=x.device)
    with torch.autocast("cuda", dtype=torch.float16):
        out = vf.deal(x, hf, perms)
    out = out.float()
    w = w.to(out.device)
    p = w / w.sum(1, keepdim=True)
    mean = (p[:, :, None] * out).sum(1)
    L = (out[:, 0] - mean).reshape(-1, 4, 4)
    if gen is None:
        return L
    j = torch.multinomial(p, 1, generator=gen)[:, 0]
    return L, (out[torch.arange(out.shape[0], device=out.device), j] - mean).reshape(-1, 4, 4)


def _t(x: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).to(device, non_blocking=True)


def apply_year(yd, vf: ValueFunction3, game_sel: np.ndarray | None = None, era: np.ndarray | None = None,
               plant: str | None = None, workers: int = 5, chunk_games: int = 1500, cats=("deal", "ind", "draw"),
               device: str = "cuda", node_batch: int = 16384, deal_batch: int = 2048, log=None,
               max_chunks: int | None = None, null_twin: bool = False, twin_seed: int = 0, pts_fn=None) -> dict:
    """yd：MsYear 或 luck2.prep.YearData。era：每个对局 0/1（缺省全为 1）。
    pts_fn：ptshead.PtsFunction（素点部分，可选）：给出时另返回 pts_deal / pts_ind / pts_draw = (n,4) float32（千点，绝对座位）。
    返回 dict(rows=被选小局的整年行号, deal/ind/draw=(n,4,4) float32, cell_*（合计）、cell_*_e0 / _e1（按时期）、sim_*（零假设孪生）、adj、stats)。"""
    t0 = time.time()
    keep = yd.gt["keep"] if game_sel is None else (yd.gt["keep"] & game_sel)
    era_g = np.ones(yd.n_games, np.int8) if era is None else np.asarray(era, np.int8)
    rowmask = np.repeat(keep, yd.cnt)
    rows = np.nonzero(rowmask)[0]
    row_pos = np.full(len(rowmask), -1, np.int64)
    row_pos[rows] = np.arange(len(rows))
    row_pos_t = torch.from_numpy(row_pos).to(device)
    era_k_t = torch.from_numpy(np.repeat(era_g, yd.cnt).astype(np.int64)).to(device)
    n_sel = len(rows)
    acc = {c: torch.zeros((n_sel, 4, 4), dtype=torch.float64, device=device) for c in cats}
    if pts_fn is not None:
        acc.update({f"pts_{c}": torch.zeros((n_sel, 4), dtype=torch.float64, device=device) for c in cats})
    cells = [CellAcc(device), CellAcc(device)]
    twin = None
    if null_twin and plant is None:
        twin = dict(cells=[CellAcc(device), CellAcc(device)],
                    gen=torch.Generator(device=device).manual_seed(20260000 + 1000 * int(yd.year) + twin_seed))
    ranges = yd.chunk_ranges(chunk_games, mask=keep)
    if max_chunks is not None:
        ranges = ranges[:max_chunks]
    stats = dict(nodes_draw=0, nodes_ind=0, nodes_deal=0, kernel_bad_kyoku=0, overflow=0, first_dropped=0,
                 first_seat_mismatch=0, ind_adjusted=0, deal_nodes_desig=0, deal_perms_removed=0)
    adj = np.zeros(3)

    def produce(rg):
        gi0, gi1 = rg
        out = run_chunk3(yd, gi0, gi1, sample_q=65536, game_sel=keep[gi0:gi1])
        return out, era_adjust(out, era_g)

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
                stats[k] += v
            stats["kernel_bad_kyoku"] += int(((out["sel"] == 1) & (out["k_ok"] == 0)).sum())
            stats["overflow"] += int(out["status"])
            _consume(out, vf, acc, cells, row_pos_t, era_k_t, plant, device, node_batch, stats, cats, adj, twin, deal_batch, pts_fn)
    res = dict(rows=rows, stats=stats, adj=adj)
    for c in cats:
        res[c] = acc[c].float().cpu().numpy()
        if pts_fn is not None:
            res[f"pts_{c}"] = acc[f"pts_{c}"].float().cpu().numpy()
    for e in (0, 1):
        for k, v in cells[e].numpy().items():
            res[f"{k}_e{e}"] = v
    for k in ("cell_n", "cell_s1", "cell_s2"):
        res[k] = res[f"{k}_e0"] + res[f"{k}_e1"]
    if twin is not None:
        for e in (0, 1):
            for k, v in twin["cells"][e].numpy().items():
                res[f"sim_{k}_e{e}"] = v
        for k in ("cell_n", "cell_s1", "cell_s2"):
            res[f"sim_{k}"] = res[f"sim_{k}_e0"] + res[f"sim_{k}_e1"]
    stats["seconds"] = round(time.time() - t0, 1)
    stats["wait_for_kernel_seconds"] = round(wait, 1)
    stats["games"] = int(keep.sum())
    if log:
        log(f"apply {getattr(yd, 'room', 'tenhou')}-{yd.year}: {stats}")
    return res


def _add_cells(cells, cell_idx, L_rel, era_node):
    for e in (0, 1):
        m = era_node == e
        if bool(m.any()):
            cells[e].add(cell_idx[m], L_rel[m])


def _consume(out, vf: ValueFunction3, acc, cells, row_pos_t, era_k_t, plant, device, B, stats, cats, adj, twin=None,
             DB: int = 2048, pts_fn=None):
    kt = KIND_TO_TYPE.to(device)
    w64 = W_RANK.to(device).double()
    k_lo = out["k_lo"]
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
            if pts_fn is not None:
                acc["pts_draw"].index_add_(0, rows, pts_fn.draw_L(batch).double())
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)
            ntype = kt[ctx[:, K.C_KIND].long()]
            cidx = cell_of(ctx, ntype)
            en = era_k_t[kr]
            _add_cells(cells, cidx, FT.to_rel(L, a), en)
            if twin is not None:
                _add_cells(twin["cells"], cidx, FT.to_rel(L2, a), en)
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
            kr = _t(out["i_krow"][sl], device).long()
            rows = row_pos_t[kr]
            acc["ind"].index_add_(0, rows, L.double())
            if pts_fn is not None:
                assert not vf.ind_new
                bp = dict(ctx=ctx, n=_t(out["i_n"][sl], device), inc=_t(out["i_inc"][sl], device), tile=_t(out["i_tile"][sl], device))
                acc["pts_ind"].index_add_(0, rows, pts_fn.ind_L(bp).double())
            a = ctx[:, K.C_SEAT].long().clamp(0, 3)
            ntype = kt[ctx[:, K.C_KIND].long()]
            cidx = cell_of(ctx, ntype)
            en = era_k_t[kr]
            _add_cells(cells, cidx, FT.to_rel(L, a), en)
            if twin is not None:
                _add_cells(twin["cells"], cidx, FT.to_rel(L2, a), en)
        stats["nodes_ind"] += ni
    if "deal" in cats and out["ni"]:
        m = out["i_ev"] < 0
        if m.any():
            ctx_m, kk_m = out["i_ctx"][m], out["i_krow"][m]
            kd_m = out["k_deal"][kk_m - k_lo]
            hand_m, mask_m = out["i_hand"][m], out["i_mask"][m]
            nm = len(kk_m)
            kloc = kk_m.astype(np.int64) - k_lo
            desig = out["desig_k"][kloc] & (out["t_first"][kloc] >= 0)
            oya = ctx_m[:, K.C_OYA].astype(np.int64)
            W = deal_weights(hand_m, oya, np.maximum(out["t_first"][kloc], 0), desig)
            stats["deal_nodes_desig"] += int(desig.sum())
            stats["deal_perms_removed"] += int((W == 0).sum())
            assert (W[:, 0] > 0).all(), "实际分配必须相容"
            step = max(int(DB), 1)          # 配牌网络的激活 = 节点数 × 24 × 宽度，批要小（VAL-3a 的评价也用 2048）
            gen = None if twin is None else twin["gen"]
            for s in range(0, nm, step):
                sl = slice(s, min(s + step, nm))
                ctx = _t(ctx_m[sl], device)
                kk = kk_m[sl]
                kd = _t(kd_m[sl], device)
                batch = dict(ctx=ctx, hand=_t(hand_m[sl], device), mask=_t(mask_m[sl], device), kdeal=kd)
                res = deal_L_masked(vf, batch, _t(W[sl], device), gen=gen)
                L, L2 = res if twin is not None else (res, None)
                krt = _t(kk, device).long()
                rows = row_pos_t[krt]
                acc["deal"].index_add_(0, rows, L.double())
                if pts_fn is not None:
                    acc["pts_deal"].index_add_(0, rows, pts_fn.deal_L(batch, _t(W[sl], device)).double())
                a = ctx[:, K.C_SEAT].long().clamp(0, 3)
                cidx = deal_cell(ctx)
                en = era_k_t[krt]
                _add_cells(cells, cidx, FT.to_rel(L, a), en)
                if twin is not None:
                    _add_cells(twin["cells"], cidx, FT.to_rel(L2, a), en)
            stats["nodes_deal"] += int(m.sum())
