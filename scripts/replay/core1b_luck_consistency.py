"""CORE-1b 第 6 步：新的 node_table 与 src/riichiskill/luck/ 自己算出的节点逐个核对。

luck 的内核（luck.kernel.chunk_kernel）在大明杠、加杠的杠宝牌指示牌上自己推迟到岭上牌之后，并在每个随机节点发生之前
取出“未见牌 37 种的枚数”和“未见牌总数”等。这里对同一批对局：
  - 跑真实的 chunk_kernel（debug=True，派生特征填 0：节点的牌、座位、未见牌、总数、巡目都不依赖派生特征）；
  - 跑引擎 + node_table（新默认顺序）；
  - 按（小局、小局内事件下标、节点类别）对齐，逐个比较：牌、座位、未见牌总数、37 种未见枚数、巡目，
    以及节点在小局随机序列里的位置。
位置的比较：每个节点之后未见牌总数恰好减 1（摸牌与翻指示牌各取走一张），所以小局里第 j 个节点（从 0 数，里宝除外）的
未见牌总数必是 84 − j；节点表里一个节点在小局内的行号 j，必须等于 84 − 内核算出的未见牌总数。
内核不输出里宝节点，所以里宝节点不在比较之内（它们不参与这两类节点的排序）。

用法：python scripts/replay/core1b_luck_consistency.py --label tenhou2023 --year 2023 --games 20000
      python scripts/replay/core1b_luck_consistency.py --label ms_throne2021 --year 2021 --root ~/riichiskill/ms/replay/throne
结果写到 results/core1b/step6_<标签>.json。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

from riichiskill.luck import kernel as K
from riichiskill.replay import api
from riichiskill.replay import consts as C
from riichiskill.replay.cache import YearCache

PROJECT = pathlib.Path(__file__).resolve().parents[2]
OUT = PROJECT / "results" / "core1b"
OPEN_KANS = (C.EV_DAIMINKAN, C.EV_KAKAN)
# 内核节点类别 -> 节点表节点类别
KERNEL_KIND = np.array([C.NK_DRAW, C.NK_RINSHAN, C.NK_OPEN_DORA, C.NK_KAN_DORA], np.int64)
CATS = ("open_kan_indicator", "open_kan_rinshan", "ankan_indicator", "other")


def node_keys(t: np.ndarray) -> np.ndarray:
    return (((t["kyoku"].astype(np.int64) * 4096 + (t["ev"].astype(np.int64) + 1)) * 8
             + t["sub"].astype(np.int64)) * 8 + t["kind"].astype(np.int64))


def run_kernel(yc: YearCache, gi0: int, gi1: int) -> dict:
    """对局块 [gi0, gi1) 的 chunk_kernel 输出（派生特征全 0，debug=True，全部摸牌节点）。"""
    g = yc.g
    e_lo, e_hi = int(g["ev_lo"][gi0]), int(g["ev_hi"][gi1 - 1])
    m_lo, m_hi = int(g["meld_lo"][gi0]), int(g["meld_hi"][gi1 - 1])
    k_lo, k_hi = int(g["kyoku_lo"][gi0]), int(g["kyoku_hi"][gi1 - 1])
    nk, ne = k_hi - k_lo, e_hi - e_lo
    ev = np.ascontiguousarray(np.array(yc.events[e_lo:e_hi]))
    meld = np.ascontiguousarray(np.array(yc.melds[m_lo:m_hi])) if m_hi > m_lo else np.zeros((1, 8), np.uint8)
    kh = yc.kyoku_headers(k_lo, k_hi).astype(np.int32)
    kh[:, C.KH_EV_LO] -= e_lo
    kh[:, C.KH_EV_HI] -= e_lo
    kh[:, C.KH_MELD_LO] -= m_lo
    kh[:, C.KH_MELD_HI] -= m_lo
    cnt = (g["kyoku_hi"][gi0:gi1] - g["kyoku_lo"][gi0:gi1]).astype(np.int64)
    aka_k = np.repeat(g["aka"][gi0:gi1], cnt).astype(np.int8)
    sel = np.ones(nk, np.int8)
    f_sh = np.zeros((ne, 4), np.int8)
    f_eff = np.zeros((ne, 4), np.uint8)
    f_fur = np.zeros((ne, 4), np.bool_)
    f_mask = np.zeros((ne, 4), np.int64)
    s_sh = np.zeros((nk, 4), np.int8)
    s_eff = np.zeros((nk, 4), np.uint8)
    s_fur = np.zeros((nk, 4), np.bool_)
    s_mask = np.zeros((nk, 4), np.int64)
    n_ts = int((ev[:, 0] == C.EV_TSUMO).sum())
    n_dr = int((ev[:, 0] == C.EV_DORA).sum())
    cap = n_ts
    ni_cap = n_dr + nk
    d_krow = np.zeros(cap, np.int32)
    d_ev = np.zeros(cap, np.int32)
    d_ctx = np.zeros((cap, K.NCTX), np.int16)
    d_cnt = np.zeros((cap, K.N_CLS), np.int16)
    d_act = np.zeros(cap, np.int8)
    d_tile = np.zeros(cap, np.int8)
    d_leak = np.zeros((cap, 2), np.int8)
    d_cntbad = np.zeros((1, K.N_CLS), np.int16)
    d_n37 = np.zeros((cap, 37), np.int16)
    i_krow = np.zeros(ni_cap, np.int32)
    i_ev = np.zeros(ni_cap, np.int32)
    i_ctx = np.zeros((ni_cap, K.NCTX), np.int16)
    i_n = np.zeros((ni_cap, 37), np.int16)
    i_inc = np.zeros((ni_cap, 37, 4), np.int8)
    i_tile = np.zeros(ni_cap, np.int8)
    k_deal = np.zeros((nk, K.DEAL_NCOL), np.int16)
    k_uran = np.zeros((nk, 37), np.int16)
    k_reachmask = np.zeros(nk, np.int8)
    k_ok = np.zeros(nk, np.int8)
    nd, ni, status = K.chunk_kernel(
        ev, meld, kh, aka_k, sel, f_sh, f_eff, f_fur, f_mask, s_sh, s_eff, s_fur, s_mask,
        np.int64(65536), np.int64(0), np.int64(e_lo), False, True,
        d_krow, d_ev, d_ctx, d_cnt, d_act, d_tile, d_leak, d_cntbad, d_n37,
        i_krow, i_ev, i_ctx, i_n, i_inc, i_tile, k_deal, k_uran, k_reachmask, k_ok)
    assert status == 0, f"内核容量不够：{status}"
    ev_lo_of_k = kh[:, C.KH_EV_LO].astype(np.int64)
    out = {}
    # 摸牌与岭上牌节点
    krel = d_krow[:nd].astype(np.int64)
    out["d"] = dict(krow=krel + k_lo, ev=d_ev[:nd].astype(np.int64) - ev_lo_of_k[krel],
                    kind=KERNEL_KIND[d_ctx[:nd, K.C_KIND].astype(np.int64)],
                    tile=d_tile[:nd].astype(np.int64), seat=d_ctx[:nd, K.C_SEAT].astype(np.int64),
                    total=d_ctx[:nd, K.C_TOTAL].astype(np.int64), turn=d_ctx[:nd, K.C_TURN].astype(np.int64),
                    n=d_n37[:nd].astype(np.int64))
    krel = i_krow[:ni].astype(np.int64)
    evi = i_ev[:ni].astype(np.int64)
    out["i"] = dict(krow=krel + k_lo, ev=np.where(evi >= 0, evi - ev_lo_of_k[krel], -1),
                    kind=KERNEL_KIND[i_ctx[:ni, K.C_KIND].astype(np.int64)],
                    tile=i_tile[:ni].astype(np.int64), seat=i_ctx[:ni, K.C_SEAT].astype(np.int64),
                    total=i_ctx[:ni, K.C_TOTAL].astype(np.int64), turn=i_ctx[:ni, K.C_TURN].astype(np.int64),
                    n=i_n[:ni].astype(np.int64))
    out["k_ok"] = k_ok.copy()
    out["k_lo"] = k_lo
    return out


def table_rows(yc: YearCache, gi0: int, gi1: int, ws, legacy: bool = False) -> tuple[dict, np.ndarray]:
    """块内每个引擎能重放的对局的节点表（新顺序；legacy=True 时是旧顺序，用来演示这个核对能抓到旧顺序的不一致；去掉里宝）。
    返回 (列字典, 引擎出错的对局序号数组)。"""
    cols = {k: [] for k in ("krow", "ev", "kind", "tile", "seat", "total", "turn", "rank", "cat")}
    ns = []
    bad = []
    for gi in range(gi0, gi1):
        ga = yc.game(gi)
        r = api.replay_arrays(ga, check=2, nodes=True, ws=ws)
        if r.status != 0:
            bad.append(gi)
            continue
        nodes = r.nodes
        new = api.node_table(nodes, legacy_kan_order=legacy)
        old = api.node_table(nodes, legacy_kan_order=True)
        # 每个新表行对应的杠的种类：先在旧表里按节点身份建表，再查
        ko, kn = node_keys(old), node_keys(new)
        order = np.argsort(ko, kind="stable")
        kan_of_new = nodes[:, api.ND_KAN][order][np.searchsorted(ko[order], kn)]
        is_open_d = (new["kind"] == C.NK_KAN_DORA) & np.isin(kan_of_new, OPEN_KANS)
        is_ank_d = (new["kind"] == C.NK_KAN_DORA) & (kan_of_new == C.EV_ANKAN)
        # 新顺序下岭上牌排在它的杠宝牌节点前面（岭上牌行 = 杠宝牌行的前一行）；旧顺序反过来
        is_open_r = np.zeros(len(new), bool)
        idx = np.flatnonzero(is_open_d)
        r_idx = idx + 1 if legacy else idx - 1
        assert (new["kind"][r_idx] == C.NK_RINSHAN).all(), "大明杠、加杠的杠宝牌节点相邻的应是岭上牌节点"
        is_open_r[r_idx] = True
        cat = np.full(len(new), 3, np.int64)
        cat[is_ank_d] = 2
        cat[is_open_r] = 1
        cat[is_open_d] = 0
        first = np.searchsorted(new["kyoku"], new["kyoku"], side="left")
        rank = np.arange(len(new)) - first
        keep = new["kind"] != C.NK_URA
        k_global = int(yc.g["kyoku_lo"][gi]) + new["kyoku"].astype(np.int64)
        for nm, arr in (("krow", k_global), ("ev", new["ev"].astype(np.int64)), ("kind", new["kind"].astype(np.int64)),
                        ("tile", new["tile"].astype(np.int64)), ("seat", new["seat"].astype(np.int64)),
                        ("total", new["total"].astype(np.int64)), ("turn", new["turn"].astype(np.int64)),
                        ("rank", rank), ("cat", cat)):
            cols[nm].append(arr[keep])
        ns.append(new["n"][keep].astype(np.int64))
    out = {k: (np.concatenate(v) if v else np.zeros(0, np.int64)) for k, v in cols.items()}
    out["n"] = np.concatenate(ns) if ns else np.zeros((0, 37), np.int64)
    return out, np.array(bad, np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--games", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--legacy", action="store_true", help="拿旧顺序的节点表去比（演示：这个核对抓得到旧顺序的不一致）")
    a = ap.parse_args()
    root = os.path.expanduser(a.root) if a.root else None
    yc = YearCache(a.year, root)
    n_games = yc.n_games if a.games <= 0 else min(a.games, yc.n_games)
    ws = api.default_workspace()
    fields = ("tile", "seat", "total", "turn", "n", "position")
    res = {c: dict(nodes=0, **{f"mismatch_{f}": 0 for f in fields}, mismatch_any=0) for c in CATS}
    tot = dict(games=0, engine_err_games=0, kyoku=0, kyoku_kernel_rejected=0, nodes_table=0, nodes_kernel=0,
               nodes_unmatched_table=0, nodes_unmatched_kernel=0, nodes_compared=0)
    t0 = time.time()
    for g0 in range(0, n_games, a.chunk):
        g1 = min(g0 + a.chunk, n_games)
        kern = run_kernel(yc, g0, g1)
        tab, bad = table_rows(yc, g0, g1, ws, a.legacy)
        tot["engine_err_games"] += len(bad)
        tot["games"] += (g1 - g0) - len(bad)
        # 内核拒绝（k_ok=0）的小局与引擎出错的对局不参与比较
        k_lo = kern["k_lo"]
        k_ok = kern["k_ok"]
        rejected_rows = set((np.flatnonzero(k_ok == 0) + k_lo).tolist())
        bad_rows = set()
        for gi in bad.tolist():
            bad_rows.update(range(int(yc.g["kyoku_lo"][gi]), int(yc.g["kyoku_hi"][gi])))
        nk_total = int(yc.g["kyoku_hi"][g1 - 1] - yc.g["kyoku_lo"][g0])
        tot["kyoku"] += nk_total - len(bad_rows)
        rej_ok = rejected_rows - bad_rows
        tot["kyoku_kernel_rejected"] += len(rej_ok)
        skip = rejected_rows | bad_rows
        # 合并内核两组输出
        kd, ki = kern["d"], kern["i"]
        kk = {f: np.concatenate([kd[f], ki[f]]) for f in ("krow", "ev", "kind", "tile", "seat", "total", "turn")}
        kk["n"] = np.concatenate([kd["n"], ki["n"]])
        tkey = (tab["krow"] * 4096 + (tab["ev"] + 1)) * 8 + tab["kind"]
        kkey = (kk["krow"] * 4096 + (kk["ev"] + 1)) * 8 + kk["kind"]
        if len(skip):
            skip_arr = np.array(sorted(skip), np.int64)
            tm = ~np.isin(tab["krow"], skip_arr)
            km = ~np.isin(kk["krow"], skip_arr)
        else:
            tm = np.ones(len(tkey), bool)
            km = np.ones(len(kkey), bool)
        tot["nodes_table"] += int(tm.sum())
        tot["nodes_kernel"] += int(km.sum())
        ot, ok_ = np.argsort(tkey[tm], kind="stable"), np.argsort(kkey[km], kind="stable")
        tk, kq = tkey[tm][ot], kkey[km][ok_]
        in_t = np.isin(tk, kq)
        in_k = np.isin(kq, tk)
        tot["nodes_unmatched_table"] += int((~in_t).sum())
        tot["nodes_unmatched_kernel"] += int((~in_k).sum())
        # 对齐后逐个比较
        ti = np.flatnonzero(tm)[ot][in_t]
        ki_ = np.flatnonzero(km)[ok_][in_k]
        assert len(ti) == len(ki_) and (tkey[ti] == kkey[ki_]).all(), "对齐失败（节点身份重复？）"
        tot["nodes_compared"] += len(ti)
        mism = {
            "tile": tab["tile"][ti] != kk["tile"][ki_],
            "seat": (tab["seat"][ti] != kk["seat"][ki_]) & (tab["kind"][ti] != C.NK_OPEN_DORA),   # 开局指示牌节点引擎记座位 −1
            "total": tab["total"][ti] != kk["total"][ki_],
            "turn": tab["turn"][ti] != kk["turn"][ki_],
            "n": (tab["n"][ti] != kk["n"][ki_]).any(axis=1),
            "position": tab["rank"][ti] != 84 - kk["total"][ki_],
        }
        any_m = np.zeros(len(ti), bool)
        for f in fields:
            any_m |= mism[f]
        cat = tab["cat"][ti]
        for ci, cname in enumerate(CATS):
            sel = cat == ci
            res[cname]["nodes"] += int(sel.sum())
            for f in fields:
                res[cname][f"mismatch_{f}"] += int((mism[f] & sel).sum())
            res[cname]["mismatch_any"] += int((any_m & sel).sum())
        print(f"[{a.label}] {g1}/{n_games} 个对局，{time.time() - t0:.0f} 秒", flush=True)
    out = dict(label=a.label, year=a.year, cache_root=root or "默认（天凤缓存）", games_requested=n_games,
               table_order="旧顺序（legacy_kan_order=True）" if a.legacy else "新顺序（默认）",
               seconds=round(time.time() - t0, 1), totals=tot, by_category=res,
               note="内核：luck.kernel.chunk_kernel，派生特征填 0，debug=True；里宝节点内核不输出，不在比较之内")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"step6_{a.label}{'_legacy' if a.legacy else ''}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("写入", path)


if __name__ == "__main__":
    main()
