"""雀魂 A 通道的训练样本池（微调网络用）：kernel3 给出的随机节点记录 + 节点之前的整个桌面 + 训练目标。

与 riichiskill.luck2.pool 同一套抽样规则（摸牌：事件下标哈希 < 抽样率；指示牌：小局行号哈希 25%；配牌：每个小局一个、小局行号哈希 25%）与字段，
差别：
  * 庄家第一摸在“指定牌”时期（era = 0）不是随机节点：丢掉这个摸牌节点，开局宝牌指示牌节点的未见牌去掉这张牌（apply.era_adjust，与评价时完全相同）；
  * 每个样本带所属对局的折号 fold 与验证标记 val（对局编号的散列，common.fold_of / is_val），训练某一折的网络时只取该折且非验证的样本，
    该折的验证样本（5%）用来提前停止与选模型，另一折的样本一个都不读；
  * 目标：y = m_end − m_start（G3 的小局效用，(N,16)，绝对座位 × 名次）、yp = dpts（小局里各座位的点数变动，千点，(N,4)，绝对座位），均为 float16。
文件：~/riichiskill/ms/runs/ms4/pool/<类>/<房间>-<年份>.npz，类 ∈ draw、ind、deal。
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from riichiskill.luck2.pool import hash16_np, hash_rows
from riichiskill.luck2.prep import run_chunk3

from . import common as C
from . import data as D
from . import gtab as G
from .apply import era_adjust

DRAW_KEYS = ("ctx", "hand", "meld", "rflag", "recent", "riich", "dora", "mask", "n37p", "tile", "act", "leak", "krow", "h16")
IND_KEYS = ("ctx", "hand", "meld", "rflag", "recent", "riich", "dora", "mask", "n", "inc", "tile", "krow")
DEAL_KEYS = ("ctx", "hand", "mask", "kdeal", "krow")
KEYS = dict(draw=DRAW_KEYS, ind=IND_KEYS, deal=DEAL_KEYS)


def draw_seed(year: int) -> int:
    return 1000 + year


def pool_path(kind: str, room: str, year: int):
    return C.run_dir("pool", kind) / f"{C.ry_name(room, year)}.npz"


def collect_chunk(yd, out: dict, era_g: np.ndarray, ind_frac: float, deal_frac: float) -> dict:
    """一个对局块的样本（已做过 era_adjust）：{类: {字段: 数组}}，每类另有 fold、val。"""
    year = yd.year
    klo = yd.g["kyoku_lo"].astype(np.int64)
    fold, isval = yd.gt["fold"], yd.gt["val"]
    dg = np.searchsorted(klo, out["d_krow"], side="right") - 1
    h16 = hash16_np(out["d_ev"].astype(np.int64), draw_seed(year))
    d = dict(ctx=out["d_ctx"], hand=out["d_hand"], meld=out["d_meld"], rflag=out["d_rflag"], recent=out["d_recent"],
             riich=out["d_riich"], dora=out["d_dora"], mask=out["d_mask"], n37p=out["d_n37p"], tile=out["d_tile"],
             act=out["d_act"], leak=out["d_leak"], krow=out["d_krow"], h16=h16, fold=fold[dg], val=isval[dg])
    ig = np.searchsorted(klo, out["i_krow"], side="right") - 1
    sel_i = hash_rows(out["i_krow"].astype(np.int64) * 8 + (out["i_ev"] >= 0), 7 + year) < int(ind_frac * 65536)
    is_open = out["i_ev"] < 0
    sel_l = is_open & (hash_rows(out["i_krow"].astype(np.int64), 91 + year) < int(deal_frac * 65536))
    inc_act = out["i_inc"][np.arange(out["ni"]), out["i_tile"].astype(np.int64)]
    m = sel_i
    i = dict(ctx=out["i_ctx"][m], hand=out["i_hand"][m], meld=out["i_meld"][m], rflag=out["i_rflag"][m], recent=out["i_recent"][m],
             riich=out["i_riich"][m], dora=out["i_dora"][m], mask=out["i_mask"][m], n=out["i_n"][m].astype(np.int8), inc=inc_act[m],
             tile=out["i_tile"][m], krow=out["i_krow"][m], fold=fold[ig][m], val=isval[ig][m])
    m2 = sel_l
    kk = out["i_krow"][m2]
    l = dict(ctx=out["i_ctx"][m2], hand=out["i_hand"][m2], mask=out["i_mask"][m2], kdeal=out["k_deal"][kk - out["k_lo"]], krow=kk,
             fold=fold[ig][m2], val=isval[ig][m2])
    return dict(draw=d, ind=i, deal=l)


def build_year(room: str, year: int, draw_frac: float = 0.03, ind_frac: float = 0.25, deal_frac: float = 0.25, workers: int = 5,
               chunk_games: int = 1500, force: bool = False, log=None) -> str:
    if not force and all(pool_path(k, room, year).exists() for k in KEYS):
        return "skip"
    t0 = time.time()
    yd = D.MsYear(room, year)
    gt = yd.gt
    keep = gt["keep"]
    era_g = gt["era"]
    g = G.g_tables(room, year)
    q = int(round(draw_frac * 65536))
    acc = {k: [] for k in KEYS}
    ranges = yd.chunk_ranges(chunk_games, mask=keep)

    def produce(rg):
        gi0, gi1 = rg
        out = run_chunk3(yd, gi0, gi1, sample_q=q, seed=draw_seed(year), game_sel=keep[gi0:gi1])
        assert out["status"] == 0
        era_adjust(out, era_g)
        return collect_chunk(yd, out, era_g, ind_frac, deal_frac)

    with ThreadPoolExecutor(workers) as ex:
        it = iter(ranges)
        futs = deque()
        for _ in range(workers + 2):
            rg = next(it, None)
            if rg is not None:
                futs.append(ex.submit(produce, rg))
        while futs:
            r = futs.popleft().result()
            rg = next(it, None)
            if rg is not None:
                futs.append(ex.submit(produce, rg))
            for k in KEYS:
                acc[k].append(r[k])
    for k in KEYS:
        d = {f: np.concatenate([p[f] for p in acc[k]]) for f in acc[k][0]}
        krow = d["krow"].astype(np.int64)
        d["y"] = (g["m_end"][krow].astype(np.float32) - g["m_start"][krow].astype(np.float32)).reshape(len(krow), 16).astype(np.float16)
        d["yp"] = g["dpts"][krow].astype(np.float16)
        p = pool_path(k, room, year)
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, **d)
        tmp.replace(p)
        if log:
            log(f"pool {room}-{year} {k}: {len(krow)} 个样本")
    if log:
        log(f"pool {room}-{year}: 用时 {time.time() - t0:.0f} 秒")
    return "ok"
