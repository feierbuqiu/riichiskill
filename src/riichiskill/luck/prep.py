"""一个对局块的输入准备与内核调用：把重放缓存与派生特征里一段连续的对局整理成内核要的数组，取回随机节点的记录。

对局块 = 重放缓存里对局序号 [gi0, gi1)。返回的记录里，小局用整年行号（kyoku.parquet 的行），事件用整年事件下标。
"""
from __future__ import annotations

import threading

import numpy as np

from riichiskill.feats import YearFeats
from riichiskill.replay import consts as RC
from riichiskill.replay.cache import YearCache

from . import common as C
from . import gtab as GT
from . import kernel as K

_KH_LOCK = threading.Lock()


class YearData:
    """某一年的缓存、特征与对局表的句柄（读取都是内存映射或一次性读入的小表）。"""

    def __init__(self, year: int, need_feats: bool = True):
        self.year = C.check_year(year)
        self.yc = YearCache(self.year)
        self.yf = YearFeats(self.year, cache=self.yc) if need_feats else None
        self.gt = GT.game_table(self.year)
        self.g = self.yc.g
        self.n_games = self.yc.n_games
        assert len(self.gt["keep"]) == self.n_games
        self.cnt = (self.g["kyoku_hi"] - self.g["kyoku_lo"]).astype(np.int64)

    def chunk_ranges(self, games_per_chunk: int = 1500, mask: np.ndarray | None = None):
        """把对局序号切成连续的块；mask（对局上的布尔数组）给定时，只保留含有 mask 为真的对局的块。"""
        out = []
        for a in range(0, self.n_games, games_per_chunk):
            b = min(a + games_per_chunk, self.n_games)
            if mask is not None and not mask[a:b].any():
                continue
            out.append((a, b))
        return out


def run_chunk(yd: YearData, gi0: int, gi1: int, sample_q: int = 65536, seed: int = 0, track_hands: bool = False,
              debug: bool = False, game_sel: np.ndarray | None = None, need_feats: bool = True) -> dict:
    """对局块 [gi0, gi1) 的随机节点记录。game_sel：块内每个对局是否处理（再与对局表的 keep 相与）。
    need_feats=False 时不读派生特征（特征列填 0），只用来取小局级的量（里宝时的未见牌、立直成立集合、配牌特征里与特征无关的部分）。"""
    g = yd.g
    e_lo, e_hi = int(g["ev_lo"][gi0]), int(g["ev_hi"][gi1 - 1])
    m_lo, m_hi = int(g["meld_lo"][gi0]), int(g["meld_hi"][gi1 - 1])
    k_lo, k_hi = int(g["kyoku_lo"][gi0]), int(g["kyoku_hi"][gi1 - 1])
    nk = k_hi - k_lo
    ev = np.ascontiguousarray(np.array(yd.yc.events[e_lo:e_hi]))
    meld = np.ascontiguousarray(np.array(yd.yc.melds[m_lo:m_hi])) if m_hi > m_lo else np.zeros((1, 8), np.uint8)
    with _KH_LOCK:                      # 缓存里的 ParquetFile 与行组缓存不能被多个线程同时读（apply.py 用线程池）
        kh = yd.yc.kyoku_headers(k_lo, k_hi).astype(np.int32)
    kh[:, RC.KH_EV_LO] -= e_lo
    kh[:, RC.KH_EV_HI] -= e_lo
    kh[:, RC.KH_MELD_LO] -= m_lo
    kh[:, RC.KH_MELD_HI] -= m_lo
    cnt = yd.cnt[gi0:gi1]
    keep = yd.gt["keep"][gi0:gi1].copy()
    if game_sel is not None:
        keep &= game_sel
    aka_k = np.repeat(yd.g["aka"][gi0:gi1], cnt).astype(np.int8)
    sel = np.repeat(keep, cnt).astype(np.int8)
    ne = e_hi - e_lo
    if need_feats:
        fe = yd.yf.events(e_lo, e_hi)
        st = yd.yf.kyoku_start(k_lo, k_hi)
        f_sh = np.ascontiguousarray(fe["shanten"])
        f_eff = np.ascontiguousarray(fe["eff"])
        f_fur = np.ascontiguousarray(fe["furiten"])
        f_mask = np.ascontiguousarray(fe["mask"].astype(np.int64))
        s_sh = np.ascontiguousarray(st["shanten"])
        s_eff = np.ascontiguousarray(st["eff"])
        s_fur = np.ascontiguousarray(st["furiten"])
        s_mask = np.ascontiguousarray(st["mask"].astype(np.int64))
    else:
        f_sh = np.zeros((ne, 4), np.int8)
        f_eff = np.zeros((ne, 4), np.uint8)
        f_fur = np.zeros((ne, 4), np.bool_)
        f_mask = np.zeros((ne, 4), np.int64)
        s_sh = np.zeros((nk, 4), np.int8)
        s_eff = np.zeros((nk, 4), np.uint8)
        s_fur = np.zeros((nk, 4), np.bool_)
        s_mask = np.zeros((nk, 4), np.int64)
    n_ts = int((ev[:, 0] == K.EV_TSUMO).sum())
    n_dr = int((ev[:, 0] == K.EV_DORA).sum())
    if sample_q >= 65536:
        cap = n_ts
    elif sample_q <= 0:
        cap = 1
    else:
        p = sample_q / 65536.0
        cap = int(n_ts * p + 6.0 * (n_ts * p * (1 - p)) ** 0.5 + 200)
    ni_cap = n_dr + nk
    d_krow = np.zeros(cap, np.int32)
    d_ev = np.zeros(cap, np.int32)
    d_ctx = np.zeros((cap, K.NCTX), np.int16)
    d_cnt = np.zeros((cap, K.N_CLS), np.int16)
    d_act = np.zeros(cap, np.int8)
    d_tile = np.zeros(cap, np.int8)
    d_leak = np.zeros((cap, 2), np.int8)
    d_cntbad = np.zeros((cap if track_hands else 1, K.N_CLS), np.int16)
    d_n37 = np.zeros((cap if debug else 1, 37), np.int16)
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
        np.int64(sample_q), np.int64(seed), np.int64(e_lo), bool(track_hands), bool(debug),
        d_krow, d_ev, d_ctx, d_cnt, d_act, d_tile, d_leak, d_cntbad, d_n37,
        i_krow, i_ev, i_ctx, i_n, i_inc, i_tile, k_deal, k_uran, k_reachmask, k_ok)
    out = dict(
        gi0=gi0, gi1=gi1, k_lo=k_lo, k_hi=k_hi, e_lo=e_lo, nd=int(nd), ni=int(ni), status=int(status),
        d_krow=d_krow[:nd] + np.int32(k_lo), d_ev=d_ev[:nd] + np.int32(e_lo), d_ctx=d_ctx[:nd].copy(),
        d_cnt=d_cnt[:nd].copy(), d_act=d_act[:nd].copy(), d_tile=d_tile[:nd].copy(), d_leak=d_leak[:nd].copy(),
        i_krow=i_krow[:ni] + np.int32(k_lo), i_ev=np.where(i_ev[:ni] >= 0, i_ev[:ni] + e_lo, -1).astype(np.int32),
        i_ctx=i_ctx[:ni].copy(), i_n=i_n[:ni].copy(), i_inc=i_inc[:ni].copy(), i_tile=i_tile[:ni].copy(),
        k_deal=k_deal, k_uran=k_uran, k_reachmask=k_reachmask, k_ok=k_ok, sel=sel, kh=kh,
        k_game=np.repeat(np.arange(gi0, gi1), cnt).astype(np.int32),
    )
    if track_hands:
        out["d_cntbad"] = d_cntbad[:nd].copy()
    if debug:
        out["d_n37"] = d_n37[:nd].copy()
    return out
