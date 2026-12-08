"""派生特征的读取接口（内存映射）。

用法::

    from riichiskill.feats import YearFeats
    yf = YearFeats(2019)
    a = yf.events(lo, hi)        # 整年事件下标 [lo, hi) 之后的特征，各数组形状 (hi-lo, 4)，座位是绝对座位
    g = yf.game(i)               # 第 i 个半庄（重放缓存里的对局序号）每个事件之后的特征，另带每个小局的开局状态
    s = yf.kyoku_states(k)       # 第 k 个小局的 n+1 行状态：第 0 行是开局，第 j 行是处理了 j 个事件之后
    b = yf.before([i, ...])      # 事件 i“发生之前”的状态（第一个事件取开局状态，其余取事件 i-1 之后）
    c = yf.after([i, ...])       # 事件 i“发生之后”的状态

返回的字典里的数组（形状 (n, 4)，第二维是座位）：

    valid          bool   该小局没有被跳过（err 非零的小局整局跳过，其余字段为 0 / False）
    shanten        int8   向听数，−1 表示和了形；13 枚状态是打牌后的手牌，14 枚状态（st14）是摸牌或鸣牌后的手牌
    eff            uint8  有效进张枚数 = Σ 牌种标记 × 全视野未见枚数（14 枚状态沿用最近一次 13 枚状态的标记）
    wait_count     uint8  听牌枚数：13 枚状态且向听数为 0 时等于 eff，其余为 0
    st14           bool   手牌多一枚（摸牌后、吃碰后，尚未打牌）
    furiten_river  bool   听牌（13 枚、向听数 0）且自己的舍牌里有听牌面的牌种
    furiten_pass   bool   听牌（13 枚、向听数 0）且放过了和了机会（同巡振听，或立直后见逃）
    nowait         bool   听牌但牌种标记为空；向听数库把每种牌至多 4 枚当硬约束，向听数 0 的手牌标记不会为空，恒为 False
    furiten        bool   furiten_river 或 furiten_pass
    dora           uint8  手牌与副露里的宝牌枚数（含赤五，按已翻开的指示牌，不含里宝）
    mask           uint64 牌种标记（34 位，第 t 位对应 type34 的牌种 t）；`unpack_mask` 可展开成 (…, 34) 布尔
    word           uint16 原始字（见 consts.py）

编码说明见 consts.py 开头。
"""
from __future__ import annotations

import json
import os

import numpy as np
from numba import njit

from riichiskill.replay.consts import MAX_YEAR, MIN_YEAR

from . import consts as FC

FEATS_ROOT = os.path.expanduser("~/riichiskill/feats")


class FeatsError(RuntimeError):
    pass


def _check_year(year: int) -> None:
    if not (MIN_YEAR <= int(year) <= MAX_YEAR):
        raise FeatsError(f"年份 {year} 不在 {MIN_YEAR}–{MAX_YEAR} 之内（2025 及以后是封存数据）")


def year_done(year: int, root: str | None = None) -> bool:
    _check_year(year)
    return os.path.exists(os.path.join(root or FEATS_ROOT, str(year), "meta.json"))


# ---------------------------------------------------------------------------------------------------------
# 解码
# ---------------------------------------------------------------------------------------------------------
def decode_words(w) -> dict:
    """16 位字数组（任意形状）解码成字段字典（不含 mask / dora，它们来自旁表）。"""
    w = np.asarray(w).astype(np.uint16, copy=False)
    sh1 = (w & FC.SH1_MASK).astype(np.int16)
    valid = sh1 != 15
    st14 = ((w >> FC.ST14_BIT) & 1).astype(bool) & valid
    fr = ((w >> FC.FUR_RV_BIT) & 1).astype(bool) & valid
    fp = ((w >> FC.FUR_PS_BIT) & 1).astype(bool) & valid
    nw = ((w >> FC.NOWAIT_BIT) & 1).astype(bool) & valid
    eff = (((w >> FC.EFF_SHIFT) & FC.EFF_MASK) * valid).astype(np.uint8)
    shanten = np.where(valid, sh1 - 1, 0).astype(np.int8)
    tenp13 = valid & ~st14 & (shanten == 0)
    return dict(valid=valid, shanten=shanten, eff=eff, wait_count=np.where(tenp13, eff, 0).astype(np.uint8),
                st14=st14, furiten_river=fr, furiten_pass=fp, furiten=fr | fp, nowait=nw, word=w)


def unpack_mask(m) -> np.ndarray:
    """牌种标记（uint64 数组，任意形状）展开成形状 (…, 34) 的布尔数组。"""
    m = np.asarray(m).astype(np.uint64, copy=False)
    return ((m[..., None] >> np.arange(34, dtype=np.uint64)) & np.uint64(1)).astype(bool)


# ---------------------------------------------------------------------------------------------------------
# 旁表查找（Numba）
# ---------------------------------------------------------------------------------------------------------
@njit(cache=True, nogil=True)
def _fill_rows(side, p0, p1, rel0, nrow, out_m, out_d):
    """小局的旁表记录在 [p0, p1)；输出第 rel0 .. rel0+nrow−1 行状态的牌种标记与宝牌枚数（0 行是开局）。"""
    cm = np.zeros(4, np.int64)
    cd = np.zeros(4, np.int64)
    p = p0
    for r in range(nrow):
        rel = rel0 + r
        while p < p1 and ((side[p] >> FC.REC_REL_SHIFT) & FC.REC_REL_MAX) <= rel:
            v = side[p]
            s = (v >> FC.REC_SEAT_SHIFT) & 3
            cm[s] = v & FC.REC_MASK34
            cd[s] = (v >> FC.REC_DORA_SHIFT) & FC.REC_DORA_MAX
            p += 1
        for s in range(4):
            out_m[r, s] = cm[s]
            out_d[r, s] = cd[s]


@njit(cache=True, nogil=True)
def _fill_range(side, side_index, kyoku_ev, lo, hi, k0, out_m, out_d):
    """整年事件下标 [lo, hi)，每个事件之后的牌种标记与宝牌枚数；k0 是包含 lo 的小局。"""
    k = k0
    row = 0
    n = hi - lo
    while row < n:
        ke0 = kyoku_ev[k]
        ke1 = kyoku_ev[k + 1]
        a = lo if lo > ke0 else ke0
        b = hi if hi < ke1 else ke1
        if b > a:
            _fill_rows(side, side_index[k], side_index[k + 1], a - ke0 + 1, b - a, out_m[row:row + (b - a)],
                       out_d[row:row + (b - a)])
            row += b - a
        k += 1


@njit(cache=True, nogil=True)
def _lookup(dense, start, side, side_index, kyoku_ev, ks, rels, out_w, out_m, out_d):
    """逐个 (小局序号, rel) 取状态：rel = 0 是开局，rel = j 是处理了 j 个事件之后。"""
    tm = np.zeros((1, 4), np.int64)
    td = np.zeros((1, 4), np.int64)
    for q in range(ks.shape[0]):
        k = ks[q]
        rel = rels[q]
        for s in range(4):
            if rel == 0:
                out_w[q, s] = start[k, s]
            else:
                out_w[q, s] = dense[kyoku_ev[k] + rel - 1, s]
        _fill_rows(side, side_index[k], side_index[k + 1], rel, 1, tm, td)
        for s in range(4):
            out_m[q, s] = tm[0, s]
            out_d[q, s] = td[0, s]


# ---------------------------------------------------------------------------------------------------------
class YearFeats:
    """一个年份的派生特征（内存映射）。"""

    def __init__(self, year: int, root: str | None = None, cache=None):
        _check_year(year)
        self.year = int(year)
        self.dir = os.path.join(root or FEATS_ROOT, str(self.year))
        mp = os.path.join(self.dir, "meta.json")
        if not os.path.exists(mp):
            raise FeatsError(f"{self.dir} 没有完成的特征（缺 meta.json）")
        with open(mp, encoding="utf-8") as f:
            self.meta = json.load(f)
        if self.meta["format_version"] != FC.FORMAT_VERSION:
            raise FeatsError("特征格式版本不符")
        ne, nk, ns = self.meta["events"], self.meta["kyoku"], self.meta["side_records"]
        self.n_events, self.n_kyoku, self.n_side = ne, nk, ns
        d = self.dir
        self.dense = np.memmap(os.path.join(d, "dense.bin"), np.uint16, "r", shape=(ne, 4))
        self.start = np.memmap(os.path.join(d, "start.bin"), np.uint16, "r", shape=(nk, 4))
        self.side = np.memmap(os.path.join(d, "side.bin"), np.int64, "r", shape=(ns,))
        self.side_index = np.memmap(os.path.join(d, "side_index.bin"), np.int64, "r", shape=(nk + 1,))
        self.kyoku_ev = np.memmap(os.path.join(d, "kyoku_ev.bin"), np.int64, "r", shape=(nk + 1,))
        self._cache = cache

    # ------------------------------------------------------------------ 与重放缓存的联系
    @property
    def cache(self):
        if self._cache is None:
            from riichiskill.replay.cache import YearCache
            self._cache = YearCache(self.year)
        return self._cache

    def kyoku_of(self, idx):
        """整年事件下标（标量或数组）所在的小局序号。"""
        idx = np.asarray(idx, np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_events):
            raise IndexError("事件下标越界")
        return np.searchsorted(self.kyoku_ev, idx, side="right") - 1

    # ------------------------------------------------------------------ 取数
    def _decode(self, words, mask, dora) -> dict:
        out = decode_words(words)
        valid = out["valid"]
        out["mask"] = np.where(valid, mask, 0).astype(np.uint64)
        out["dora"] = np.where(valid, dora, 0).astype(np.uint8)
        return out

    def events(self, lo: int, hi: int) -> dict:
        """整年事件下标 [lo, hi) 里每个事件“处理完之后”的特征（与 events.bin 的行一一对应）。"""
        lo, hi = int(lo), int(hi)
        if not (0 <= lo <= hi <= self.n_events):
            raise IndexError("事件区间越界")
        n = hi - lo
        w = np.array(self.dense[lo:hi])
        m = np.zeros((n, 4), np.int64)
        d = np.zeros((n, 4), np.int64)
        if n:
            k0 = int(np.searchsorted(self.kyoku_ev, lo, side="right") - 1)
            _fill_range(np.asarray(self.side), np.asarray(self.side_index), np.asarray(self.kyoku_ev), lo, hi, k0,
                        m, d)
        return self._decode(w, m, d)

    def kyoku_start(self, k_lo: int, k_hi: int) -> dict:
        """小局序号 [k_lo, k_hi) 的开局状态（配牌入手、开局宝牌指示牌已翻开）。形状 (k_hi-k_lo, 4)。"""
        k_lo, k_hi = int(k_lo), int(k_hi)
        if not (0 <= k_lo <= k_hi <= self.n_kyoku):
            raise IndexError("小局区间越界")
        n = k_hi - k_lo
        w = np.array(self.start[k_lo:k_hi])
        m = np.zeros((n, 4), np.int64)
        d = np.zeros((n, 4), np.int64)
        ks = np.arange(k_lo, k_hi, dtype=np.int64)
        tw = np.zeros((n, 4), np.uint16)
        _lookup(np.asarray(self.dense), np.asarray(self.start), np.asarray(self.side), np.asarray(self.side_index),
                np.asarray(self.kyoku_ev), ks, np.zeros(n, np.int64), tw, m, d)
        return self._decode(w, m, d)

    def kyoku_states(self, k: int) -> dict:
        """第 k 个小局的 n+1 行状态：第 0 行是开局，第 j 行是处理了 j 个事件之后（n 是小局的事件数）。"""
        k = int(k)
        if not (0 <= k < self.n_kyoku):
            raise IndexError("小局序号越界")
        e0, e1 = int(self.kyoku_ev[k]), int(self.kyoku_ev[k + 1])
        n = e1 - e0
        w = np.concatenate([np.array(self.start[k:k + 1]), np.array(self.dense[e0:e1])], axis=0)
        m = np.zeros((n + 1, 4), np.int64)
        d = np.zeros((n + 1, 4), np.int64)
        _fill_rows(np.asarray(self.side), int(self.side_index[k]), int(self.side_index[k + 1]), 0, n + 1, m, d)
        return self._decode(w, m, d)

    def game(self, gi: int) -> dict:
        """第 gi 个半庄（重放缓存里的对局序号）。每个事件之后的特征（形状 (事件数, 4)），另有：
        start_* 每个小局的开局状态（形状 (小局数, 4)）、kyoku_offsets（每个小局的第一个事件在本半庄里的下标，
        长度 小局数+1）、event_lo / event_hi（整年下标）、game_id。"""
        yc = self.cache
        e0, e1 = int(yc.g["ev_lo"][gi]), int(yc.g["ev_hi"][gi])
        k0, k1 = int(yc.g["kyoku_lo"][gi]), int(yc.g["kyoku_hi"][gi])
        out = self.events(e0, e1)
        st = self.kyoku_start(k0, k1)
        for key, v in st.items():
            out["start_" + key] = v
        out["kyoku_offsets"] = np.array(self.kyoku_ev[k0:k1 + 1]) - e0
        out["event_lo"], out["event_hi"] = e0, e1
        out["kyoku_lo"], out["kyoku_hi"] = k0, k1
        out["game_id"] = yc.game_ids[gi]
        return out

    def _states(self, idx, shift: int) -> dict:
        idx = np.atleast_1d(np.asarray(idx, np.int64))
        ks = self.kyoku_of(idx)
        rels = idx - np.asarray(self.kyoku_ev)[ks] + shift
        n = len(idx)
        w = np.zeros((n, 4), np.uint16)
        m = np.zeros((n, 4), np.int64)
        d = np.zeros((n, 4), np.int64)
        _lookup(np.asarray(self.dense), np.asarray(self.start), np.asarray(self.side), np.asarray(self.side_index),
                np.asarray(self.kyoku_ev), ks.astype(np.int64), rels.astype(np.int64), w, m, d)
        return self._decode(w, m, d)

    def before(self, idx) -> dict:
        """整年事件下标 idx 的事件“发生之前”的状态：小局的第一个事件取开局状态，其余取事件 idx−1 之后。
        估值网络的随机节点（摸牌、杠宝牌指示牌）取特征用这个。"""
        return self._states(idx, 0)

    def after(self, idx) -> dict:
        """事件 idx“发生之后”的状态（与 events(idx, idx+1) 相同，但可以一次取一批下标）。"""
        return self._states(idx, 1)
