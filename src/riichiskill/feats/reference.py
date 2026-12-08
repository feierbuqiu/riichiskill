"""“每个事件全部重算”的参考实现（与增量内核完全独立）。

做法：对每个小局取重放引擎的逐事件快照（手牌、副露、牌河、指示牌、未见枚数、立直状态都是引擎自己维护并逐事件核对过的），
对每个事件之后的每个座位，**从头**用向听数库算：向听数、13 枚状态的牌种标记；14 枚状态沿用该座位最近一次 13 枚状态的标记；
有效进张枚数 = 标记与未见枚数逐牌种相乘求和；宝牌枚数 = 手牌加副露里每枚牌的宝牌数；河振听 = 标记与牌河牌种相交；
放过和了机会按“整个事件历史”逐个判定（见 `_pass_flags`）。不共用内核的任何状态或增量逻辑。
"""
from __future__ import annotations

import numpy as np

from riichiskill.hand import effective_tiles_many, shanten_many
from riichiskill.replay import api
from riichiskill.replay import consts as C
from riichiskill.tiles import dora_of_indicator, to34

from . import consts as FC

_T34 = np.array([to34(t) for t in range(37)], np.int64)
_DORA_NEXT = np.array([dora_of_indicator(i) for i in range(34)], np.int64)


def fold34(x37: np.ndarray) -> np.ndarray:
    """(…, 37) 枚数（赤五分开）→ (…, 34) 枚数（赤五并入五）。"""
    y = x37[..., :34].astype(np.int64).copy()
    y[..., 4] += x37[..., 34]
    y[..., 13] += x37[..., 35]
    y[..., 22] += x37[..., 36]
    return y


def pack_bits(b: np.ndarray) -> np.ndarray:
    """(…, 34) 布尔 → (…) int64。"""
    return (b.astype(np.int64) << np.arange(34, dtype=np.int64)).sum(axis=-1)


def unpack_bits(m: np.ndarray) -> np.ndarray:
    return ((m[..., None] >> np.arange(34, dtype=np.int64)) & 1).astype(bool)


def decode_trace(tr: np.ndarray) -> dict:
    """逐事件快照矩阵 (n+1, SNAP_LEN) → 各部分（第 j 行是处理了 j 个事件之后）。布局见 engine.snapshot。"""
    n1 = tr.shape[0]
    o = 0
    Z = tr[:, o:o + (C.Z_ROWS - 1) * 37].reshape(n1, C.Z_ROWS - 1, 37)
    o += (C.Z_ROWS - 1) * 37
    S = tr[:, o:o + C.S_LEN]
    o += C.S_LEN
    riv = tr[:, o:o + 4 * C.RIV_MAX].reshape(n1, 4, C.RIV_MAX)
    return dict(hand=Z[:, C.Z_HAND:C.Z_HAND + 4], meld=Z[:, C.Z_MELD:C.Z_MELD + 4], ind=Z[:, C.Z_IND],
                n=Z[:, C.Z_N], S=S, riv=riv)


def _pass_flags(evk: np.ndarray, tenp13: np.ndarray, mask: np.ndarray, reach: np.ndarray):
    """逐行（第 r 行是处理了 r 个事件之后）的同巡振听与立直后见逃标记，形状 (n+1, 4)。

    登记规则：事件 e 是座位 x 的舍牌（或加杠），事件 e+1 存在且不是和了；此时（即第 e+1 行的状态）座位 y≠x 听牌（13 枚状态、
    向听数 0）且标记含该牌种，就放过了一次和了机会：y 已立直（第 e+1 行的立直状态 ≥ 1）记作立直后见逃，否则记作同巡振听。
    第 r 行可见的条件：登记发生在事件 e+1，而第 r 行是处理了事件 0..r−1 之后，所以要求 e+1 ≤ r−1。
    同巡振听在 y 自己的下一次舍牌（事件 i，i > e）处理之后解除：第 r 行仍有效当且仅当 (e, r−1] 里没有 y 的舍牌。
    立直后见逃一直有效到小局结束。
    """
    n = len(evk)
    n1 = n + 1
    kind = evk[:, 0].astype(np.int64)
    seat = evk[:, 1].astype(np.int64)
    tile = evk[:, 2].astype(np.int64)
    pt = np.zeros((n, 4), np.int64)
    pr = np.zeros((n, 4), np.int64)
    for e in range(n - 1):
        if kind[e] in (C.EV_DAHAI, C.EV_KAKAN) and kind[e + 1] != C.EV_HORA:
            x = seat[e]
            kd = _T34[tile[e]]
            row = e + 1
            for y in range(4):
                if y != x and tenp13[row, y] and (int(mask[row, y]) >> int(kd)) & 1:
                    if reach[row, y] >= 1:
                        pr[e, y] = 1
                    else:
                        pt[e, y] = 1
    cpt = np.concatenate([np.zeros((1, 4), np.int64), np.cumsum(pt, axis=0)])   # cpt[j] = Σ_{e<j} pt[e]
    cpr = np.concatenate([np.zeros((1, 4), np.int64), np.cumsum(pr, axis=0)])
    tp = np.zeros((n1, 4), bool)
    rp = np.zeros((n1, 4), bool)
    for y in range(4):
        last = -1                                     # 事件 0..r−1 里 y 的最后一次舍牌的下标
        for r in range(1, n1):
            i = r - 1
            if kind[i] == C.EV_DAHAI and seat[i] == y:
                last = i
            hi_e = r - 2                              # e ≤ r−2
            if hi_e >= 0:
                rp[r, y] = cpr[hi_e + 1, y] > 0
                lo_e = last + 1                       # e > last
                if lo_e <= hi_e:
                    tp[r, y] = (cpt[hi_e + 1, y] - cpt[lo_e, y]) > 0
    return tp, rp


def reference_kyoku(ga, k: int, ws=None) -> dict:
    """第 k 个小局的参考特征：words (n+1, 4) uint16（第 0 行是开局）、mask (n+1, 4) int64、dora (n+1, 4) int64。"""
    err, tr = api.kyoku_trace(ga, k, ws=ws)
    if err != 0:
        raise ValueError(f"小局 {k} 的重放出错：{err}")
    d = decode_trace(tr)
    n1 = tr.shape[0]
    S = d["S"]
    hand34 = fold34(d["hand"])                                       # (n1, 4, 34)
    nm = np.stack([S[:, C.S_NMELD + s] for s in range(4)], axis=1).astype(np.int64)
    hsum = hand34.sum(axis=2)
    st14 = hsum == 14 - 3 * nm
    st13 = hsum == 13 - 3 * nm
    if not (st14 | st13).all():
        raise ValueError(f"小局 {k} 有手牌枚数与副露数不符的行")
    sh = shanten_many(hand34.reshape(-1, 34).astype(np.uint8), nm.reshape(-1).astype(np.int8)).reshape(n1, 4)
    sh = sh.astype(np.int64)
    # 13 枚状态的牌种标记：从头算；14 枚状态沿用该座位上一次 13 枚状态的标记
    mask13 = np.zeros((n1, 4), np.int64)
    sel = np.nonzero(st13.reshape(-1))[0]
    if len(sel):
        fl, sh2 = effective_tiles_many(hand34.reshape(-1, 34)[sel].astype(np.uint8), nm.reshape(-1)[sel].astype(np.int8))
        assert (sh2.astype(np.int64) == sh.reshape(-1)[sel]).all()
        mask13.reshape(-1)[sel] = pack_bits(fl.astype(bool))
    mask = mask13.copy()
    for r in range(1, n1):
        for s in range(4):
            if st14[r, s]:
                mask[r, s] = mask[r - 1, s]
    assert not st14[0].any()
    # 有效进张枚数
    n34 = fold34(d["n"])                                             # (n1, 34)
    eff = (unpack_bits(mask) * n34[:, None, :]).sum(axis=2)
    # 宝牌枚数
    own37 = d["hand"].astype(np.int64) + d["meld"].astype(np.int64)
    own34 = fold34(own37)
    nred = own37[..., 34:].sum(axis=2)
    ind34 = fold34(d["ind"])
    dmult = np.zeros((n1, 34), np.int64)
    for kk in range(34):
        dmult[:, _DORA_NEXT[kk]] += ind34[:, kk]
    dora = (own34 * dmult[:, None, :]).sum(axis=2) + nred
    # 河振听：自己的全部舍牌（含被鸣走的）
    riv = d["riv"].astype(np.int64)                                  # 0 空；否则 1 + 牌 + 64*被鸣 + 128*摸切
    bits = np.where(riv > 0, np.int64(1) << _T34[np.clip(riv - 1, 0, None) & 63], 0)
    river = np.bitwise_or.reduce(bits, axis=2)                       # (n1, 4)
    tenp13 = st13 & (sh == 0)
    reach = np.stack([S[:, C.S_REACH + s] for s in range(4)], axis=1)
    tp, rp = _pass_flags(ga.kyoku_events(k), tenp13, mask, reach)
    fr_rv = tenp13 & ((mask & river) != 0)
    fr_ps = tenp13 & (tp | rp)
    nowait = tenp13 & (mask == 0)
    words = ((sh + 1) | (eff << FC.EFF_SHIFT) | (st14.astype(np.int64) << FC.ST14_BIT) |
             (fr_rv.astype(np.int64) << FC.FUR_RV_BIT) | (fr_ps.astype(np.int64) << FC.FUR_PS_BIT) |
             (nowait.astype(np.int64) << FC.NOWAIT_BIT))
    assert words.min() >= 0 and words.max() < 1 << 15
    return dict(words=words.astype(np.uint16), mask=mask, dora=dora, shanten=sh, eff=eff, st14=st14,
                river=river, tenp13=tenp13, n34=n34)


def kernel_kyoku_states(feat: dict, ga, k: int) -> dict:
    """把 build.features_from_arrays 的结果里第 k 个小局展开成与 reference_kyoku 同形状的 words / mask / dora。"""
    from .reader import _fill_rows
    kh = ga.kh
    e0, e1 = int(kh[k, C.KH_EV_LO]), int(kh[k, C.KH_EV_HI])
    n = e1 - e0
    cnt = feat["cnt"].astype(np.int64)
    p0 = int(cnt[:k].sum())
    p1 = p0 + int(cnt[k])
    words = np.concatenate([feat["start"][k:k + 1], feat["dense"][e0:e1]], axis=0)
    m = np.zeros((n + 1, 4), np.int64)
    d = np.zeros((n + 1, 4), np.int64)
    _fill_rows(feat["rec"], p0, p1, 0, n + 1, m, d)
    return dict(words=words, mask=m, dora=d)


def diff_kyoku(ref: dict, got: dict) -> dict:
    """逐字段比较，返回各字段不一致的 (行, 座位) 个数。"""
    wr, wg = ref["words"], got["words"]
    out = dict(words=int((wr != wg).sum()), mask=int((ref["mask"] != got["mask"]).sum()),
               dora=int((ref["dora"] != got["dora"]).sum()))
    for name, shift, width in (("shanten", 0, 4), ("eff", FC.EFF_SHIFT, 7), ("st14", FC.ST14_BIT, 1),
                               ("furiten_river", FC.FUR_RV_BIT, 1), ("furiten_pass", FC.FUR_PS_BIT, 1),
                               ("nowait", FC.NOWAIT_BIT, 1)):
        a = (wr.astype(np.int64) >> shift) & ((1 << width) - 1)
        b = (wg.astype(np.int64) >> shift) & ((1 << width) - 1)
        out[name] = int((a != b).sum())
    return out
