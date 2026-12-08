"""玩具牌局的穷举器（Numba）：对全部 34,650 种洗牌结果，穷举每种洗牌下全部动作路径（与策略无关）。

一个「叶子」= 一种洗牌结果 + 一条动作路径（路径上每个决策节点选定动作），记录：
  R      各座位得分
  dstate 路径上每个决策节点的前状态键（按先后顺序），dact 对应动作（0/1）
  rkey   路径上每个随机节点的前状态键（槽位：配牌 [, 指示牌], 第 1..K 次摸牌；没走到的槽位为 −1）
  rout   随机节点的结果（配牌：按座位排列的手牌字段；指示牌与摸牌：牌种）
叶子的概率权重 = (1/34650) × Π 路径上每个决策节点的策略概率（在 estimator 里按策略现算）。

用法：en = enumerate_game(n_players, dora)；返回 Enumeration（见下）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from . import rules as RU

_TAG_DRAW, _TAG_DISC, _TAG_RON, _TAG_IND, _TAG_DEAL = RU.TAG_DRAW, RU.TAG_DISC, RU.TAG_RON, RU.TAG_IND, RU.TAG_DEAL


@njit(cache=True)
def _key(tag, hc, n, disc, nd, ind, actor):
    k = np.int64(0)
    for s in range(n):
        h = np.int64(hc[s, 0]) | (np.int64(hc[s, 1]) << 2) | (np.int64(hc[s, 2]) << 4)
        k |= h << (6 * s)
    d = np.int64(0)
    for i in range(nd):
        d |= np.int64(disc[i]) << (2 * i)
    k |= d << 18
    k |= np.int64(ind + 1) << 34
    k |= np.int64(nd) << 37
    k |= np.int64(actor) << 41
    k |= np.int64(tag) << 43
    return k


@njit(cache=True)
def _value(c0, c1, c2, ind):
    """3 枚牌的和了点数；不是和牌形返回 −1。"""
    if c0 == 3:
        w = 4.0
    elif c1 == 3:
        w = 6.0
    elif c2 == 3:
        w = 8.0
    elif c0 == 1 and c1 == 1 and c2 == 1:
        w = 2.0
    else:
        return -1.0
    if ind >= 0:
        dk = (ind + 1) % 3
        if dk == 0:
            w += 2.0 * c0
        elif dk == 1:
            w += 2.0 * c1
        else:
            w += 2.0 * c2
    return w


@njit(cache=True)
def _play(tiles, n, K, dora, choices, nch_in, rkey, rout, dstate, dact, R):
    """沿 choices 给定的动作走完一条路径（超出 nch_in 的决策默认动作 0 并写回 choices）。返回决策数。"""
    NR = rkey.shape[0]
    for j in range(NR):
        rkey[j] = -1
        rout[j] = -1
    for s in range(3):
        R[s] = 0.0
    hc = np.zeros((3, 3), np.int64)
    for s in range(n):
        hc[s, tiles[2 * s]] += 1
        hc[s, tiles[2 * s + 1]] += 1
    disc = np.zeros(8, np.int64)
    nd = 0
    pos = 2 * n
    ind = -1
    nc = 0
    # 配牌节点
    f = np.zeros(3, np.int64)
    for s in range(n):
        f[s] = hc[s, 0] | (hc[s, 1] << 2) | (hc[s, 2] << 4)
    g = f[:n].copy()
    g.sort()
    kk = np.int64(_TAG_DEAL) << 43
    arr = np.int64(0)
    for s in range(n):
        kk |= g[s] << (6 * s)
        arr |= f[s] << (6 * s)
    rkey[0] = kk
    rout[0] = arr
    j0 = 1
    if dora:
        ind = tiles[pos]
        pos += 1
        rkey[1] = _key(_TAG_IND, hc, n, disc, 0, -1, 0)
        rout[1] = ind
        j0 = 2
    for k in range(K):
        seat = k % n
        t = tiles[pos + k]
        rkey[j0 + k] = _key(_TAG_DRAW, hc, n, disc, nd, ind, seat)
        rout[j0 + k] = t
        hc[seat, t] += 1
        v = _value(hc[seat, 0], hc[seat, 1], hc[seat, 2], ind)
        if v >= 0.0:  # 自摸
            for s in range(n):
                R[s] = -v / (n - 1)
            R[seat] = v
            return nc
        dstate[nc] = _key(_TAG_DISC, hc, n, disc, nd, ind, seat)
        if nc < nch_in:
            a = choices[nc]
        else:
            a = 0
            choices[nc] = 0
        dact[nc] = a
        nc += 1
        pair = -1
        single = -1
        for c in range(3):
            if hc[seat, c] == 2:
                pair = c
            elif hc[seat, c] == 1:
                single = c
        d = single if a == 0 else pair
        hc[seat, d] -= 1
        disc[nd] = d
        nd += 1
        for off in range(1, n):
            q = (seat + off) % n
            hc[q, d] += 1
            v = _value(hc[q, 0], hc[q, 1], hc[q, 2], ind)
            hc[q, d] -= 1
            if v >= 0.0:
                dstate[nc] = _key(_TAG_RON, hc, n, disc, nd, ind, q)
                if nc < nch_in:
                    a2 = choices[nc]
                else:
                    a2 = 0
                    choices[nc] = 0
                dact[nc] = a2
                nc += 1
                if a2 == 1:  # 荣和
                    R[q] = v
                    R[seat] = -v
                    return nc
    return nc


@njit(cache=True)
def _enumerate(shuffles, n, K, dora, fill, lsh, lR, ldn, ldstate, ldact, lrkey, lrout):
    NR = 1 + (1 if dora else 0) + K
    choices = np.zeros(32, np.int64)
    rkey = np.empty(NR, np.int64)
    rout = np.empty(NR, np.int64)
    dstate = np.empty(32, np.int64)
    dact = np.empty(32, np.int64)
    R = np.zeros(3)
    count = 0
    maxd = 0
    for s in range(shuffles.shape[0]):
        tiles = shuffles[s]
        nch = 0
        while True:
            nc = _play(tiles, n, K, dora, choices, nch, rkey, rout, dstate, dact, R)
            if fill:
                lsh[count] = s
                for q in range(3):
                    lR[count, q] = R[q]
                ldn[count] = nc
                for q in range(ldstate.shape[1]):
                    if q < nc:
                        ldstate[count, q] = dstate[q]
                        ldact[count, q] = dact[q]
                    else:
                        ldstate[count, q] = -1
                        ldact[count, q] = 1
                for q in range(NR):
                    lrkey[count, q] = rkey[q]
                    lrout[count, q] = rout[q]
            count += 1
            if nc > maxd:
                maxd = nc
            j = nc - 1
            while j >= 0 and choices[j] == 1:
                j -= 1
            if j < 0:
                break
            choices[j] = 1
            nch = j + 1
    return count, maxd


@dataclass
class Enumeration:
    n: int
    dora: bool
    K: int
    NR: int                      # 随机节点槽位数
    shuffles: np.ndarray         # (34650, 12) int8
    L: int                       # 叶子数
    leaf_shuffle: np.ndarray     # (L,) int32
    R: np.ndarray                # (L, n) float64
    ndec: np.ndarray             # (L,) int8
    dstate_id: np.ndarray        # (L, DM) int32，补位 = NS（哑状态）
    dact: np.ndarray             # (L, DM) int8，补位 = 1
    dstate_keys: np.ndarray      # (NS,) int64 唯一的决策前状态键
    r_pre: np.ndarray            # (L, NR) int32 随机节点前状态编号，没走到 = −1
    r_out: np.ndarray            # (L, NR) int32 随机节点结果，没走到 = −1
    pre_keys: np.ndarray         # (NP,) int64 唯一的随机节点前状态键
    prior: float                 # 每种洗牌的概率 1/34650

    @property
    def NS(self) -> int:
        return len(self.dstate_keys)

    @property
    def NP(self) -> int:
        return len(self.pre_keys)

    def ind_of_leaf(self) -> np.ndarray:
        """每个叶子的指示牌种（没翻指示牌时 −1）。"""
        if not self.dora:
            return np.full(self.L, -1, np.int8)
        return self.shuffles[self.leaf_shuffle, 2 * self.n]

    def slot_names(self) -> list[str]:
        names = ["配牌"]
        if self.dora:
            names.append("指示牌")
        names += [f"摸牌{k + 1}" for k in range(self.K)]
        return names


def enumerate_game(n: int, dora: bool = False, K: int | None = None,
                   shuffles: np.ndarray | None = None) -> Enumeration:
    if n not in (2, 3):
        raise ValueError("n 只能是 2 或 3")
    if K is None:
        K = RU.default_draws(n, dora)
    if 2 * n + (1 if dora else 0) + K > 12:
        raise ValueError("牌不够用")
    if shuffles is None:
        shuffles = RU.all_shuffles()
    NR = 1 + (1 if dora else 0) + K
    dummy = np.zeros((1, 1), np.int64)
    L, DM = _enumerate(shuffles, n, K, dora, False, np.zeros(1, np.int32), np.zeros((1, 3)),
                       np.zeros(1, np.int8), np.zeros((1, 1), np.int64), np.zeros((1, 1), np.int8),
                       dummy, dummy)
    DM = max(int(DM), 1)
    lsh = np.empty(L, np.int32)
    lR = np.empty((L, 3))
    ldn = np.empty(L, np.int8)
    ldstate = np.empty((L, DM), np.int64)
    ldact = np.empty((L, DM), np.int8)
    lrkey = np.empty((L, NR), np.int64)
    lrout = np.empty((L, NR), np.int64)
    L2, _ = _enumerate(shuffles, n, K, dora, True, lsh, lR, ldn, ldstate, ldact, lrkey, lrout)
    assert L2 == L
    # 唯一化
    valid = ldstate >= 0
    dkeys, inv = np.unique(ldstate[valid], return_inverse=True)
    dsid = np.full(ldstate.shape, len(dkeys), np.int32)
    dsid[valid] = inv.astype(np.int32)
    del ldstate, valid, inv
    rvalid = lrkey >= 0
    pkeys, pinv = np.unique(lrkey[rvalid], return_inverse=True)
    rpre = np.full(lrkey.shape, -1, np.int32)
    rpre[rvalid] = pinv.astype(np.int32)
    del lrkey, rvalid, pinv
    return Enumeration(n=n, dora=dora, K=K, NR=NR, shuffles=shuffles, L=L, leaf_shuffle=lsh,
                       R=np.ascontiguousarray(lR[:, :n]), ndec=ldn, dstate_id=dsid, dact=ldact,
                       dstate_keys=dkeys, r_pre=rpre, r_out=lrout.astype(np.int32), pre_keys=pkeys,
                       prior=1.0 / RU.TOTAL_SHUFFLES)
