"""24 种名次排列的编号规则与换算（G 的输出空间）。

编号规则（固定，不再改动）
--------------------------
PERMS = itertools.permutations(range(4)) 的 24 个元素，按字典序排列。
PERMS[p][s] 是座位 s 的名次，名次从 0 起：0 = 一位，1 = 二位，2 = 三位，3 = 四位。
含义是“各座位的名次”，不是“各名次的座位”。座位用绝对编号，0 号是起家。

  PERMS[0]  = (0, 1, 2, 3)：0 号座位一位、1 号二位、2 号三位、3 号四位
  PERMS[1]  = (0, 1, 3, 2)：0 号一位、1 号二位、2 号四位、3 号三位
  PERMS[23] = (3, 2, 1, 0)：0 号四位、1 号三位、2 号二位、3 号一位

由排列分布得到“座位 × 名次”的 4×4 表 M：M[s, r] = 座位 s 得名次 r 的概率
    M[s, r] = Σ_{p : PERMS[p][s] = r} P[p]
每行之和为 1（每个座位必得一个名次），每列之和为 1（每个名次必归一个座位）。

同分时座位号小的名次靠前（与天凤的终局规则一致，也用在“当前名次”上）。
"""
from __future__ import annotations

import itertools

import numpy as np

N_PERM = 24
PERMS = np.array(list(itertools.permutations(range(4))), dtype=np.int8)          # (24, 4)
_CODE_W = np.array([1, 4, 16, 64], dtype=np.int64)


def _build_index() -> np.ndarray:
    idx = np.full(256, -1, np.int8)
    for p in range(N_PERM):
        idx[int((PERMS[p].astype(np.int64) * _CODE_W).sum())] = p
    return idx


PERM_INDEX = _build_index()                                                       # (256,)  四进制编码 -> 排列编号

# 排列 -> 展平的 4×4 指示矩阵：SEAT_RANK_MATRIX[p, 4*s + r] = 1 当且仅当 PERMS[p][s] == r
SEAT_RANK_MATRIX = np.zeros((N_PERM, 16), np.float64)
for _p in range(N_PERM):
    for _s in range(4):
        SEAT_RANK_MATRIX[_p, 4 * _s + int(PERMS[_p, _s])] = 1.0
del _p, _s

RANK_VALUES = np.arange(1, 5, dtype=np.float64)                                   # 名次 0..3 对应的名次数 1..4


def perm_index(ranks) -> np.ndarray:
    """ranks：(n, 4)，各座位的名次（0..3，必须是 0..3 的一个排列）→ (n,) 排列编号（int64）。"""
    r = np.asarray(ranks)
    if r.ndim == 1:
        r = r[None, :]
    if r.size and (r.min() < 0 or r.max() > 3):
        raise ValueError("ranks 的每一行必须是 0..3 的一个排列")
    code = (r.astype(np.int64) * _CODE_W).sum(axis=1)       # 四进制编码是单射，不是排列的行在表里是 -1
    idx = PERM_INDEX[code].astype(np.int64)
    if (idx < 0).any():
        raise ValueError("ranks 的每一行必须是 0..3 的一个排列")
    return idx


def ranks_of_perm(idx) -> np.ndarray:
    """排列编号 → (n, 4) 各座位的名次（0..3）。"""
    return PERMS[np.asarray(idx, dtype=np.int64)]


def ranks_from_points(pts) -> np.ndarray:
    """由四家点数得到名次（0..3，0 为一位）：点数高者靠前，同分座位号小者靠前。pts：(n, 4)。"""
    p = np.asarray(pts)
    if p.ndim == 1:
        p = p[None, :]
    # 按 -pts 稳定排序：同分时保持座位号升序。order[:, k] = 第 k 名的座位
    order = np.argsort(-p.astype(np.int64), axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(4), order.shape), axis=1)
    return ranks.astype(np.int8)


def seat_at_rank(pts) -> np.ndarray:
    """由四家点数得到“第 k 名是哪个座位”：(n, 4)，同分座位号小者靠前。"""
    p = np.asarray(pts)
    if p.ndim == 1:
        p = p[None, :]
    return np.argsort(-p.astype(np.int64), axis=1, kind="stable").astype(np.int8)


def seat_rank_probs(perm_probs) -> np.ndarray:
    """(n, 24) 排列概率 → (n, 4, 4) 座位 × 名次概率。输入、输出都是 numpy；保持输入的浮点精度（至少 float32）。"""
    p = np.asarray(perm_probs)
    if p.dtype not in (np.float32, np.float64):
        p = p.astype(np.float64)
    m = p @ SEAT_RANK_MATRIX.astype(p.dtype)
    return m.reshape(p.shape[:-1] + (4, 4))


def terminal_probs(final_ranks) -> np.ndarray:
    """对局已结束时 G 的取值：真实排列的独热向量。final_ranks：(n, 4)，各座位的名次（0..3）→ (n, 24) float64。"""
    idx = perm_index(final_ranks)
    out = np.zeros((idx.shape[0], N_PERM), np.float64)
    out[np.arange(idx.shape[0]), idx] = 1.0
    return out


def expected_rank(seat_rank) -> np.ndarray:
    """(…, 4, 4) 座位 × 名次概率 → (…, 4) 各座位的平均顺位（1..4 的尺度；四个座位之和恒为 10）。"""
    return np.asarray(seat_rank) @ RANK_VALUES.astype(np.asarray(seat_rank).dtype)
