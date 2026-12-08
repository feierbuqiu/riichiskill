"""G 的对照基线（只用训练期的数据拟合）。全部返回 (n, 24) 的排列概率（float64，每行和为 1）。

  均匀基线        每个座位的四个名次各 1/4，即 24 种排列各 1/24。
  当前名次原样保持  预测“终局排列 = 当前排列”（当前名次：点数高者靠前，同分座位号小者靠前），
                  按局序（东一 … 西四）分别用训练期的命中频率定概率，做加一平滑：
                  P(当前排列) = (m + 1) / (n + 24)，其余 23 种排列平分剩下的概率（各 ((n−m)/23 + 1) / (n + 24)）。
  查表基线        键 = （局序 0..11、亲家的当前名次 0..3、一二位差、二三位差、三四位差各分 6 档）共 12×4×216 个格子；
                  每个格子数训练期里“当前第 k 名最终得第几名”的 24 种相对结果，用上一层（局序 × 亲家名次）的分布做先验平滑
                  （先验权重 20 个样本）；预测时把相对结果换回绝对座位的排列。
"""
from __future__ import annotations

import numpy as np

from .perms import N_PERM, PERM_INDEX, PERMS, perm_index, ranks_from_points, seat_at_rank


def _ridx(X):
    return np.minimum(np.asarray(X[:, 0]).astype(np.int64), 11)


class UniformBaseline:
    name = "uniform"

    def predict(self, X) -> np.ndarray:
        return np.full((len(X), N_PERM), 1.0 / N_PERM)


class CurrentRankBaseline:
    name = "current_rank"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.p_match = np.full(12, 1.0 / N_PERM)
        self.p_other = np.full(12, 1.0 / N_PERM)

    def fit(self, X, y, chunk: int = 1 << 21) -> "CurrentRankBaseline":
        n = np.zeros(12)
        m = np.zeros(12)
        for lo in range(0, len(X), chunk):                                  # 分块累加，内存不随训练集大小增长
            Xc = X[lo:lo + chunk]
            r = _ridx(Xc)
            cur = perm_index(ranks_from_points(Xc[:, 4:8].astype(np.int64)))
            hit = (cur == np.asarray(y[lo:lo + chunk]).astype(np.int64))
            n += np.bincount(r, minlength=12)
            m += np.bincount(r, weights=hit.astype(np.float64), minlength=12)
        a = self.alpha
        self.p_match = (m + a) / (n + N_PERM * a)
        self.p_other = ((n - m) / (N_PERM - 1) + a) / (n + N_PERM * a)
        return self

    def predict(self, X) -> np.ndarray:
        r = _ridx(X)
        cur = perm_index(ranks_from_points(X[:, 4:8].astype(np.int64)))
        P = np.repeat(self.p_other[r][:, None], N_PERM, axis=1)
        P[np.arange(len(X)), cur] = self.p_match[r]
        return P


_GAP_EDGES = np.array([2000, 5000, 10000, 20000, 40000])


class TableBaseline:
    name = "table"

    def __init__(self, prior_weight: float = 20.0):
        self.prior_weight = prior_weight
        self.counts = None
        self.parent = None

    @staticmethod
    def _keys(X):
        pts = X[:, 4:8].astype(np.int64)
        order = seat_at_rank(pts).astype(np.int64)                         # (n, 4) 第 k 名是哪个座位
        s = np.take_along_axis(pts, order, axis=1)                          # 降序点数
        gaps = np.digitize(s[:, :3] - s[:, 1:], _GAP_EDGES)                 # (n, 3) 每个 0..5
        dealer = X[:, 3].astype(np.int64)
        rk = ranks_from_points(pts).astype(np.int64)
        drank = rk[np.arange(len(X)), dealer]
        parent = _ridx(X) * 4 + drank
        key = parent * 216 + gaps[:, 0] * 36 + gaps[:, 1] * 6 + gaps[:, 2]
        return key, parent, order

    def fit(self, X, y, chunk: int = 1 << 21) -> "TableBaseline":
        counts = np.zeros(48 * 216 * N_PERM)
        parent_counts = np.zeros(48 * N_PERM)
        for lo in range(0, len(X), chunk):                                  # 分块累加，内存不随训练集大小增长
            key, parent, order = self._keys(X[lo:lo + chunk])
            ranks_true = PERMS[np.asarray(y[lo:lo + chunk]).astype(np.int64)].astype(np.int64)
            rel = perm_index(np.take_along_axis(ranks_true, order, axis=1))     # 当前第 k 名的最终名次构成的排列
            counts += np.bincount(key * N_PERM + rel, minlength=48 * 216 * N_PERM)
            parent_counts += np.bincount(parent * N_PERM + rel, minlength=48 * N_PERM)
        self.counts = counts.reshape(48 * 216, N_PERM)
        self.parent = parent_counts.reshape(48, N_PERM)
        return self

    def predict(self, X, chunk: int = 1 << 19) -> np.ndarray:
        out = np.empty((len(X), N_PERM))
        for a in range(0, len(X), chunk):
            Xc = X[a:a + chunk]
            key, parent, order = self._keys(Xc)
            pr = self.parent[parent] + 0.5
            pr = pr / pr.sum(axis=1, keepdims=True)
            c = self.counts[key]
            rel = (c + self.prior_weight * pr) / (c.sum(axis=1, keepdims=True) + self.prior_weight)
            # 把相对结果换回绝对排列：绝对排列 p 对应的相对结果 = PERMS[p] 按“第 k 名的座位”取出
            code = np.zeros((N_PERM, len(order)), np.int16)
            for k in range(4):
                code += PERMS[:, order[:, k]].astype(np.int16) * np.int16(4 ** k)    # (24, n)
            idx = PERM_INDEX[code].astype(np.int64)
            out[a:a + chunk] = np.take_along_axis(rel, idx.T, axis=1)
        return out
