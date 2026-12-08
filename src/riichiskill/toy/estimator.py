"""玩具牌局上的「修正估计量」与全部精确（非抽样）核对。

估计量：corrected = actual − Σ_{随机节点}[ V(前状态, 实际结果) − Σ_c p(c)·V(前状态, c) ]，
  p(c) = 该牌种未见枚数 / 未见总枚数（未见 = 全部手牌、牌河、指示牌之外；配牌节点：各种分法等概率）。

节点集合（NodeSet）：每个叶子在若干「列」上各有一个节点（前状态编号 + 候选编号），或没走到（−1）。
  随机节点集合 = 配牌、[指示牌]、第 1..K 次摸牌各一列。
价值函数 V 用「边」（前状态, 候选）上的数组表示：
  zero 全 0；hash 由（边的编码、种子、座位）定的伪随机数；exact = E[该座位得分 | 前状态, 候选]（按给定策略组合精确求）；
  noisy = exact + 噪声。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from . import rules as RU
from .policies import hash_uniform

E_PER = 6   # 每个前状态最多 6 个候选（配牌：n! 种分法；其余：3 个牌种）


@dataclass
class NodeSet:
    pre: np.ndarray        # (L, C) int32，没走到 = −1
    cand: np.ndarray       # (L, C) int32，候选编号（没走到的位置无意义）
    edge_p: np.ndarray     # (npre*E_PER,) 候选概率（0 = 不可能）
    edge_code: np.ndarray  # (npre*E_PER,) int64，伪随机价值函数用的编码
    npre: int
    names: list[str]

    @property
    def ne(self) -> int:
        return self.npre * E_PER

    @property
    def edge(self) -> np.ndarray:
        e = getattr(self, "_edge", None)
        if e is None:
            e = np.where(self.pre >= 0, self.pre.astype(np.int64) * E_PER + self.cand, -1)
            self._edge = e
        return e

    def with_edge_p(self, edge_p: np.ndarray) -> "NodeSet":
        return NodeSet(self.pre, self.cand, edge_p, self.edge_code, self.npre, self.names)

    def cols(self, idx) -> "NodeSet":
        """只保留给定的列（共用同一张边表）。"""
        idx = list(idx)
        return NodeSet(self.pre[:, idx], self.cand[:, idx], self.edge_p, self.edge_code, self.npre,
                       [self.names[i] for i in idx])


# ---------------------------------------------------------------------------
# 由状态键计算未见牌数
# ---------------------------------------------------------------------------

def key_fields(keys: np.ndarray) -> dict:
    k = np.asarray(keys, np.int64)
    n = len(k)
    f = dict(tag=(k >> RU.TAG_SHIFT) & 7, nd=(k >> RU.ND_SHIFT) & 15, actor=(k >> RU.ACTOR_SHIFT) & 3,
             ind=((k >> RU.IND_SHIFT) & 7) - 1)
    hand = np.zeros((n, 3), np.int64)
    own = np.zeros((n, 3), np.int64)
    for s in range(3):
        fs = (k >> (6 * s)) & 63
        for c in range(3):
            cnt = (fs >> (2 * c)) & 3
            hand[:, c] += cnt
            own[:, c] += np.where(f["actor"] == s, cnt, 0)
    disc = np.zeros((n, 3), np.int64)
    for i in range(8):
        kind = (k >> (RU.DISC_SHIFT + 2 * i)) & 3
        for c in range(3):
            disc[:, c] += (f["nd"] > i) & (kind == c)
    f.update(hand=hand, own=own, disc=disc)
    return f


def unseen_counts(keys: np.ndarray, mode: str = "true") -> np.ndarray:
    """(N,3) 每个牌种未见枚数。mode: true = 全部手牌/牌河/指示牌之外；
    opp_unseen = 只扣自己的手牌（把对手手牌当作未见）；no_ind = 不扣指示牌。"""
    f = key_fields(keys)
    onehot = np.stack([(f["ind"] == c) for c in range(3)], 1).astype(np.int64)
    if mode == "true":
        return 4 - f["hand"] - f["disc"] - onehot
    if mode == "opp_unseen":
        return 4 - f["own"] - f["disc"] - onehot
    if mode == "no_ind":
        return 4 - f["hand"] - f["disc"]
    raise ValueError(mode)


# ---------------------------------------------------------------------------
# 随机节点集合
# ---------------------------------------------------------------------------

def _deal_arrangements(n: int, fsorted):
    cnt: dict[int, int] = {}
    for perm in itertools.permutations(range(n)):
        arr = 0
        for s in range(n):
            arr |= int(fsorted[perm[s]]) << (RU.HAND_BITS * s)
        cnt[arr] = cnt.get(arr, 0) + 1
    return cnt


def random_nodes(en) -> NodeSet:
    """配牌、[指示牌]、各次摸牌的节点集合。"""
    cached = getattr(en, "_random_nodes", None)
    if cached is not None:
        return cached
    keys = en.pre_keys
    NP = len(keys)
    f = key_fields(keys)
    tag = f["tag"]
    u = 4 - f["hand"] - f["disc"] - np.stack([(f["ind"] == c) for c in range(3)], 1)
    edge_p = np.zeros((NP, E_PER))
    code = np.zeros((NP, E_PER), np.int64)
    is_draw = (tag == RU.TAG_DRAW) | (tag == RU.TAG_IND)
    U = np.maximum(u.sum(1), 1)
    edge_p[is_draw, :3] = np.where(u[is_draw] > 0, u[is_draw] / U[is_draw, None], 0.0)
    base = keys * 7919
    with np.errstate(over="ignore"):
        for c in range(6):
            code[:, c] = base + c
    # 配牌节点：候选 = 不同的座位分配
    comb_list, ci_list = [], []
    for p in np.nonzero(tag == RU.TAG_DEAL)[0]:
        fs = [(int(keys[p]) >> (RU.HAND_BITS * s)) & 63 for s in range(en.n)]
        cnt = _deal_arrangements(en.n, fs)
        for ci, (arr, m) in enumerate(sorted(cnt.items())):
            edge_p[p, ci] = m / math.factorial(en.n)
            with np.errstate(over="ignore"):
                code[p, ci] = base[p] + arr
            comb_list.append((int(p) << 18) | arr)
            ci_list.append(ci)
    comb = np.array(comb_list, np.int64)
    order = np.argsort(comb)
    comb_sorted, ci_sorted = comb[order], np.array(ci_list, np.int32)[order]
    pre, out = en.r_pre, en.r_out
    cand = out.astype(np.int32).copy()
    m0 = pre[:, 0] >= 0
    q = (pre[m0, 0].astype(np.int64) << 18) | out[m0, 0]
    pos = np.searchsorted(comb_sorted, q)
    assert np.all(comb_sorted[pos] == q)
    cand[m0, 0] = ci_sorted[pos]
    ns = NodeSet(pre, cand, edge_p.ravel(), code.ravel(), NP, en.slot_names())
    en._random_nodes = ns
    return ns


# ---------------------------------------------------------------------------
# 价值函数
# ---------------------------------------------------------------------------

def _scatter(ns: NodeSet, w: np.ndarray, x: np.ndarray):
    """按边累加 w·x 与 w（所有列），返回 (num, den)。"""
    edge = ns.edge
    num = np.zeros(ns.ne)
    den = np.zeros(ns.ne)
    for j in range(edge.shape[1]):
        m = edge[:, j] >= 0
        num += np.bincount(edge[m, j], weights=(w * x)[m], minlength=ns.ne)
        den += np.bincount(edge[m, j], weights=w[m], minlength=ns.ne)
    return num, den


def v_zero(ns: NodeSet) -> np.ndarray:
    return np.zeros(ns.ne)


def v_hash(ns: NodeSet, seed: int, seat: int, scale: float = 8.0) -> np.ndarray:
    return scale * (hash_uniform(ns.edge_code, seed, salt=seat + 1) - 0.5)


def v_exact(ns: NodeSet, w: np.ndarray, Ri: np.ndarray) -> np.ndarray:
    num, den = _scatter(ns, w, Ri)
    return np.divide(num, den, out=np.zeros(ns.ne), where=den > 0)


def v_noisy(ns: NodeSet, w, Ri, seed: int, seat: int, sigma: float = 1.0) -> np.ndarray:
    xi = (hash_uniform(ns.edge_code, seed, salt=seat + 101) - 0.5) * math.sqrt(12.0)
    return v_exact(ns, w, Ri) + sigma * xi


V_FAMILIES = ("zero", "random", "exact", "exact+noise")


def v_family(name: str, ns: NodeSet, w, Ri, seat: int, seed: int = 0) -> np.ndarray:
    if name == "zero":
        return v_zero(ns)
    if name == "random":
        return v_hash(ns, seed, seat)
    if name == "exact":
        return v_exact(ns, w, Ri)
    if name == "exact+noise":
        return v_noisy(ns, w, Ri, seed, seat)
    raise ValueError(name)


def corrections(ns: NodeSet, V: np.ndarray) -> np.ndarray:
    """T[l, j] = V(前状态, 实际结果) − Σ_c p(c) V(前状态, c)；没走到 = 0。"""
    m = (ns.edge_p * V).reshape(ns.npre, E_PER).sum(1)
    valid = ns.pre >= 0
    e = np.where(valid, ns.edge, 0)
    p = np.where(valid, ns.pre, 0)
    return np.where(valid, V[e] - m[p], 0.0)


# ---------------------------------------------------------------------------
# 精确统计量
# ---------------------------------------------------------------------------

def wsum(w: np.ndarray, x: np.ndarray, exact: bool = False) -> float:
    """权重和：默认用扩展精度（long double）逐项相乘再两两相加；exact=True 用 math.fsum 逐项精确求和。"""
    if exact:
        return math.fsum((w * x).tolist())
    return float((w.astype(np.longdouble) * x.astype(np.longdouble)).sum())


def wvar(w, x) -> float:
    m = wsum(w, x)
    return wsum(w, (x - m) ** 2)


def conditional_mean_max(ns: NodeSet, w: np.ndarray, T: np.ndarray):
    """每列、每个前状态上 T 的条件均值（按权重）的最大绝对值；返回 (最大值, 列名, 逐列最大值)。"""
    per_col = []
    for j in range(T.shape[1]):
        m = ns.pre[:, j] >= 0
        if not m.any():
            per_col.append(0.0)
            continue
        num = np.bincount(ns.pre[m, j], weights=(w * T[:, j])[m], minlength=ns.npre)
        den = np.bincount(ns.pre[m, j], weights=w[m], minlength=ns.npre)
        ok = den > 0
        per_col.append(float(np.abs(num[ok] / den[ok]).max()) if ok.any() else 0.0)
    j = int(np.argmax(per_col))
    return per_col[j], ns.names[j], per_col


def checks(en, ns: NodeSet, w: np.ndarray, T: np.ndarray, Ri: np.ndarray, Tstar: np.ndarray | None = None) -> dict:
    """(a)(b)(c)(d)(e)(f) 全部精确数值。T 是各列修正项 (L, C)。"""
    C = T.sum(1)
    corr = Ri - C
    out = {}
    out["E_actual"] = wsum(w, Ri)
    out["a_bias"] = abs(wsum(w, C, exact=True))          # |E[corrected] − E[actual]|
    out["b_max"], out["b_where"], out["b_cols"] = conditional_mean_max(ns, w, T)
    Tw = T * w[:, None]
    M = Tw.T @ T
    mean_T = Tw.sum(0)
    cov = M - np.outer(mean_T, mean_T)
    off = np.abs(cov - np.diag(np.diag(cov)))
    out["c_max"] = float(off.max()) if off.size else 0.0
    Ediag = np.array([wsum(w, T[:, j] ** 2) for j in range(T.shape[1])])   # 各节点修正项的二阶矩 E[T_j²]
    out["c_diag"] = Ediag
    out["var_actual"] = wvar(w, Ri)
    out["var_corrected"] = wvar(w, corr)
    out["d_ratio"] = out["var_corrected"] / out["var_actual"] if out["var_actual"] > 0 else float("nan")
    rhs = out["var_actual"] - 2.0 * sum(wsum(w, Ri * T[:, j]) for j in range(T.shape[1])) + float(Ediag.sum())
    out["e_diff"] = abs(out["var_corrected"] - rhs)
    if Tstar is not None:
        Cs = Tstar.sum(1)
        e_lstar2 = sum(wsum(w, Tstar[:, j] ** 2) for j in range(T.shape[1]))
        e_diff2 = sum(wsum(w, (T[:, j] - Tstar[:, j]) ** 2) for j in range(T.shape[1]))
        rhs3 = out["var_actual"] - e_lstar2 + e_diff2
        out["f_diff"] = abs(out["var_corrected"] - rhs3)
        out["f_lstar2"] = e_lstar2
    return out
