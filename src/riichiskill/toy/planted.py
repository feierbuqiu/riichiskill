"""植入错误：把修正估计量故意做错，用精确穷举量化每种错误的偏差，并看哪项核对能抓到。

每个函数返回 (corr, parts)：corr = 各叶子上的「修正后得分」(L,)，
parts = [(NodeSet, T)]，即该估计量用到的各组节点及其修正项，供 (b)(c) 核对使用。
估计量统一写成 corr = R_i − Σ 各组 T 之和（符号翻转错误例外）。
"""
from __future__ import annotations

import math

import numpy as np

from . import estimator as ES
from . import rules as RU
from .estimator import E_PER, NodeSet
from .policies import Profile

TIMELINE_TAG = 6   # 「晚放」指示牌节点的标签


def _V(family, ns, w, Ri, seat, seed):
    return ES.v_family(family, ns, w, Ri, seat, seed)


def correct(en, w, Ri, family, seat, seed):
    """正确的修正估计量。"""
    ns = ES.random_nodes(en)
    T = ES.corrections(ns, _V(family, ns, w, Ri, seat, seed))
    return Ri - T.sum(1), [(ns, T)]


def sign_flipped(en, w, Ri, family, seat, seed):
    ns = ES.random_nodes(en)
    T = ES.corrections(ns, _V(family, ns, w, Ri, seat, seed))
    return Ri + T.sum(1), [(ns, -T)]


def peek_next_wall_tile(en, w, Ri, family, seat, seed, A: float = 2.0):
    """V 偷看牌山里「下一枚」：V'(前状态, c, W) = V(前状态, c) + A·[W == c]，W = 紧接着这枚牌之后的牌山牌种。
    对反事实候选 c' 也用同一个 W 去算（V 只能这样用到它偷看的信息）。"""
    ns = ES.random_nodes(en)
    T = ES.corrections(ns, _V(family, ns, w, Ri, seat, seed)).copy()
    j0 = 1 + int(en.dora)
    cols = ([1] if en.dora else []) + list(range(j0, j0 + en.K))
    for j in cols:
        pos = (2 * en.n if (en.dora and j == 1) else 2 * en.n + int(en.dora) + (j - j0)) + 1
        if pos >= 12:
            continue
        reached = ns.pre[:, j] >= 0
        W = en.shuffles[en.leaf_shuffle, pos].astype(np.int64)
        pW = ns.edge_p[np.where(reached, ns.pre[:, j], 0).astype(np.int64) * E_PER + W]
        T[:, j] += np.where(reached, A * ((W == ns.cand[:, j]) - pW), 0.0)
    return Ri - T.sum(1), [(ns, T)]


def wrong_unseen(en, w, Ri, family, seat, seed, mode: str):
    """摸牌节点的未见牌数算错。mode：
       omit_kind0   —— 牌种 0 少数了一枚；
       opp_unseen   —— 只扣自己的手牌，把对手手牌当作未见。"""
    ns = ES.random_nodes(en)
    V = _V(family, ns, w, Ri, seat, seed)
    keys = en.pre_keys
    tag = (keys >> RU.TAG_SHIFT) & 7
    u = ES.unseen_counts(keys, "true")
    if mode == "omit_kind0":
        u2 = u.copy()
        u2[:, 0] = np.maximum(u2[:, 0] - 1, 0)
    elif mode == "opp_unseen":
        u2 = ES.unseen_counts(keys, "opp_unseen")
    else:
        raise ValueError(mode)
    p2 = ns.edge_p.reshape(ns.npre, E_PER).copy()
    dm = tag == RU.TAG_DRAW
    p2[dm, :3] = u2[dm] / np.maximum(u2[dm].sum(1), 1)[:, None]
    ns2 = ns.with_edge_p(p2.ravel())
    T = ES.corrections(ns2, V)
    return Ri - T.sum(1), [(ns2, T)]


def decision_nodes(en, focal: int, assumed: Profile) -> NodeSet:
    """别人（非 focal 座位）的决策节点：候选 = 动作 0/1，概率 = 假定的策略。"""
    NS = en.NS
    F = getattr(en, "_feat", None)
    if F is None:
        from .policies import Feat
        F = Feat(en.dstate_keys)
        en._feat = F
    actor = np.append(F.actor, -1)
    opp = (actor != focal) & (actor >= 0)
    p1 = assumed.p1_states(en)
    edge_p = np.zeros((NS + 1, E_PER))
    edge_p[:, 1] = np.where(opp, p1, 0.0)
    edge_p[:, 0] = np.where(opp, 1.0 - p1, 0.0)
    code = np.zeros((NS + 1, E_PER), np.int64)
    keys = np.append(en.dstate_keys, 0)
    for a in range(E_PER):
        code[:, a] = keys * 7919 + a
    sid = en.dstate_id
    pre = np.where(opp[sid], sid, -1).astype(np.int32)
    names = [f"决策{i + 1}" for i in range(sid.shape[1])]
    return NodeSet(pre, en.dact.astype(np.int32), edge_p.ravel(), code.ravel(), NS + 1, names)


def correct_opponent_decisions(en, w, Ri, family, seat, seed, assumed: Profile):
    """在随机节点修正之外，再对别人的决策节点按「假定的策略」做同样的修正。
    假定策略 = 真实策略时无偏；不同时有偏。"""
    ns = ES.random_nodes(en)
    T = ES.corrections(ns, _V(family, ns, w, Ri, seat, seed))
    nd = decision_nodes(en, seat, assumed)
    Td = ES.corrections(nd, _V(family, nd, w, Ri, seat, seed + 1))
    return Ri - T.sum(1) - Td.sum(1), [(ns, T), (nd, Td)]


# ---------------------------------------------------------------------------
# 指示牌的时间线：真实 / 提前 / 推后
# ---------------------------------------------------------------------------

def _draw_slot(en, d: int) -> int:
    return 1 + int(en.dora) + d


def late_indicator_nodes(en, ns_rand: NodeSet, d: int) -> NodeSet:
    """把指示牌节点推后到「第 d+1 次摸牌之前」：前状态 = 那一刻的手牌 + 牌河（不含指示牌），
    候选的概率 = 未见枚数之比（未见里含指示牌本身）。"""
    j = _draw_slot(en, d)
    pid = ns_rand.pre[:, j]
    reached = pid >= 0
    keys = en.pre_keys[np.where(reached, pid, 0)]
    keys2 = (keys & ~((7 << RU.IND_SHIFT) | (7 << RU.TAG_SHIFT))) | (TIMELINE_TAG << RU.TAG_SHIFT)
    uniq, inv = np.unique(keys2[reached], return_inverse=True)
    pre = np.full(en.L, -1, np.int32)
    pre[reached] = inv.astype(np.int32)
    u = ES.unseen_counts(uniq, "no_ind")
    edge_p = np.zeros((len(uniq), E_PER))
    edge_p[:, :3] = u / np.maximum(u.sum(1), 1)[:, None]
    code = np.zeros((len(uniq), E_PER), np.int64)
    for c in range(E_PER):
        code[:, c] = uniq * 7919 + c
    cand = en.ind_of_leaf().astype(np.int32)[:, None]
    return NodeSet(pre[:, None], cand, edge_p.ravel(), code.ravel(), len(uniq), [f"指示牌(推后到摸牌{d + 1}前)"])


def early_nodes(en, ns_rand: NodeSet):
    """把指示牌节点提前到配牌之前（前状态为空，三个牌种各 1/3）；此时配牌节点的前状态里已含指示牌。"""
    L = en.L
    ind = en.ind_of_leaf().astype(np.int32)
    pre = np.zeros((L, 1), np.int32)
    edge_p = np.zeros((1, E_PER))
    edge_p[0, :3] = 1.0 / 3.0
    code = (np.arange(E_PER, dtype=np.int64) * 7919 + 99)[None, :]
    ns_ind = NodeSet(pre, ind[:, None], edge_p.ravel(), code.ravel(), 1, ["指示牌(提前到配牌前)"])
    # 配牌节点：前状态 = 排序后的手牌 + 指示牌
    k0 = en.pre_keys[ns_rand.pre[:, 0]] | ((ind.astype(np.int64) + 1) << RU.IND_SHIFT)
    uniq, inv = np.unique(k0, return_inverse=True)
    NP = len(uniq)
    edge_p2 = np.zeros((NP, E_PER))
    code2 = np.zeros((NP, E_PER), np.int64)
    comb_list, ci_list = [], []
    for p in range(NP):
        fs = [(int(uniq[p]) >> (RU.HAND_BITS * s)) & 63 for s in range(en.n)]
        cnt = ES._deal_arrangements(en.n, fs)
        for ci, (arr, m) in enumerate(sorted(cnt.items())):
            edge_p2[p, ci] = m / math.factorial(en.n)
            code2[p, ci] = uniq[p] * 7919 + arr
            comb_list.append((p << 18) | arr)
            ci_list.append(ci)
    comb = np.array(comb_list, np.int64)
    order = np.argsort(comb)
    comb, cis = comb[order], np.array(ci_list, np.int32)[order]
    q = (inv.astype(np.int64) << 18) | en.r_out[:, 0]
    pos = np.searchsorted(comb, q)
    assert np.all(comb[pos] == q)
    ns_deal = NodeSet(inv.astype(np.int32)[:, None], cis[pos][:, None], edge_p2.ravel(), code2.ravel(), NP,
                      ["配牌(前状态含指示牌)"])
    return ns_ind, ns_deal


def timeline_estimator(en, w, Ri, family, seat, seed, placement):
    """placement：'true'（指示牌在配牌之后、第一次摸牌之前，与实际一致）、'early'、('late', d)。"""
    ns = ES.random_nodes(en)
    j0 = _draw_slot(en, 0)
    draw_cols = list(range(j0, j0 + en.K))
    parts = []
    if placement == "true":
        parts = [ns]
    elif placement == "early":
        ns_ind, ns_deal = early_nodes(en, ns)
        parts = [ns_ind, ns_deal, ns.cols(draw_cols)]
    elif isinstance(placement, tuple) and placement[0] == "late":
        parts = [ns.cols([0] + draw_cols), late_indicator_nodes(en, ns, placement[1])]
    else:
        raise ValueError(placement)
    out, Ts = Ri.copy(), []
    for p in parts:
        T = ES.corrections(p, _V(family, p, w, Ri, seat, seed))
        out = out - T.sum(1)
        Ts.append((p, T))
    return out, Ts


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------

def summarize(w, Ri, corr, parts) -> dict:
    """偏差、(b)、(c)、方差比。"""
    bias = abs(ES.wsum(w, corr - Ri, exact=True))
    bmax = max(ES.conditional_mean_max(ns, w, T)[0] for ns, T in parts)
    Tall = np.hstack([T for _, T in parts])
    Tw = Tall * w[:, None]
    M = Tw.T @ Tall
    m = Tw.sum(0)
    cov = M - np.outer(m, m)
    off = np.abs(cov - np.diag(np.diag(cov)))
    return dict(bias=bias, b_max=bmax, c_max=float(off.max()) if off.size else 0.0,
                var_ratio=ES.wvar(w, corr) / ES.wvar(w, Ri))
