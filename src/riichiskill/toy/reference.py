"""玩具牌局的纯 Python 参照实现（与 engine.py 的 Numba 穷举器互相独立，用来逐叶核对）。

对一种洗牌结果，按「动作 0 的子树先于动作 1 的子树」的深度优先顺序，列出全部叶子：
    (得分元组, 随机节点列表[(前状态键, 结果)], 决策节点列表[(前状态键, 动作)])
"""
from __future__ import annotations

from . import rules as RU


def leaves_of_shuffle(tiles, n: int, K: int, dora: bool):
    tiles = [int(t) for t in tiles]
    hands = [[0, 0, 0] for _ in range(n)]
    for s in range(n):
        hands[s][tiles[2 * s]] += 1
        hands[s][tiles[2 * s + 1]] += 1
    pos = 2 * n
    ind = -1
    k0, arr = RU.deal_key(hands)
    rpath0 = [(k0, arr)]
    if dora:
        ind = tiles[pos]
        pos += 1
        rpath0.append((RU.state_key(RU.TAG_IND, hands, [], -1, 0), ind))
    out = []

    def rec(k, hands, disc, rpath, dpath):
        if k == K:
            out.append(((0.0,) * n, rpath, dpath))
            return
        seat = k % n
        t = tiles[pos + k]
        rp = rpath + [(RU.state_key(RU.TAG_DRAW, hands, disc, ind, seat), t)]
        h = [list(x) for x in hands]
        h[seat][t] += 1
        v = RU.hand_value(h[seat], ind)
        if v is not None:
            out.append((tuple(v if s == seat else -v / (n - 1) for s in range(n)), rp, dpath))
            return
        dk = RU.state_key(RU.TAG_DISC, h, disc, ind, seat)
        pair = [c for c in range(3) if h[seat][c] == 2][0]
        single = [c for c in range(3) if h[seat][c] == 1][0]
        for a, d in ((0, single), (1, pair)):
            h2 = [list(x) for x in h]
            h2[seat][d] -= 1
            disc2 = disc + [d]

            def chain(off, dp):
                if off == n:
                    rec(k + 1, h2, disc2, rp, dp)
                    return
                q = (seat + off) % n
                h3 = [list(x) for x in h2]
                h3[q][d] += 1
                v = RU.hand_value(h3[q], ind)
                if v is None:
                    chain(off + 1, dp)
                    return
                rk = RU.state_key(RU.TAG_RON, h2, disc2, ind, q)
                chain(off + 1, dp + [(rk, 0)])
                R = [0.0] * n
                R[q] = v
                R[seat] = -v
                out.append((tuple(R), rp, dp + [(rk, 1)]))

            chain(1, dpath + [(dk, a)])

    rec(0, hands, [], rpath0, [])
    return out
