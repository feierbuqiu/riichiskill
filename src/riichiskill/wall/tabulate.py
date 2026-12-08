"""整山检验用的 Numba 汇总内核，和把它们串起来的 WallTables（逐块累加、可合并、可存盘）。

约定：walls 是 (m, 136) uint8，元素是实物编号；牌种 type34 = 编号 // 4；赤五是编号 16、52、88（type37 = 34、35、36）；
花色类：万 0、筒 1、索 2、字牌 3（类的大小 36、36、36、28）。

WallTables 里的表（每个表都是计数，可以逐年相加）：
    n            局数
    pos_tile     位置 × 实物编号（136 × 136）
    pair_type    位置对 (i < j) 上两枚牌同牌种的局数（136 × 136，只用上三角）
    pair_suit    位置对 (i < j) 上两枚牌同花色类的局数
    hand_suit    四家配牌（按块 b = (座位 − 亲家) mod 4）的花色构成 [b, 万, 筒, 索]（字牌 = 13 − 其余）
    hand_distinct 四家配牌的不同牌种数 [b, 种数]
    sh_block     四家配牌的向听数（下标 = 向听数 + 1）：按块
    sh_seat      同上，按绝对座位 (亲家座位 + b) mod 4
    s1, s2       置换零假设要用的 Σ c_v、Σ c_v c_w（c_v = 这一局四手牌里向听数为 v 的个数）
    dice         骰子 (d0, d1) 的联合计数
    consec       相邻小局两副牌山的逐位置重合：行 = (同一对局的间隔 1、2、3，相邻对局的间隔 1)，
                 列 = (配对数, Σ 同编号位置数, Σ 其平方, Σ 同牌种位置数, Σ 其平方)
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .layout import DEAL_POS

RED_IDS = (16, 52, 88)
N_SH = 8                      # 向听数下标 = 向听数 + 1，0..7
CONSEC_ROWS = (("same_game", 1), ("same_game", 2), ("same_game", 3), ("cross_game", 1))


@njit(cache=True)
def pos_tile_counts(walls, cnt):
    """cnt[位置, 实物编号] += 1。"""
    for r in range(walls.shape[0]):
        for p in range(136):
            cnt[p, walls[r, p]] += 1


@njit(cache=True)
def same_type_pairs(walls, pair_cnt):
    """每个牌种的 4 枚牌占 4 个位置，6 个位置对 (i<j) 各记一次：pair_cnt[i, j] += 1。"""
    pos = np.zeros(4, np.int64)
    inv = np.zeros(136, np.int64)
    for r in range(walls.shape[0]):
        for p in range(136):
            inv[walls[r, p]] = p
        for c in range(34):
            for k in range(4):
                pos[k] = inv[4 * c + k]
            for a in range(4):
                for b in range(a + 1, 4):
                    i = pos[a]
                    j = pos[b]
                    if i > j:
                        i, j = j, i
                    pair_cnt[i, j] += 1


@njit(cache=True)
def same_suit_pairs(walls, pair_cnt):
    """pair_cnt[i, j] += 1（i < j）：位置 i 与 j 的牌同一花色类（万、筒、索、字牌各为一类）。"""
    pos = np.zeros((4, 136), np.int64)
    n = np.zeros(4, np.int64)
    for r in range(walls.shape[0]):
        for k in range(4):
            n[k] = 0
        for p in range(136):
            t = walls[r, p] // 4
            k = t // 9 if t < 27 else 3
            pos[k, n[k]] = p
            n[k] += 1
        for k in range(4):
            for a in range(n[k]):
                i = pos[k, a]
                for b in range(a + 1, n[k]):
                    pair_cnt[i, pos[k, b]] += 1


@njit(cache=True)
def hands_counts(walls, deal_pos, out):
    """四家配牌（按块 b = (座位 − 亲家) mod 4 排列）的 34 种计数：out[r*4 + b, 牌种]。"""
    for r in range(walls.shape[0]):
        for b in range(4):
            row = r * 4 + b
            for t in range(34):
                out[row, t] = 0
            for i in range(13):
                out[row, walls[r, deal_pos[b, i]] // 4] += 1


@njit(cache=True)
def shanten_tabs(sh, oya, tab_block, tab_seat, s1, s2):
    """sh：(m, 4) 每局四个块的向听数下标（向听数 + 1，0..7）；oya：(m,)。
    tab_block[b, v]：按块计数；tab_seat[s, v]：按绝对座位计数；
    s1[v] = Σ_局 c_v；s2[v, w] = Σ_局 c_v · c_w，其中 c_v 是这一局四个手牌里向听数下标为 v 的个数（置换零假设用）。"""
    c = np.zeros(N_SH, np.int64)
    for r in range(sh.shape[0]):
        for v in range(N_SH):
            c[v] = 0
        for b in range(4):
            v = sh[r, b]
            tab_block[b, v] += 1
            tab_seat[(oya[r] + b) % 4, v] += 1
            c[v] += 1
        for v in range(N_SH):
            s1[v] += c[v]
            for w in range(N_SH):
                s2[v, w] += c[v] * c[w]


@njit(cache=True)
def consec_stats(walls, game, nmain, lag, cross, out):
    """相邻小局配对 (r, r+lag)，r 取 0..nmain-1（walls 多出来的行只作配对的后一个）。
    cross = 0：只算同一对局内的配对；cross = 1：只算分属两个对局的配对。
    out[0] 配对数；out[1], out[2]：同实物编号的位置数 m_id 的和与平方和；out[3], out[4]：同牌种位置数的和与平方和。"""
    for r in range(nmain):
        if r + lag >= walls.shape[0]:
            break
        same = game[r] == game[r + lag]
        if (cross == 0) != same:
            continue
        mi = 0
        mt = 0
        for p in range(136):
            a = walls[r, p]
            b = walls[r + lag, p]
            if a == b:
                mi += 1
            if (a >> 2) == (b >> 2):
                mt += 1
        out[0] += 1
        out[1] += mi
        out[2] += mi * mi
        out[3] += mt
        out[4] += mt * mt


@njit(cache=True)
def random_walls(m, seed, out):
    """独立参照：用 Numba 的 np.random 产生 m 个均匀随机牌山（低位到高位 Fisher–Yates）。"""
    np.random.seed(seed)
    for r in range(m):
        for i in range(136):
            out[r, i] = i
        for i in range(135):
            j = i + np.random.randint(0, 136 - i)
            t = out[r, i]
            out[r, i] = out[r, j]
            out[r, j] = t


@njit(cache=True)
def naive_walls(m, seed, out):
    """阴性对照：错误的洗牌（每个位置 i 与任意位置 j ∈ [0, 136) 交换），已知有偏。"""
    np.random.seed(seed)
    for r in range(m):
        for i in range(136):
            out[r, i] = i
        for i in range(136):
            j = np.random.randint(0, 136)
            t = out[r, i]
            out[r, i] = out[r, j]
            out[r, j] = t


def hand_shanten(walls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(m, 4) 每局四个块的向听数（int8），以及 (4m, 34) 的牌种计数。"""
    from riichiskill.hand import shanten_many

    m = walls.shape[0]
    counts = np.zeros((m * 4, 34), np.uint8)
    hands_counts(walls, DEAL_POS.astype(np.int64), counts)
    sh = shanten_many(counts, 0)
    return sh.reshape(m, 4), counts


class WallTables:
    """逐块累加的整山检验计数表。"""

    ARRAYS = ("pos_tile", "pair_type", "pair_suit", "hand_suit", "hand_distinct", "sh_block", "sh_seat", "s1", "s2",
              "dice", "consec")

    def __init__(self):
        self.n = 0
        self.pos_tile = np.zeros((136, 136), np.int64)
        self.pair_type = np.zeros((136, 136), np.int64)
        self.pair_suit = np.zeros((136, 136), np.int64)
        self.hand_suit = np.zeros((4, 14, 14, 14), np.int64)
        self.hand_distinct = np.zeros((4, 14), np.int64)
        self.sh_block = np.zeros((4, N_SH), np.int64)
        self.sh_seat = np.zeros((4, N_SH), np.int64)
        self.s1 = np.zeros(N_SH, np.int64)
        self.s2 = np.zeros((N_SH, N_SH), np.int64)
        self.dice = np.zeros((6, 6), np.int64)
        self.consec = np.zeros((len(CONSEC_ROWS), 5), np.int64)

    def add(self, walls, oya, dice0, dice1, game, ext_walls=None, ext_game=None):
        """walls：(m, 136) uint8；oya、dice0、dice1、game：长度 m。
        ext_walls / ext_game：从本块第一行开始、多出几行（至少 3 行，用于跨块的相邻小局配对）；缺省时只在块内配对。"""
        walls = np.ascontiguousarray(walls, dtype=np.uint8)
        m = walls.shape[0]
        if m == 0:
            return
        oya = np.asarray(oya, np.int64)
        self.n += m
        pos_tile_counts(walls, self.pos_tile)
        same_type_pairs(walls, self.pair_type)
        same_suit_pairs(walls, self.pair_suit)
        sh, counts = hand_shanten(walls)
        shi = np.clip(sh.astype(np.int64) + 1, 0, N_SH - 1)
        shanten_tabs(shi, oya, self.sh_block, self.sh_seat, self.s1, self.s2)
        b = np.tile(np.arange(4, dtype=np.int64), m)
        c64 = counts.astype(np.int64)
        man = c64[:, 0:9].sum(1)
        pin = c64[:, 9:18].sum(1)
        sou = c64[:, 18:27].sum(1)
        key = ((b * 14 + man) * 14 + pin) * 14 + sou
        self.hand_suit += np.bincount(key, minlength=4 * 14 ** 3).reshape(4, 14, 14, 14)
        dk = b * 14 + (counts > 0).sum(1)
        self.hand_distinct += np.bincount(dk, minlength=4 * 14).reshape(4, 14)
        dk2 = np.asarray(dice0, np.int64) * 6 + np.asarray(dice1, np.int64)
        self.dice += np.bincount(dk2, minlength=36).reshape(6, 6)
        ew = walls if ext_walls is None else np.ascontiguousarray(ext_walls, dtype=np.uint8)
        eg = np.asarray(game, np.int64) if ext_game is None else np.asarray(ext_game, np.int64)
        for i, (kind, lag) in enumerate(CONSEC_ROWS):
            consec_stats(ew, eg, m, lag, 0 if kind == "same_game" else 1, self.consec[i])

    def merge(self, other: "WallTables"):
        self.n += other.n
        for k in self.ARRAYS:
            getattr(self, k).__iadd__(getattr(other, k))

    def save(self, path: str):
        np.savez(path, n=np.int64(self.n), **{k: getattr(self, k) for k in self.ARRAYS})

    @classmethod
    def load(cls, path: str) -> "WallTables":
        t = cls()
        with np.load(path) as z:
            t.n = int(z["n"])
            for k in cls.ARRAYS:
                getattr(t, k)[...] = z[k]
        return t
