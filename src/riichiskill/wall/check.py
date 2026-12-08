"""重建牌山与牌谱 XML 的逐项核对（Numba），以及一批对局的“扫描 → 重建 → 核对”总入口。

核对的项目（每一局一个不符位掩码 KI_ERR；全部为 0 才算这一局相符）：
    E_DICE      骰子：牌谱 INIT 的 seed[3]、seed[4] 与 rnd[135] % 6、rnd[136] % 6
    E_HAND_SET  某家配牌与重建的 13 个位置上的牌不是同一个集合
    E_HAND_ORD  集合相同但顺序不同（牌谱 hai 属性的顺序应当等于发牌顺序）
    E_DORA0     开局宝牌指示牌 seed[5]
    E_DRAW      普通摸牌：第 j 次应当是 w[83 − j]
    E_RIN       岭上牌：第 j 次应当是该版本的岭上牌位置
    E_KANDORA   DORA 标签：第 j 个应当是第 j+1 枚宝牌指示牌的位置
    E_AGDORA    和了标签里的 doraHai：第 j 枚应当是第 j 枚宝牌指示牌的位置
    E_URA       和了标签里的 doraHaiUra：第 j 枚应当是第 j 枚里宝指示牌的位置（且枚数等于宝牌指示牌数）
    E_BADTILE   牌谱里有不在 0..135 的实物编号
同时累计“观察到的牌实际落在牌山的哪个位置”的直方图，用来在不预设位置的情况下查明各项位置。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import kernels as K
from .layout import DEAL_POS, FMT_B64, LAY_DORA, LAY_RIN, LAY_URA
from .scan import (KI_AG, KI_DICE0, KI_DICE1, KI_DORA0, KI_DR_HI, KI_DR_LO, KI_ERR, KI_NAGARI, KI_NBADDRAW, KI_NDTAG,
                   KI_OYA, NKI, AG_NDORA, AG_NURA, AG_W, MAX_D_PER_GAME, MAX_K_PER_GAME, scan_game)

E_DICE = 1
E_HAND_SET = 2
E_HAND_ORD = 4
E_DORA0 = 8
E_DRAW = 16
E_RIN = 32
E_KANDORA = 64
E_AGDORA = 128
E_URA = 256
E_BADTILE = 512
ERR_NAMES = ["dice", "hand_set", "hand_order", "dora0", "draw", "rinshan", "kan_dora", "agari_dora", "ura", "bad_tile"]

# 直方图：hist[kind, j, 位置]
H_RIN, H_DORA, H_URA, H_AGDORA = 0, 1, 2, 3
HIST_SHAPE = (4, 5, 136)
HIST_DRAW_N = 273            # 普通摸牌的位置相对 (83 − j) 的偏移，−136..136

# 对局统计列（gstat）
GS_K_LO = 0
GS_K_HI = 1
GS_GO = 2
GS_FLAGS = 3
GS_NBAD = 4
GS_LEN = 5


@njit(cache=True)
def verify_game(kinfo, kr0, kr1, hand, dtag, ag_dora, ag_ura, dr, walls, dice, fmt, lay_rin, lay_dora, lay_ura,
                deal_pos, hist, hist_draw, err_counts, inv):
    nbad = 0
    for kr in range(kr0, kr1):
        w = walls[kr]
        for i in range(136):
            inv[w[i]] = i
        err = 0
        oya = kinfo[kr, KI_OYA]
        if oya < 0 or oya > 3:
            oya = 0
        if dice[kr, 0] != kinfo[kr, KI_DICE0] or dice[kr, 1] != kinfo[kr, KI_DICE1]:
            err |= E_DICE
        # 配牌
        for sset in range(4):
            b = (sset - oya) % 4
            orddiff = False
            setdiff = False
            for i in range(13):
                t = hand[kr, sset, i]
                if t < 0 or t > 135:
                    setdiff = True
                    err |= E_BADTILE
                elif t != w[deal_pos[b, i]]:
                    orddiff = True
            if orddiff and not setdiff:
                for i in range(13):
                    pp = inv[hand[kr, sset, i]]
                    found = False
                    for j in range(13):
                        if deal_pos[b, j] == pp:
                            found = True
                    if not found:
                        setdiff = True
            if setdiff:
                err |= E_HAND_SET
            elif orddiff:
                err |= E_HAND_ORD
        # 开局宝牌指示牌
        d0 = kinfo[kr, KI_DORA0]
        if d0 < 0 or d0 > 135:
            err |= E_BADTILE
        else:
            hist[H_DORA, 0, inv[d0]] += 1
            if d0 != w[lay_dora[fmt, 0]]:
                err |= E_DORA0
        # 摸牌
        jn = 0
        jr = 0
        nbd = 0
        for d in range(kinfo[kr, KI_DR_LO], kinfo[kr, KI_DR_HI]):
            tile = dr[d, 1]
            if tile < 0 or tile > 135:
                err |= E_BADTILE
                continue
            pp = inv[tile]
            if dr[d, 2] == 0:
                expct = 83 - jn
                hist_draw[pp - expct + 136] += 1
                if jn >= 70 or pp != expct:
                    err |= E_DRAW
                    nbd += 1
                jn += 1
            else:
                if jr < 4:
                    hist[H_RIN, jr, pp] += 1
                    if tile != w[lay_rin[fmt, jr]]:
                        err |= E_RIN
                else:
                    err |= E_RIN
                jr += 1
        kinfo[kr, KI_NBADDRAW] = nbd
        # 杠宝牌
        for j in range(min(kinfo[kr, KI_NDTAG], 4)):
            tile = dtag[kr, j]
            if tile < 0 or tile > 135:
                err |= E_BADTILE
                continue
            hist[H_DORA, j + 1, inv[tile]] += 1
            if tile != w[lay_dora[fmt, j + 1]]:
                err |= E_KANDORA
        if kinfo[kr, KI_NDTAG] > 4:
            err |= E_KANDORA
        # 和了
        for a in range(min(kinfo[kr, KI_NAGARI], 2)):
            nd = kinfo[kr, KI_AG + a * AG_W + AG_NDORA]
            nu = kinfo[kr, KI_AG + a * AG_W + AG_NURA]
            for j in range(min(nd, 5)):
                tile = ag_dora[kr, a, j]
                if tile < 0 or tile > 135:
                    err |= E_BADTILE
                    continue
                hist[H_AGDORA, j, inv[tile]] += 1
                if tile != w[lay_dora[fmt, j]]:
                    err |= E_AGDORA
            for j in range(min(nu, 5)):
                tile = ag_ura[kr, a, j]
                if tile < 0 or tile > 135:
                    err |= E_BADTILE
                    continue
                hist[H_URA, j, inv[tile]] += 1
                if tile != w[lay_ura[fmt, j]]:
                    err |= E_URA
            if nu > 0 and nu != nd:
                err |= E_URA
        kinfo[kr, KI_ERR] = err
        if err != 0:
            nbad += 1
            for bit in range(10):
                if err & (1 << bit):
                    err_counts[bit] += 1
    return nbad


@njit(cache=True)
def process_batch(buf, offs, fmts, keys, nkeys, n_games, kinfo, hand, dtag, ag_dora, ag_ura, dr, walls, dice,
                  gstat, hist, hist_draw, err_counts, mt, pos, src, rnd, w80, h8, lay_rin, lay_dora, lay_ura,
                  deal_pos):
    """逐个对局：扫描 XML → 用种子重建牌山 → 核对。局行与摸牌在批内数组里顺次排下去。
    容量不够时提前返回已处理的对局数（调用者把其余对局放进下一批）。返回 (已处理对局数, 局行总数, 摸牌总数)。"""
    cap_k = kinfo.shape[0]
    cap_d = dr.shape[0]
    tmp6 = np.zeros(6, np.int32)
    inv = np.zeros(136, np.int64)
    kr = 0
    dn = 0
    done = 0
    for g in range(n_games):
        if kr + MAX_K_PER_GAME + 1 > cap_k or dn + MAX_D_PER_GAME + 1 > cap_d:
            break
        kr1, dn1, go, gfl = scan_game(buf, offs[g], offs[g + 1], g, kinfo, kr, hand, dtag, ag_dora, ag_ura, dr, dn,
                                      tmp6)
        gstat[g, GS_K_LO] = kr
        gstat[g, GS_K_HI] = kr1
        gstat[g, GS_GO] = go
        gstat[g, GS_FLAGS] = gfl
        nk = kr1 - kr
        nbad = 0
        if nk > 0:
            K.rebuild_walls_kernel(keys[g], nkeys[g], nk, walls[kr:kr1], dice[kr:kr1], mt, pos, src, rnd, w80, h8)
            nbad = verify_game(kinfo, kr, kr1, hand, dtag, ag_dora, ag_ura, dr, walls, dice, fmts[g], lay_rin,
                               lay_dora, lay_ura, deal_pos, hist, hist_draw, err_counts, inv)
        gstat[g, GS_NBAD] = nbad
        kr = kr1
        dn = dn1
        done += 1
    return done, kr, dn


@njit(cache=True)
def scan_batch(buf, offs, n_games, kinfo, hand, dtag, ag_dora, ag_ura, dr, gstat):
    """只扫描不重建（与重放缓存互验、测试用）。返回 (已处理对局数, 局行总数, 摸牌总数)。"""
    cap_k = kinfo.shape[0]
    cap_d = dr.shape[0]
    tmp6 = np.zeros(6, np.int32)
    kr = 0
    dn = 0
    done = 0
    for g in range(n_games):
        if kr + MAX_K_PER_GAME + 1 > cap_k or dn + MAX_D_PER_GAME + 1 > cap_d:
            break
        kr1, dn1, go, gfl = scan_game(buf, offs[g], offs[g + 1], g, kinfo, kr, hand, dtag, ag_dora, ag_ura, dr, dn,
                                      tmp6)
        gstat[g, GS_K_LO] = kr
        gstat[g, GS_K_HI] = kr1
        gstat[g, GS_GO] = go
        gstat[g, GS_FLAGS] = gfl
        kr = kr1
        dn = dn1
        done += 1
    return done, kr, dn


class BatchBuffers:
    """process_batch 用的全部数组。一个进程建一份，反复使用。"""

    def __init__(self, max_games: int = 512, cap_k: int = 8192, cap_d: int = 500_000, buf_bytes: int = 64 << 20):
        self.max_games = max_games
        self.cap_k = cap_k
        self.cap_d = cap_d
        self.buf = np.zeros(buf_bytes, np.uint8)
        self.offs = np.zeros(max_games + 1, np.int64)
        self.fmts = np.zeros(max_games, np.int8)
        self.keys = np.zeros((max_games, 624), np.uint32)
        self.nkeys = np.zeros(max_games, np.int32)
        self.kinfo = np.zeros((cap_k, NKI), np.int32)
        self.hand = np.zeros((cap_k, 4, 13), np.int16)
        self.dtag = np.zeros((cap_k, 4), np.int16)
        self.ag_dora = np.zeros((cap_k, 2, 5), np.int16)
        self.ag_ura = np.zeros((cap_k, 2, 5), np.int16)
        self.dr = np.zeros((cap_d, 3), np.int16)
        self.walls = np.zeros((cap_k, 136), np.uint8)
        self.dice = np.zeros((cap_k, 2), np.uint8)
        self.gstat = np.zeros((max_games, GS_LEN), np.int32)
        self.hist = np.zeros(HIST_SHAPE, np.int64)
        self.hist_draw = np.zeros(HIST_DRAW_N, np.int64)
        self.err_counts = np.zeros(16, np.int64)
        self.sc = K.Scratch()

    def load(self, xmls, seeds=None):
        """把若干对局的 XML（bytes）装进缓冲；seeds 是 [(格式, 密钥数组)]，只扫描时可以不给。返回对局数。"""
        off = 0
        for i, x in enumerate(xmls):
            self.offs[i] = off
            self.buf[off:off + len(x)] = np.frombuffer(x, np.uint8)
            off += len(x)
            if seeds is not None:
                fmt, key = seeds[i]
                self.fmts[i] = fmt
                self.nkeys[i] = key.shape[0]
                self.keys[i, :key.shape[0]] = key
        self.offs[len(xmls)] = off
        return len(xmls)

    def scan(self, n_games: int):
        return scan_batch(self.buf, self.offs, n_games, self.kinfo, self.hand, self.dtag, self.ag_dora, self.ag_ura,
                          self.dr, self.gstat)

    def run(self, n_games: int):
        return process_batch(self.buf, self.offs, self.fmts, self.keys, self.nkeys, n_games, self.kinfo, self.hand,
                             self.dtag, self.ag_dora, self.ag_ura, self.dr, self.walls, self.dice, self.gstat,
                             self.hist, self.hist_draw, self.err_counts, self.sc.mt, self.sc.pos, self.sc.src,
                             self.sc.rnd, self.sc.w80, self.sc.h8, LAY_RIN, LAY_DORA, LAY_URA, DEAL_POS)
