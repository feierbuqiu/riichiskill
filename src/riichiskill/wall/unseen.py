"""「未见牌」位置检验（里宝指示牌小异常用）：只用重建的牌山和牌谱里的摸牌次数，不经过 CORE-1 的重放引擎。

对每一局，终局时已经被看见的位置：
    配牌 52 个位置（位置 84..135）、普通摸牌 ndraw 个（位置 83 − j）、岭上牌 nrin 个（该版本的岭上牌位置）、已翻开的宝牌指示牌
    m_rev 个（该版本的宝牌指示牌位置）。
其余 U = 136 − 52 − ndraw − nrin − m_rev 个位置里的牌没有被看见（活牌山尾部、没用到的岭上牌、没翻开的宝牌/里宝指示牌位置）。
零假设 H0 下，在「已看见的位置及其内容」给定时，未见位置上的牌是未见多重集的均匀随机排列，所以任何一个未见位置上
出现牌种 c 的概率 = n_c / U（n_c = 未见牌里 c 的枚数）。和了与否、何时和了只取决于已看见的牌，所以这个条件期望对
「只在有立直和了的局才翻开里宝」这样的选择同样精确成立。

对象位置（slot，共 28 个，随种子版本换算成牌山位置）：
    0..4   里宝指示牌第 j 枚位置
    5..9   宝牌指示牌第 j 枚位置（只统计没翻开的，即 j ≥ m_rev）
    10..13 岭上牌第 j 枚位置（只统计没用到的，即 j ≥ nrin）
    14..27 活牌山尾部的位置 14..27（只统计没被摸到的）
分组 g：0 = 没有和了（流局），1 = 有和了但没有里宝（没有立直的和了），2 = 有立直和了（里宝翻开）。
旗标 flag = 1 仅用于 g = 2 且 slot 是里宝第 j 枚（j < m_ura，即真被翻开的那些）。

类别：type37（34 种牌，赤五单列为 34、35、36）；方差另给一份合并赤五的 type34 版本（pos_ev / eng_ev 的第 2 个分量）。

另外按 CORE-1 引擎的做法累计「里宝节点」：g = 2 的局，里宝第 j 枚（j = 0..m_ura − 1）依次不放回地抽，期望用到此刻为止
扣掉前面已翻出的里宝之后的未见数（序贯条件期望），分和了方式（自摸 / 荣和）、按 j 记录。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .layout import LAY_DORA, LAY_RIN, LAY_URA
from .scan import (AG_NDORA, AG_NURA, AG_W, AG_WHO, KI_AG, KI_DR_HI, KI_DR_LO, KI_NAGARI, KI_NDRAW, KI_NDTAG,
                   KI_NRIN)

N_SLOT = 28
N_CAT = 37
N_BIN = 8                      # 里宝第 0 枚按普通摸牌次数分箱：ndraw // 10
SLOT_NAMES = ([f"ura{j}" for j in range(5)] + [f"dora{j}" for j in range(5)] + [f"rinshan{j}" for j in range(4)]
              + [f"live{q}" for q in range(14, 28)])
GROUP_NAMES = ("no_win", "win_no_riichi", "riichi_win")
CAT37_NAMES = ([f"{n}m" for n in range(1, 10)] + [f"{n}p" for n in range(1, 10)] + [f"{n}s" for n in range(1, 10)]
               + ["E", "S", "W", "N", "P", "F", "C", "5mr", "5pr", "5sr"])
CAT34_NAMES = CAT37_NAMES[:34]
MERGE_RED = {34: 4, 35: 13, 36: 22}


@njit(cache=True)
def cat37(t):
    ti = np.int64(t)
    if ti == 16:
        return 34
    if ti == 52:
        return 35
    if ti == 88:
        return 36
    return ti >> 2


@njit(cache=True)
def cat34_of(c):
    if c == 34:
        return 4
    if c == 35:
        return 13
    if c == 36:
        return 22
    return c


@njit(cache=True)
def unseen_kernel(walls, fmt, kinfo, hand, dr, lay_rin, lay_dora, lay_ura, pos_cnt, pos_ev, eng_cnt, eng_ev, st_cnt,
                  st_ev, bin_cnt, bin_ev, grp_info, wpos_cnt, cls_cnt, cls_ev, perm, do_strata):
    """逐局累计。数组：
    pos_cnt  int64   (3, 2, 28, 38)    [g, flag, slot, :37] = 观测计数（type37），[..., 37] = 局数
    pos_ev   float64 (3, 2, 28, 3, 37) [..., 0, :] = Σ p（type37），[..., 1, :] = Σ p(1−p)（type37），
                                       [..., 2, :34] = Σ p(1−p)（合并赤五的 type34）
    eng_cnt  int64   (2, 5, 37)        [荣和?, j, 牌] 里宝节点观测计数
    eng_ev   float64 (2, 5, 3, 37)     节点的序贯期望（0）、方差（1）、type34 方差（2）
    st_cnt   int64   (34, 5, 5, 2)     [牌种, 和了者自己经手的枚数, 其他处已见的枚数, (观测, 局数)]（g = 2，里宝第 0 枚）
    st_ev    float64 (34, 5, 5, 2)     [..., 0] = Σ p，[..., 1] = Σ p(1−p)
    bin_cnt  int64   (3, 8, 37)        里宝第 0 枚位置（所有局）按 ndraw // 10 分箱的观测计数
    bin_ev   float64 (3, 8, 3, 37)     同上的 Σ p、Σ p(1−p)（type37）、Σ p(1−p)（type34）
    grp_info int64   (3, 8)            [g, 0] 局数；[g, m_rev] m_rev = 1..5 的局数；[g, 7] 被跳过的局数（数据不一致）
    wpos_cnt int64   (2, 3, 84, 37)    [种子版本, g, 位置 q, 牌]：位置 q 是未见位置的那些局里的观测计数（q = 0..83）
    cls_cnt  int64   (2, 3, 71, 5, 6)  [种子版本, g, ndraw, nrin, m_rev]：局数
    cls_ev   float64 (2, 3, 71, 5, 6, 3, 37)  同一类局的 Σ p、Σ p(1−p)（type37）、Σ p(1−p)（type34）
                     某位置 q 是否未见只取决于 (版本, ndraw, nrin, m_rev)，所以逐位置的期望可以事后由类展开得到。
    perm = 1：置换零假设的重复——每局把未见位置上的牌在未见位置之间均匀随机重排，已见位置不动（所以和了与否、几次摸牌这些
    选择原样保留，而未见牌的排列恰好满足零假设）；此时的随机数用 numba 的 np.random（调用者先 np.random.seed）。
    do_strata = 0：不做按和了者经手牌数的分层（置换重复时不需要 hand / dr）。"""
    n37 = np.zeros(37, np.int64)
    n37j = np.zeros(37, np.int64)
    n34 = np.zeros(34, np.int64)
    n34j = np.zeros(34, np.int64)
    pv = np.zeros(37, np.float64)
    pq = np.zeros(37, np.float64)
    pq34 = np.zeros(37, np.float64)
    hc = np.zeros(34, np.int64)
    seen = np.zeros(136, np.uint8)
    w = np.zeros(136, np.uint8)
    upos = np.zeros(136, np.int64)
    utile = np.zeros(136, np.uint8)
    for r in range(walls.shape[0]):
        for q in range(136):
            w[q] = walls[r, q]
        f = fmt[r]
        nag = kinfo[r, KI_NAGARI]
        g = 0
        ra = 0
        if nag > 0:
            g = 1
            for a in range(min(nag, 2)):
                if kinfo[r, KI_AG + a * AG_W + AG_NURA] > 0:
                    g = 2
                    ra = a
                    break
        if g == 0:
            m_rev = 1 + kinfo[r, KI_NDTAG]
        else:
            m_rev = kinfo[r, KI_AG + ra * AG_W + AG_NDORA]
        m_ura = 0
        if g == 2:
            m_ura = kinfo[r, KI_AG + ra * AG_W + AG_NURA]
        ndraw = kinfo[r, KI_NDRAW]
        nrin = kinfo[r, KI_NRIN]
        if m_rev < 1 or m_rev > 5 or nrin > 4 or nrin < 0 or ndraw > 70 or ndraw < 0 or (g == 2 and m_ura != m_rev):
            grp_info[g, 7] += 1
            continue
        for q in range(136):
            seen[q] = 0
        for q in range(84, 136):
            seen[q] = 1
        for j in range(ndraw):
            seen[83 - j] = 1
        for j in range(nrin):
            seen[lay_rin[f, j]] = 1
        for j in range(m_rev):
            seen[lay_dora[f, j]] = 1
        for c in range(37):
            n37[c] = 0
        U = 0
        for q in range(136):
            if seen[q] == 0:
                n37[cat37(w[q])] += 1
                U += 1
        if perm == 1:
            nu = 0
            for q in range(136):
                if seen[q] == 0:
                    upos[nu] = q
                    utile[nu] = w[q]
                    nu += 1
            for i in range(nu - 1, 0, -1):
                j = np.random.randint(0, i + 1)
                tmp = utile[i]
                utile[i] = utile[j]
                utile[j] = tmp
            for k in range(nu):
                w[upos[k]] = utile[k]
        for c in range(34):
            n34[c] = n37[c]
        n34[4] += n37[34]
        n34[13] += n37[35]
        n34[22] += n37[36]
        inv = 1.0 / U
        for c in range(37):
            p = n37[c] * inv
            pv[c] = p
            pq[c] = p * (1.0 - p)
        for c in range(34):
            p = n34[c] * inv
            pq34[c] = p * (1.0 - p)
        grp_info[g, 0] += 1
        grp_info[g, m_rev] += 1
        cls_cnt[f, g, ndraw, nrin, m_rev] += 1
        for cc in range(37):
            cls_ev[f, g, ndraw, nrin, m_rev, 0, cc] += pv[cc]
            cls_ev[f, g, ndraw, nrin, m_rev, 1, cc] += pq[cc]
            cls_ev[f, g, ndraw, nrin, m_rev, 2, cc] += pq34[cc]
        for q in range(84):
            if seen[q] == 0:
                wpos_cnt[f, g, q, cat37(w[q])] += 1
        for s in range(N_SLOT):
            if s < 5:
                q = lay_ura[f, s]
            elif s < 10:
                q = lay_dora[f, s - 5]
            elif s < 14:
                q = lay_rin[f, s - 10]
            else:
                q = s
            if seen[q] != 0:
                continue
            flag = 0
            if g == 2 and s < 5 and s < m_ura:
                flag = 1
            c = cat37(w[q])
            pos_cnt[g, flag, s, c] += 1
            pos_cnt[g, flag, s, 37] += 1
            for cc in range(37):
                pos_ev[g, flag, s, 0, cc] += pv[cc]
                pos_ev[g, flag, s, 1, cc] += pq[cc]
                pos_ev[g, flag, s, 2, cc] += pq34[cc]
        # 里宝第 0 枚位置按 ndraw 分箱（所有局，该位置永远是未见的）
        bi = ndraw // 10
        if bi > 7:
            bi = 7
        c0 = cat37(w[lay_ura[f, 0]])
        bin_cnt[g, bi, c0] += 1
        for cc in range(37):
            bin_ev[g, bi, 0, cc] += pv[cc]
            bin_ev[g, bi, 1, cc] += pq[cc]
            bin_ev[g, bi, 2, cc] += pq34[cc]
        if g == 2:
            who = kinfo[r, KI_AG + ra * AG_W + AG_WHO]
            ron = 0
            if who != kinfo[r, KI_AG + ra * AG_W + 1]:
                ron = 1
            for c in range(37):
                n37j[c] = n37[c]
            for c in range(34):
                n34j[c] = n34[c]
            Uj = U
            for j in range(m_ura):
                c = cat37(w[lay_ura[f, j]])
                invj = 1.0 / Uj
                eng_cnt[ron, j, c] += 1
                for cc in range(37):
                    p = n37j[cc] * invj
                    eng_ev[ron, j, 0, cc] += p
                    eng_ev[ron, j, 1, cc] += p * (1.0 - p)
                for cc in range(34):
                    p = n34j[cc] * invj
                    eng_ev[ron, j, 2, cc] += p * (1.0 - p)
                n37j[c] -= 1
                n34j[cat34_of(c)] -= 1
                Uj -= 1
            if do_strata == 0:
                continue
            # 分层：和了者自己经手的牌（配牌 + 自己的摸牌，含岭上牌）里每种牌的枚数
            for c in range(34):
                hc[c] = 0
            for i in range(13):
                hc[hand[r, who, i] >> 2] += 1
            for d in range(kinfo[r, KI_DR_LO], kinfo[r, KI_DR_HI]):
                if dr[d, 0] == who:
                    hc[dr[d, 1] >> 2] += 1
            u0 = cat34_of(cat37(w[lay_ura[f, 0]]))
            for c in range(34):
                k1 = hc[c]
                k2 = 4 - n34[c] - k1
                if k1 > 4:
                    k1 = 4
                if k2 < 0:
                    k2 = 0
                p = n34[c] * inv
                if u0 == c:
                    st_cnt[c, k1, k2, 0] += 1
                st_cnt[c, k1, k2, 1] += 1
                st_ev[c, k1, k2, 0] += p
                st_ev[c, k1, k2, 1] += p * (1.0 - p)


@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)


class UnseenAcc:
    """unseen_kernel 的累加器（可合并、可存盘）。"""

    ARR = ("pos_cnt", "pos_ev", "eng_cnt", "eng_ev", "st_cnt", "st_ev", "bin_cnt", "bin_ev", "grp_info", "wpos_cnt",
           "cls_cnt", "cls_ev")

    def __init__(self):
        self.pos_cnt = np.zeros((3, 2, N_SLOT, 38), np.int64)
        self.pos_ev = np.zeros((3, 2, N_SLOT, 3, N_CAT), np.float64)
        self.eng_cnt = np.zeros((2, 5, N_CAT), np.int64)
        self.eng_ev = np.zeros((2, 5, 3, N_CAT), np.float64)
        self.st_cnt = np.zeros((34, 5, 5, 2), np.int64)
        self.st_ev = np.zeros((34, 5, 5, 2), np.float64)
        self.bin_cnt = np.zeros((3, N_BIN, N_CAT), np.int64)
        self.bin_ev = np.zeros((3, N_BIN, 3, N_CAT), np.float64)
        self.grp_info = np.zeros((3, 8), np.int64)
        self.wpos_cnt = np.zeros((2, 3, 84, N_CAT), np.int64)
        self.cls_cnt = np.zeros((2, 3, 71, 5, 6), np.int64)
        self.cls_ev = np.zeros((2, 3, 71, 5, 6, 3, N_CAT), np.float64)

    def run(self, walls, fmt, kinfo, hand=None, dr=None, perm: bool = False, seed: int = 0):
        do_strata = hand is not None
        if hand is None:
            hand = np.zeros((1, 4, 13), np.int16)
            dr = np.zeros((1, 3), np.int16)
        if perm:
            _seed_numba(seed)
        unseen_kernel(np.ascontiguousarray(walls), np.ascontiguousarray(fmt, dtype=np.int64), kinfo, hand, dr,
                      LAY_RIN.astype(np.int64), LAY_DORA.astype(np.int64), LAY_URA.astype(np.int64), self.pos_cnt,
                      self.pos_ev, self.eng_cnt, self.eng_ev, self.st_cnt, self.st_ev, self.bin_cnt, self.bin_ev,
                      self.grp_info, self.wpos_cnt, self.cls_cnt, self.cls_ev, 1 if perm else 0, 1 if do_strata else 0)

    def merge(self, other: "UnseenAcc"):
        for k in self.ARR:
            getattr(self, k).__iadd__(getattr(other, k))

    def save(self, path: str):
        np.savez(path, **{k: getattr(self, k) for k in self.ARR})

    @classmethod
    def load(cls, path: str) -> "UnseenAcc":
        a = cls()
        with np.load(path) as z:
            for k in cls.ARR:
                getattr(a, k)[...] = z[k]
        return a


@njit(cache=True)
def perm_counts_kernel(walls, fmt, kinfo, lay_rin, lay_dora, lay_ura, nrep, pos_cnt, eng_cnt, eng_ev, bin_cnt, wpos_cnt):
    """置换零假设的重复（只累计观测计数，期望与方差沿用真数据那一趟的）。每局把未见位置上的牌在未见位置之间均匀随机重排，
    已见位置不动，重复 nrep 次；分组、跳过规则与 unseen_kernel 完全相同。nrep = 1 时随机数的消耗顺序与
    unseen_kernel(perm=1) 一致，所以同一个种子给出同样的置换。
    pos_cnt  int64 (nrep, 3, 2, 28, 38)；eng_cnt (nrep, 2, 5, 37)；bin_cnt (nrep, 3, 8, 37)；wpos_cnt (nrep, 2, 3, 84, 37)。
    eng_ev   float64 (nrep, 2, 5, 3, 37)：里宝节点的序贯期望与方差（0 = E，1 = V37，2 = V34）。第 j 个节点的期望依赖本次重复里
             前 j 枚里宝指示牌的实际取值（不放回），所以每次重复各自重算；位置类的期望不依赖排列，沿用真数据那一趟的。"""
    seen = np.zeros(136, np.uint8)
    w = np.zeros(136, np.uint8)
    upos = np.zeros(136, np.int64)
    orig = np.zeros(136, np.uint8)
    utile = np.zeros(136, np.uint8)
    n37 = np.zeros(37, np.int64)
    n37j = np.zeros(37, np.int64)
    n34 = np.zeros(34, np.int64)
    n34j = np.zeros(34, np.int64)
    for r in range(walls.shape[0]):
        f = fmt[r]
        nag = kinfo[r, KI_NAGARI]
        g = 0
        ra = 0
        if nag > 0:
            g = 1
            for a in range(min(nag, 2)):
                if kinfo[r, KI_AG + a * AG_W + AG_NURA] > 0:
                    g = 2
                    ra = a
                    break
        if g == 0:
            m_rev = 1 + kinfo[r, KI_NDTAG]
        else:
            m_rev = kinfo[r, KI_AG + ra * AG_W + AG_NDORA]
        m_ura = 0
        if g == 2:
            m_ura = kinfo[r, KI_AG + ra * AG_W + AG_NURA]
        ndraw = kinfo[r, KI_NDRAW]
        nrin = kinfo[r, KI_NRIN]
        if m_rev < 1 or m_rev > 5 or nrin > 4 or nrin < 0 or ndraw > 70 or ndraw < 0 or (g == 2 and m_ura != m_rev):
            continue
        for q in range(136):
            seen[q] = 0
            w[q] = walls[r, q]
        for q in range(84, 136):
            seen[q] = 1
        for j in range(ndraw):
            seen[83 - j] = 1
        for j in range(nrin):
            seen[lay_rin[f, j]] = 1
        for j in range(m_rev):
            seen[lay_dora[f, j]] = 1
        nu = 0
        for q in range(136):
            if seen[q] == 0:
                upos[nu] = q
                orig[nu] = walls[r, q]
                nu += 1
        who = kinfo[r, KI_AG + ra * AG_W + AG_WHO]
        ron = 0
        if who != kinfo[r, KI_AG + ra * AG_W + 1]:
            ron = 1
        bi = ndraw // 10
        if bi > 7:
            bi = 7
        for c in range(37):
            n37[c] = 0
        for k in range(nu):
            n37[cat37(orig[k])] += 1
        for c in range(34):
            n34[c] = n37[c]
        n34[4] += n37[34]
        n34[13] += n37[35]
        n34[22] += n37[36]
        for rep in range(nrep):
            for k in range(nu):
                utile[k] = orig[k]
            for i in range(nu - 1, 0, -1):
                j = np.random.randint(0, i + 1)
                tmp = utile[i]
                utile[i] = utile[j]
                utile[j] = tmp
            for k in range(nu):
                w[upos[k]] = utile[k]
                wpos_cnt[rep, f, g, upos[k], cat37(utile[k])] += 1
            for s in range(N_SLOT):
                if s < 5:
                    q = lay_ura[f, s]
                elif s < 10:
                    q = lay_dora[f, s - 5]
                elif s < 14:
                    q = lay_rin[f, s - 10]
                else:
                    q = s
                if seen[q] != 0:
                    continue
                flag = 0
                if g == 2 and s < 5 and s < m_ura:
                    flag = 1
                pos_cnt[rep, g, flag, s, cat37(w[q])] += 1
                pos_cnt[rep, g, flag, s, 37] += 1
            bin_cnt[rep, g, bi, cat37(w[lay_ura[f, 0]])] += 1
            if g == 2:
                for c in range(37):
                    n37j[c] = n37[c]
                for c in range(34):
                    n34j[c] = n34[c]
                Uj = nu
                for j in range(m_ura):
                    c = cat37(w[lay_ura[f, j]])
                    invj = 1.0 / Uj
                    eng_cnt[rep, ron, j, c] += 1
                    for cc in range(37):
                        p = n37j[cc] * invj
                        eng_ev[rep, ron, j, 0, cc] += p
                        eng_ev[rep, ron, j, 1, cc] += p * (1.0 - p)
                    for cc in range(34):
                        p = n34j[cc] * invj
                        eng_ev[rep, ron, j, 2, cc] += p * (1.0 - p)
                    n37j[c] -= 1
                    n34j[cat34_of(c)] -= 1
                    Uj -= 1


class PermAcc:
    """perm_counts_kernel 的累加器：nrep 次置换重复的观测计数（可合并、可存盘）。"""

    ARR = ("pos_cnt", "eng_cnt", "eng_ev", "bin_cnt", "wpos_cnt")

    def __init__(self, nrep: int):
        self.nrep = nrep
        self.pos_cnt = np.zeros((nrep, 3, 2, N_SLOT, 38), np.int64)
        self.eng_cnt = np.zeros((nrep, 2, 5, N_CAT), np.int64)
        self.eng_ev = np.zeros((nrep, 2, 5, 3, N_CAT), np.float64)
        self.bin_cnt = np.zeros((nrep, 3, N_BIN, N_CAT), np.int64)
        self.wpos_cnt = np.zeros((nrep, 2, 3, 84, N_CAT), np.int64)

    def run(self, walls, fmt, kinfo, seed: int | None = None):
        if seed is not None:
            _seed_numba(seed)
        perm_counts_kernel(np.ascontiguousarray(walls), np.ascontiguousarray(fmt, dtype=np.int64), kinfo, LAY_RIN.astype(np.int64),
                           LAY_DORA.astype(np.int64), LAY_URA.astype(np.int64), self.nrep, self.pos_cnt, self.eng_cnt, self.eng_ev,
                           self.bin_cnt, self.wpos_cnt)

    def merge(self, other: "PermAcc"):
        for k in self.ARR:
            getattr(self, k).__iadd__(getattr(other, k))

    def save(self, path: str):
        np.savez(path, **{k: getattr(self, k) for k in self.ARR})

    @classmethod
    def load(cls, path: str) -> "PermAcc":
        with np.load(path) as z:
            a = cls(int(z["pos_cnt"].shape[0]))
            for k in cls.ARR:
                getattr(a, k)[...] = z[k]
        return a


def merge_cat34(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """把最后（或指定）一维从 37 类合并成 34 类（赤五并入对应的五）。"""
    x = np.moveaxis(np.asarray(x), axis, -1)
    out = np.array(x[..., :34])
    for r, t in MERGE_RED.items():
        out[..., t] = out[..., t] + x[..., r]
    return np.moveaxis(out, -1, axis)


def unseen_mask(lay_rin=LAY_RIN, lay_dora=LAY_DORA) -> np.ndarray:
    """mask[版本, ndraw, nrin, m_rev, q] = 位置 q（0..83）在该类局里是未见位置。"""
    m = np.zeros((2, 71, 5, 6, 84), bool)
    for f in range(2):
        for nd in range(71):
            for nr in range(5):
                for mr in range(1, 6):
                    seen = np.zeros(84, bool)
                    for j in range(nd):
                        seen[83 - j] = True
                    for j in range(nr):
                        seen[int(lay_rin[f, j])] = True
                    for j in range(mr):
                        seen[int(lay_dora[f, j])] = True
                    m[f, nd, nr, mr] = ~seen
    return m


def expand_positions(acc: "UnseenAcc") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """逐位置的期望：返回 (n, E, V37, V34)，形状 (2, 3, 84, ·)：
    n[版本, g, q]        位置 q 是未见位置的局数；
    E[版本, g, q, 37]    Σ p；V37[...] Σ p(1−p)（type37）；V34[版本, g, q, 34] Σ p(1−p)（type34）。"""
    mask = unseen_mask().astype(np.float64)                     # [f, nd, nr, mr, q]
    n = np.einsum("fgdrm,fdrmq->fgq", acc.cls_cnt.astype(np.float64), mask)
    E = np.einsum("fgdrmc,fdrmq->fgqc", acc.cls_ev[:, :, :, :, :, 0, :], mask)
    V37 = np.einsum("fgdrmc,fdrmq->fgqc", acc.cls_ev[:, :, :, :, :, 1, :], mask)
    V34 = np.einsum("fgdrmc,fdrmq->fgqc", acc.cls_ev[:, :, :, :, :, 2, :34], mask)
    return n, E, V37, V34
