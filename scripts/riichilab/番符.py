"""算一手和牌的番数和符数（天凤规则，不含宝牌）。官方牌谱只写点数变动，没写番符；里宝牌的运气要用到番符，所以自己算，再用每一次真实和牌的点数去核对。"""
import numpy as np
from numba import njit
YAO = np.array([t % 9 in (0, 8) if t < 27 else True for t in range(34)]); GREEN = np.zeros(34, np.bool_); GREEN[[19, 20, 21, 23, 25, 32]] = True                 # 2346 8 索、发


@njit(cache=True)
def base_of(han, fu): return 8000 if han >= 13 else 6000 if han >= 11 else 4000 if han >= 8 else 3000 if han >= 6 else 2000 if han >= 5 else min(2000, fu * 2 ** (han + 2))


@njit(cache=True)
def _common(a, win, tsumo, closed, seat, rnd, YAO, GREEN):
    """只看整手牌就能定的役：返回 (断幺番, 混一清一番, 是否全幺九牌, 是否役满：字一色清老头绿一色)"""
    tan = True; honor = False; suit = np.zeros(3, np.int64); ally = True; term = False; green = True
    for t in range(34):
        if not a[t]: continue
        if YAO[t]: tan = False
        else: ally = False
        if t >= 27: honor = True
        else:
            suit[t // 9] = 1
            if YAO[t]: term = True
        if not GREEN[t]: green = False
    ns = suit.sum(); flush = 0
    if ns == 1: flush = (3 if closed else 2) if honor else (6 if closed else 5)
    return (1 if tan else 0), flush, ally, (ns == 0) or (ally and not honor) or green


@njit(cache=True)
def score(c, nm, mk, mt, win, tsumo, seat, rnd, extra, dora, first, YAO, GREEN):
    """c (34,) 门内的牌（含和了牌）；nm 副露数；mk 种类：0 吃 1 碰 2 明杠 3 暗杠；mt 最小的牌；seat、rnd 自风场风（27–30）；
    extra 立直、一发、海底、岭上、抢杠这些加起来的番；dora 全部宝牌番（只用来在几种拆法里挑点数最高的）；first 第一巡没人鸣牌时的自摸（天和地和）。
    返回 (番（不含宝牌）, 符, 是否役满)；没有役返回 (0, 0, False)"""
    closed = True; a = c.copy()
    for i in range(nm):
        if mk[i] != 3: closed = False
        if mk[i] == 0:
            for j in range(3): a[mt[i] + j] += 1
        else: a[mt[i]] += 3 if mk[i] == 1 else 4
    tan, flush, ally, ykm = _common(a, win, tsumo, closed, seat, rnd, YAO, GREEN); bh, bf, bp, yk = 0, 0, -1, first
    if nm == 0:                                                                                              # 国士、七对子、九莲
        k = 0; two = False; prs = 0
        for t in range(34):
            if YAO[t] and c[t]: k += 1; two |= c[t] == 2
            if c[t] == 2: prs += 1
        if k == 13 and two and ally: return 13, 30, True
        if prs == 7:
            h = 2 + tan + flush + (2 if ally else 0) + extra + (1 if tsumo else 0)
            if ykm: yk = True
            p = base_of(h + dora, 25)
            if p > bp: bh, bf, bp = h, 25, p
        if flush == 6:
            s = 0
            while not c[s]: s += 1
            s = s // 9 * 9; nine = c[s] >= 3 and c[s + 8] >= 3
            for t in range(s + 1, s + 8): nine &= c[t] >= 1
            if nine: yk = True
    trip = np.empty(5, np.int64); seqs = np.empty(4, np.int64); cand = np.empty(5, np.int64)
    for p in range(34):
        if c[p] < 2: continue
        r0 = c.copy(); r0[p] -= 2; m = 0
        for t in range(34):
            if r0[t] >= 3: cand[m] = t; m += 1
        for mask in range(1 << m):
            r = r0.copy(); nt = ns = 0
            for i in range(m):
                if mask >> i & 1: r[cand[i]] -= 3; trip[nt] = cand[i]; nt += 1
            ok = True
            for t in range(34):
                while r[t] > 0:
                    if t >= 27 or t % 9 > 6 or r[t + 1] < 1 or r[t + 2] < 1 or ns >= 4: ok = False; break
                    r[t] -= 1; r[t + 1] -= 1; r[t + 2] -= 1; seqs[ns] = t; ns += 1
                if not ok: break
            if not ok or nt + ns + nm != 4: continue
            S = np.empty(4, np.int64); T = np.empty(4, np.int64); K = np.empty(4, np.int64); ms = mt_ = 0                  # 全部顺子、刻子（K：0 暗刻 1 明刻 2 明杠 3 暗杠）
            for i in range(ns): S[ms] = seqs[i]; ms += 1
            for i in range(nt): T[mt_] = trip[i]; K[mt_] = 0; mt_ += 1
            for i in range(nm):
                if mk[i] == 0: S[ms] = mt[i]; ms += 1
                else: T[mt_] = mt[i]; K[mt_] = mk[i]; mt_ += 1
            for w in range(1 + nt + ns):                                                                       # 和了牌放在哪里：0 雀头；刻子；顺子
                if w == 0:
                    if p != win: continue
                elif w <= nt:
                    if trip[w - 1] != win: continue
                elif not (seqs[w - 1 - nt] <= win <= seqs[w - 1 - nt] + 2): continue
                wait = 2 if w == 0 else 0; pf = False
                if w > nt:
                    q = seqs[w - 1 - nt]; d = win - q
                    if d == 1 or (d == 0 and q % 9 == 6) or (d == 2 and q % 9 == 0): wait = 2
                    else: pf = True
                fu = wait; anko = kans = 0; h = extra; drag = wind = 0
                for i in range(mt_):
                    t = T[i]; kind = K[i]; ron3 = kind == 0 and not tsumo and w == i + 1 and i < nt; f = 4 if YAO[t] else 2
                    if kind == 0: f *= 1 if ron3 else 2
                    elif kind == 2: f *= 4
                    elif kind == 3: f *= 8
                    fu += f
                    if (kind == 0 and not ron3) or kind == 3: anko += 1
                    if kind >= 2: kans += 1
                    if t >= 31: h += 1; drag += 1
                    elif t >= 27: wind += 1; h += (1 if t == seat else 0) + (1 if t == rnd else 0)
                pv = (2 if p >= 31 else 0) + (2 if p == seat else 0) + (2 if p == rnd else 0); fu += pv; pinfu = closed and ms == 4 and pf and pv == 0
                if closed and tsumo: h += 1
                if pinfu: h += 1
                h += tan + flush
                if closed and ms >= 2:                                                                         # 一杯口、两杯口
                    x = np.sort(S[:ms]); n2 = 0; i = 0
                    while i < ms - 1:
                        if x[i] == x[i + 1]: n2 += 1; i += 2
                        else: i += 1
                    h += 3 if n2 == 2 else n2
                has = np.zeros(27, np.bool_)
                for i in range(ms): has[S[i]] = True
                for s in range(3):
                    if has[9 * s] and has[9 * s + 3] and has[9 * s + 6]: h += 2 if closed else 1
                for n in range(7):
                    if has[n] and has[9 + n] and has[18 + n]: h += 2 if closed else 1
                ht = np.zeros(34, np.bool_)
                for i in range(mt_): ht[T[i]] = True
                for n in range(9):
                    if ht[n] and ht[9 + n] and ht[18 + n]: h += 2
                if mt_ == 4: h += 2
                if anko == 3: h += 2
                if kans == 3: h += 2
                if drag == 2 and p >= 31: h += 2
                if ally: h += 2
                elif ms:                                                                                       # 混全、纯全
                    out = YAO[p]; hon = p >= 27
                    for i in range(ms): out &= S[i] % 9 in (0, 6)
                    for i in range(mt_): out &= YAO[T[i]]; hon |= T[i] >= 27
                    if out: h += ((2 if closed else 1) if hon else (3 if closed else 2))
                if ykm or anko == 4 or drag == 3 or kans == 4 or wind == 4 or (wind == 3 and 27 <= p <= 30): yk = True
                if pinfu: fu = 20 if tsumo else 30
                else:
                    fu += 20 + (10 if closed and not tsumo else 0) + (2 if tsumo else 0); fu = (fu + 9) // 10 * 10
                    if fu == 20: fu = 30
                if h == 0: continue
                b = base_of(h + dora, fu)
                if b > bp or (b == bp and (h > bh or (h == bh and fu > bf))): bh, bf, bp = h, fu, b
    return bh, bf, yk
