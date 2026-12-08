"""mjai 事件流（一个对局的 JSON 行文本）到紧凑数组的解析器（Numba），含杠宝牌指示牌的挪位。

输出写进调用者给的批量数组：
  out_ev   uint8[:, 4]  事件（见 consts.EV_DTYPE）
  out_meld uint8[:, 8]  副露明细（见 consts.MELD_DTYPE）
  out_kh   int32[:, NKH] 小局头（见 consts.KH_*）
玩家名字在这里被直接跳过，不进入任何输出。

杠宝牌指示牌的挪位规则：一个小局里第 i 个开杠事件（暗杠、大明杠、加杠，按出现顺序）配该小局里第 i 个
dora 事件；配上的 dora 事件被挪到开杠事件的紧后面（座位写成开杠者，extra 写原来隔了几个事件）。
没有 dora 事件可配的开杠（抢杠、岭上开花、流局，只会出现在小局末尾）不产生指示牌。dora 事件多于开杠数是错误。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .consts import (
    EV_ANKAN, EV_CHI, EV_DAHAI, EV_DAIMINKAN, EV_DORA, EV_HORA, EV_KAKAN, EV_PON, EV_REACH,
    EV_REACH_ACCEPTED, EV_RYUKYOKU, EV_TSUMO, H_ACTOR, H_DELTA, H_NURA, H_TARGET, H_URA,
    ERR_DORA_EXTRA, ERR_PARSE_OVERFLOW, ERR_PARSE_STRUCT, ERR_PARSE_SYNTAX, ERR_TOO_MANY_HORA,
    ERR_NO_END_GAME, KH_BAKAZE, KH_DORA, KH_EV_HI, KH_EV_LO, KH_H1, KH_H2, KH_HONBA, KH_KYOKU,
    KH_KYOTAKU, KH_MELD_HI, KH_MELD_LO, KH_NEV, KH_NHORA, KH_NRYUKYOKU, KH_OYA, KH_PARSE_FLAGS,
    KH_RY_DELTA0, KH_SCORE0, KH_TEHAI0, NKH,
)

# 行的类型（EV_* 之外的）
T_START_GAME = 20
T_START_KYOKU = 21
T_END_KYOKU = 22
T_END_GAME = 23

# 键
K_UNKNOWN = 0
K_TYPE = 1
K_ACTOR = 2
K_PAI = 3
K_TARGET = 4
K_TSUMOGIRI = 5
K_CONSUMED = 6
K_DORA_MARKER = 7
K_DELTAS = 8
K_URA = 9
K_KFIRST = 11
K_AKA = 12
K_BAKAZE = 13
K_KYOKU = 14
K_HONBA = 15
K_KYOTAKU = 16
K_OYA = 17
K_SCORES = 18
K_TEHAIS = 19

# 行字段数组 F 的下标
F_TYPE = 0
F_ACTOR = 1
F_PAI = 2
F_TARGET = 3
F_TSUMOGIRI = 4
F_NCONS = 5
F_CONS = 6          # 6..9
F_DORA = 10
F_NDELTA = 11
F_DELTA = 12        # 12..15
F_NURA = 16
F_URA = 17          # 17..21
F_NSCORE = 22
F_SCORE = 23        # 23..26
F_NTEHAI = 27
F_TEHAI = 28        # 28..79
F_BAKAZE = 80
F_KYOKU = 81
F_HONBA = 82
F_KYOTAKU = 83
F_OYA = 84
F_AKA = 85
F_KFIRST = 86
F_LEN = 90

# 杠宝牌挪位模式计数：模式码 = 杠种(0 大明杠 1 暗杠 2 加杠) | 中间事件数(0..3，3 表示至少 3) << 2 | 前三个中间事件类型 << 4（各 4 位）
PAT_SIZE = 1 << 16
MAX_KAN = 16


@njit(cache=True)
def _tile_code(buf, s, e):
    n = e - s
    if n == 1:
        c = buf[s]
        if c == 69:
            return 27
        if c == 83:
            return 28
        if c == 87:
            return 29
        if c == 78:
            return 30
        if c == 80:
            return 31
        if c == 70:
            return 32
        if c == 67:
            return 33
        return 255
    if n == 2:
        d = int(buf[s]) - 49
        if d < 0 or d > 8:
            return 255
        sc = buf[s + 1]
        if sc == 109:
            return d
        if sc == 112:
            return 9 + d
        if sc == 115:
            return 18 + d
        return 255
    if n == 3:
        if buf[s] == 53 and buf[s + 2] == 114:
            sc = buf[s + 1]
            if sc == 109:
                return 34
            if sc == 112:
                return 35
            if sc == 115:
                return 36
        return 255
    return 255


@njit(cache=True)
def _ws(buf, p, q):
    while p < q and (buf[p] == 32 or buf[p] == 9 or buf[p] == 13):
        p += 1
    return p


@njit(cache=True)
def _read_int(buf, p, q):
    neg = False
    if p < q and buf[p] == 45:
        neg = True
        p += 1
    if p >= q or buf[p] < 48 or buf[p] > 57:
        return -1, 0
    v = 0
    while p < q and buf[p] >= 48 and buf[p] <= 57:
        v = v * 10 + (int(buf[p]) - 48)
        p += 1
    if neg:
        v = -v
    return p, v


@njit(cache=True)
def _read_tile(buf, p, q):
    if p >= q or buf[p] != 34:
        return -1, 255
    s = p + 1
    e = s
    while e < q and buf[e] != 34 and e - s < 4:
        e += 1
    if e >= q or buf[e] != 34:
        return -1, 255
    return e + 1, _tile_code(buf, s, e)


@njit(cache=True)
def _skip_value(buf, p, q):
    if p >= q:
        return -1
    c = buf[p]
    if c == 34:
        p += 1
        while p < q:
            ch = buf[p]
            if ch == 92:
                p += 2
                continue
            if ch == 34:
                return p + 1
            p += 1
        return -1
    if c == 91 or c == 123:
        depth = 0
        while p < q:
            ch = buf[p]
            if ch == 34:
                p += 1
                while p < q and buf[p] != 34:
                    if buf[p] == 92:
                        p += 1
                    p += 1
                p += 1
                continue
            if ch == 91 or ch == 123:
                depth += 1
            elif ch == 93 or ch == 125:
                depth -= 1
                if depth == 0:
                    return p + 1
            p += 1
        return -1
    while p < q and buf[p] != 44 and buf[p] != 125 and buf[p] != 93:
        p += 1
    return p


@njit(cache=True)
def _read_tile_array(buf, p, q, F, base, maxn):
    """读 ["1m","2m",...]，写进 F[base:]，返回 (新位置, 个数)。位置 -1 表示出错。"""
    p = _ws(buf, p, q)
    if p >= q or buf[p] != 91:
        return -1, 0
    p += 1
    n = 0
    while True:
        p = _ws(buf, p, q)
        if p >= q:
            return -1, 0
        if buf[p] == 93:
            return p + 1, n
        if buf[p] == 44:
            p += 1
            continue
        p, t = _read_tile(buf, p, q)
        if p < 0 or n >= maxn:
            return -1, 0
        F[base + n] = t
        n += 1


@njit(cache=True)
def _read_int_array(buf, p, q, F, base, maxn):
    p = _ws(buf, p, q)
    if p >= q or buf[p] != 91:
        return -1, 0
    p += 1
    n = 0
    while True:
        p = _ws(buf, p, q)
        if p >= q:
            return -1, 0
        if buf[p] == 93:
            return p + 1, n
        if buf[p] == 44:
            p += 1
            continue
        p, v = _read_int(buf, p, q)
        if p < 0 or n >= maxn:
            return -1, 0
        F[base + n] = v
        n += 1


@njit(cache=True)
def _key_id(buf, s, e):
    n = e - s
    c = buf[s]
    if n == 4 and c == 116:
        return K_TYPE
    if n == 5 and c == 97:
        return K_ACTOR
    if n == 3 and c == 112:
        return K_PAI
    if n == 6 and c == 116:
        if buf[s + 1] == 97:
            return K_TARGET
        return K_TEHAIS
    if n == 9 and c == 116:
        return K_TSUMOGIRI
    if n == 8 and c == 99:
        return K_CONSUMED
    if n == 11 and c == 100:
        return K_DORA_MARKER
    if n == 6 and c == 100:
        return K_DELTAS
    if n == 11 and c == 117:
        return K_URA
    if n == 11 and c == 107:
        return K_KFIRST
    if n == 8 and c == 97:
        return K_AKA
    if n == 6 and c == 98:
        return K_BAKAZE
    if n == 5 and c == 107:
        return K_KYOKU
    if n == 5 and c == 104:
        return K_HONBA
    if n == 7 and c == 107:
        return K_KYOTAKU
    if n == 3 and c == 111:
        return K_OYA
    if n == 6 and c == 115:
        return K_SCORES
    return K_UNKNOWN


@njit(cache=True)
def _type_id(buf, s, e):
    n = e - s
    c = buf[s]
    c1 = buf[s + 1] if n > 1 else 0
    if n == 5:
        if c == 116 and c1 == 115:
            return EV_TSUMO
        if c == 100 and c1 == 97:
            return EV_DAHAI
        if c == 114 and c1 == 101:
            return EV_REACH
        if c == 107 and c1 == 97:
            return EV_KAKAN
        if c == 97 and c1 == 110:
            return EV_ANKAN
    elif n == 3:
        if c == 99 and c1 == 104:
            return EV_CHI
        if c == 112 and c1 == 111:
            return EV_PON
    elif n == 4:
        if c == 100 and c1 == 111:
            return EV_DORA
        if c == 104 and c1 == 111:
            return EV_HORA
    elif n == 9:
        if c == 100 and c1 == 97:
            return EV_DAIMINKAN
        if c == 101 and c1 == 110:
            return T_END_KYOKU
    elif n == 8:
        if c == 114 and c1 == 121:
            return EV_RYUKYOKU
        if c == 101 and c1 == 110:
            return T_END_GAME
    elif n == 14:
        if c == 114 and c1 == 101:
            return EV_REACH_ACCEPTED
    elif n == 10:
        if c == 115 and c1 == 116 and buf[s + 6] == 103:
            return T_START_GAME
    elif n == 11:
        if c == 115 and c1 == 116 and buf[s + 6] == 107:
            return T_START_KYOKU
    return 0


@njit(cache=True)
def _parse_line(buf, p, q, F):
    """解析一行 JSON 对象，结果写进 F。成功返回 0，否则返回 ERR_PARSE_SYNTAX。"""
    F[F_TYPE] = 0
    F[F_ACTOR] = -1
    F[F_PAI] = 255
    F[F_TARGET] = -1
    F[F_TSUMOGIRI] = 0
    F[F_NCONS] = 0
    F[F_DORA] = 255
    F[F_NDELTA] = 0
    F[F_NURA] = 0
    F[F_NSCORE] = 0
    F[F_NTEHAI] = 0
    F[F_AKA] = 1
    F[F_KFIRST] = 0
    p = _ws(buf, p, q)
    if p >= q or buf[p] != 123:
        return ERR_PARSE_SYNTAX
    p += 1
    while True:
        p = _ws(buf, p, q)
        if p >= q:
            return ERR_PARSE_SYNTAX
        ch = buf[p]
        if ch == 125:
            break
        if ch == 44:
            p += 1
            continue
        if ch != 34:
            return ERR_PARSE_SYNTAX
        ks = p + 1
        ke = ks
        while ke < q and buf[ke] != 34:
            ke += 1
        if ke >= q or ke == ks:
            return ERR_PARSE_SYNTAX
        p = _ws(buf, ke + 1, q)
        if p >= q or buf[p] != 58:
            return ERR_PARSE_SYNTAX
        p = _ws(buf, p + 1, q)
        if p >= q:
            return ERR_PARSE_SYNTAX
        kid = _key_id(buf, ks, ke)
        if kid == K_TYPE:
            if buf[p] != 34:
                return ERR_PARSE_SYNTAX
            s = p + 1
            e = s
            while e < q and buf[e] != 34:
                e += 1
            if e >= q:
                return ERR_PARSE_SYNTAX
            F[F_TYPE] = _type_id(buf, s, e)
            p = e + 1
        elif kid == K_ACTOR:
            p, v = _read_int(buf, p, q)
            F[F_ACTOR] = v
        elif kid == K_TARGET:
            p, v = _read_int(buf, p, q)
            F[F_TARGET] = v
        elif kid == K_PAI:
            p, t = _read_tile(buf, p, q)
            F[F_PAI] = t
        elif kid == K_TSUMOGIRI:
            if buf[p] == 116:
                F[F_TSUMOGIRI] = 1
                p += 4
            elif buf[p] == 102:
                F[F_TSUMOGIRI] = 0
                p += 5
            else:
                return ERR_PARSE_SYNTAX
        elif kid == K_CONSUMED:
            p, n = _read_tile_array(buf, p, q, F, F_CONS, 4)
            F[F_NCONS] = n
        elif kid == K_DORA_MARKER:
            p, t = _read_tile(buf, p, q)
            F[F_DORA] = t
        elif kid == K_DELTAS:
            p, n = _read_int_array(buf, p, q, F, F_DELTA, 4)
            F[F_NDELTA] = n
        elif kid == K_URA:
            p, n = _read_tile_array(buf, p, q, F, F_URA, 5)
            F[F_NURA] = n
        elif kid == K_SCORES:
            p, n = _read_int_array(buf, p, q, F, F_SCORE, 4)
            F[F_NSCORE] = n
        elif kid == K_TEHAIS:
            # [[13 张] x4]
            if buf[p] != 91:
                return ERR_PARSE_SYNTAX
            p += 1
            nt = 0
            for seat in range(4):
                p = _ws(buf, p, q)
                if p >= q:
                    return ERR_PARSE_SYNTAX
                if buf[p] == 44:
                    p = _ws(buf, p + 1, q)
                p, n = _read_tile_array(buf, p, q, F, F_TEHAI + nt, 13)
                if p < 0:
                    return ERR_PARSE_SYNTAX
                nt += n
            F[F_NTEHAI] = nt
            p = _ws(buf, p, q)
            if p >= q or buf[p] != 93:
                return ERR_PARSE_SYNTAX
            p += 1
        elif kid == K_BAKAZE:
            if buf[p] != 34:
                return ERR_PARSE_SYNTAX
            c = buf[p + 1]
            F[F_BAKAZE] = 0 if c == 69 else (1 if c == 83 else (2 if c == 87 else 3))
            p += 3
        elif kid == K_KYOKU:
            p, v = _read_int(buf, p, q)
            F[F_KYOKU] = v
        elif kid == K_HONBA:
            p, v = _read_int(buf, p, q)
            F[F_HONBA] = v
        elif kid == K_KYOTAKU:
            p, v = _read_int(buf, p, q)
            F[F_KYOTAKU] = v
        elif kid == K_OYA:
            p, v = _read_int(buf, p, q)
            F[F_OYA] = v
        elif kid == K_KFIRST:
            p, v = _read_int(buf, p, q)
            F[F_KFIRST] = v
        elif kid == K_AKA:
            if buf[p] == 116:
                F[F_AKA] = 1
                p += 4
            elif buf[p] == 102:
                F[F_AKA] = 0
                p += 5
            else:
                return ERR_PARSE_SYNTAX
        else:
            p = _skip_value(buf, p, q)
        if p < 0:
            return ERR_PARSE_SYNTAX
    return 0


@njit(cache=True)
def _is_kan(t):
    return t == EV_ANKAN or t == EV_DAIMINKAN or t == EV_KAKAN


@njit(cache=True)
def _finish_kyoku(raw_ev, n_raw, raw_meld, n_rawm, row, out_ev, out_meld, cnt, pat):
    """小局结束：挪位杠宝牌指示牌，写出事件和副露，填小局头的区间。返回错误码。"""
    kpos = np.empty(MAX_KAN, np.int64)
    dpos = np.empty(MAX_KAN, np.int64)
    nk = 0
    nd = 0
    for i in range(n_raw):
        t = int(raw_ev[i, 0])
        if _is_kan(t):
            if nk >= MAX_KAN:
                return ERR_PARSE_OVERFLOW
            kpos[nk] = i
            nk += 1
        elif t == EV_DORA:
            if nd >= MAX_KAN:
                return ERR_PARSE_OVERFLOW
            dpos[nd] = i
            nd += 1
    if nd > nk:
        return ERR_DORA_EXTRA
    e0 = cnt[0]
    m0 = cnt[1]
    if e0 + n_raw + nk + 4 > out_ev.shape[0] or m0 + n_rawm > out_meld.shape[0]:
        return ERR_PARSE_OVERFLOW
    w = e0
    ki = 0
    for i in range(n_raw):
        t = int(raw_ev[i, 0])
        if t == EV_DORA:
            continue
        out_ev[w, 0] = raw_ev[i, 0]
        out_ev[w, 1] = raw_ev[i, 1]
        out_ev[w, 2] = raw_ev[i, 2]
        out_ev[w, 3] = raw_ev[i, 3]
        w += 1
        if _is_kan(t):
            if ki < nd:
                dp = dpos[ki]
                between = dp - i - 1
                out_ev[w, 0] = EV_DORA
                out_ev[w, 1] = raw_ev[i, 1]
                out_ev[w, 2] = raw_ev[dp, 2]
                out_ev[w, 3] = between if between < 255 else 255
                w += 1
                if between != 0:
                    row[KH_PARSE_FLAGS] |= 1
                # 模式计数
                kt = 0 if t == EV_DAIMINKAN else (1 if t == EV_ANKAN else 2)
                nb = between if between < 3 else 3
                seq = 0
                for j in range(3):
                    if i + 1 + j < dp:
                        seq |= int(raw_ev[i + 1 + j, 0]) << (4 * j)
                pat[kt | (nb << 2) | (seq << 4)] += 1
            else:
                row[KH_PARSE_FLAGS] |= 2
            ki += 1
    for j in range(n_rawm):
        for c in range(8):
            out_meld[m0 + j, c] = raw_meld[j, c]
    row[KH_EV_LO] = e0
    row[KH_EV_HI] = w
    row[KH_MELD_LO] = m0
    row[KH_MELD_HI] = m0 + n_rawm
    row[KH_NEV] = w - e0
    cnt[0] = w
    cnt[1] = m0 + n_rawm
    return 0


@njit(cache=True)
def parse_game(buf, lo, hi, out_ev, out_meld, out_kh, cnt, raw_ev, raw_meld, F, pat):
    """解析 buf[lo:hi] 里的一个对局，追加到 out_*。cnt = [n_ev, n_meld, n_kyoku, aka, kyoku_first]。
    返回错误码；出错时 cnt 的前三项调用者负责回滚。"""
    p = lo
    in_game = False
    in_kyoku = False
    done = False
    n_raw = 0
    n_rawm = 0
    k = 0
    while p < hi:
        q = p
        while q < hi and buf[q] != 10:
            q += 1
        if _ws(buf, p, q) >= q:
            p = q + 1
            continue
        err = _parse_line(buf, p, q, F)
        p = q + 1
        if err != 0:
            return err
        t = F[F_TYPE]
        if t == 0:
            return ERR_PARSE_SYNTAX
        if t == T_START_GAME:
            if in_game:
                return ERR_PARSE_STRUCT
            in_game = True
            cnt[3] = F[F_AKA]
            cnt[4] = F[F_KFIRST]
            continue
        if not in_game or done:
            return ERR_PARSE_STRUCT
        if t == T_START_KYOKU:
            if in_kyoku:
                return ERR_PARSE_STRUCT
            k = cnt[2]
            if k >= out_kh.shape[0]:
                return ERR_PARSE_OVERFLOW
            if F[F_NSCORE] != 4 or F[F_NTEHAI] != 52:
                return ERR_PARSE_SYNTAX
            for c in range(NKH):
                out_kh[k, c] = 0
            row = out_kh[k]
            row[KH_BAKAZE] = F[F_BAKAZE]
            row[KH_KYOKU] = F[F_KYOKU]
            row[KH_HONBA] = F[F_HONBA]
            row[KH_KYOTAKU] = F[F_KYOTAKU]
            row[KH_OYA] = F[F_OYA]
            for c in range(4):
                row[KH_SCORE0 + c] = F[F_SCORE + c]
            row[KH_DORA] = F[F_DORA]
            for c in range(52):
                row[KH_TEHAI0 + c] = F[F_TEHAI + c]
            for base in (KH_H1, KH_H2):
                for c in range(5):
                    row[base + H_URA + c] = 255
            in_kyoku = True
            n_raw = 0
            n_rawm = 0
            continue
        if not in_kyoku:
            if t == T_END_GAME:
                done = True
                continue
            return ERR_PARSE_STRUCT
        row = out_kh[k]
        if t == T_END_KYOKU:
            err = _finish_kyoku(raw_ev, n_raw, raw_meld, n_rawm, row, out_ev, out_meld, cnt, pat)
            if err != 0:
                return err
            cnt[2] = k + 1
            in_kyoku = False
            continue
        if t == T_END_GAME:
            return ERR_PARSE_STRUCT
        if n_raw >= raw_ev.shape[0]:
            return ERR_PARSE_OVERFLOW
        a = F[F_ACTOR]
        if t == EV_TSUMO:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_PAI]
            raw_ev[n_raw, 3] = 0
        elif t == EV_DAHAI:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_PAI]
            raw_ev[n_raw, 3] = F[F_TSUMOGIRI]
        elif t == EV_CHI or t == EV_PON or t == EV_DAIMINKAN:
            if n_rawm >= raw_meld.shape[0]:
                return ERR_PARSE_OVERFLOW
            nc = F[F_NCONS]
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_PAI]
            raw_ev[n_raw, 3] = F[F_TARGET]
            raw_meld[n_rawm, 0] = t
            raw_meld[n_rawm, 1] = a
            raw_meld[n_rawm, 2] = F[F_TARGET]
            raw_meld[n_rawm, 3] = F[F_PAI]
            for c in range(4):
                raw_meld[n_rawm, 4 + c] = F[F_CONS + c] if c < nc else 255
            n_rawm += 1
        elif t == EV_ANKAN or t == EV_KAKAN:
            if n_rawm >= raw_meld.shape[0]:
                return ERR_PARSE_OVERFLOW
            nc = F[F_NCONS]
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = F[F_CONS] if t == EV_ANKAN else F[F_PAI]
            raw_ev[n_raw, 3] = 0
            raw_meld[n_rawm, 0] = t
            raw_meld[n_rawm, 1] = a
            raw_meld[n_rawm, 2] = a
            raw_meld[n_rawm, 3] = F[F_PAI] if t == EV_KAKAN else 255
            for c in range(4):
                raw_meld[n_rawm, 4 + c] = F[F_CONS + c] if c < nc else 255
            n_rawm += 1
        elif t == EV_REACH or t == EV_REACH_ACCEPTED:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = 255
            raw_ev[n_raw, 3] = 0
        elif t == EV_DORA:
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = 255
            raw_ev[n_raw, 2] = F[F_DORA]
            raw_ev[n_raw, 3] = 0
        elif t == EV_HORA:
            nh = row[KH_NHORA]
            if nh >= 2:
                return ERR_TOO_MANY_HORA
            if F[F_NDELTA] != 4:
                return ERR_PARSE_SYNTAX
            base = KH_H1 if nh == 0 else KH_H2
            row[base + H_ACTOR] = a
            row[base + H_TARGET] = F[F_TARGET]
            for c in range(4):
                row[base + H_DELTA + c] = F[F_DELTA + c]
            row[base + H_NURA] = F[F_NURA]
            for c in range(5):
                row[base + H_URA + c] = F[F_URA + c] if c < F[F_NURA] else 255
            row[KH_NHORA] = nh + 1
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = a
            raw_ev[n_raw, 2] = 255
            raw_ev[n_raw, 3] = F[F_TARGET]
        elif t == EV_RYUKYOKU:
            if F[F_NDELTA] != 4:
                return ERR_PARSE_SYNTAX
            for c in range(4):
                row[KH_RY_DELTA0 + c] = F[F_DELTA + c]
            row[KH_NRYUKYOKU] += 1
            raw_ev[n_raw, 0] = t
            raw_ev[n_raw, 1] = 255
            raw_ev[n_raw, 2] = 255
            raw_ev[n_raw, 3] = 0
        else:
            return ERR_PARSE_STRUCT
        n_raw += 1
    if in_kyoku:
        return ERR_PARSE_STRUCT
    if not in_game or not done:
        return ERR_NO_END_GAME
    return 0
