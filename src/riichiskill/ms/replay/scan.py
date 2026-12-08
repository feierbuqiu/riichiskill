"""事件类型与键的清点（Numba）。

逐行读 JSON 对象的顶层键，记录 (事件类型, 键, 值的类别) 三元组的出现次数；同时给每个对局记一行统计
（行数、天凤解析器不认识的事件类型行数、`names` 个数、各类型事件数、开局各数组的长度是否合乎四人麻将等）。
值的类别：字符串 s:<原文>（原文超过 12 字节记 s:<long>）；整数 i:0..i:9、i:10-99、i:100+、i:neg；
true/false/null 记 l:<原文>；数组 a:<个数>，数组的数组再加 [各子数组长度]；对象 o。
consumed、ura_markers、tehais 里的字符串元素另记一条，键名后加 []，类别 s:<牌名>。
清点本身不会把任何昵称写进表里：`names` 数组只记个数，字符串元素不记。
run_pack 用本模块只做一件事：不能进批量重放的成员（解析失败的）按 names 个数与未知事件数分类（不是四人局、含未知事件类型、其他）；
两种流格式的区分在 parse_x.detect_format，不在这里。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from riichiskill.replay.parse import T_END_GAME, T_END_KYOKU, T_START_GAME, T_START_KYOKU, _type_id  # noqa: F401

TAB_CAP = 1 << 14
TXT_LEN = 96
TOK_COLS = 10
MAX_TOK = 32
KEY_MAX = 24
DESC_STR_MAX = 12

# 每个对局一行的统计列
G_LINES = 0           # 非空行数
G_UNKNOWN = 1         # 天凤解析器不认识的事件类型的行数
G_NAMES = 2           # 第一个 start_game 里 names 数组的长度（没有为 -1）
G_N_START_GAME = 3
G_N_START_KYOKU = 4
G_BAD_SCORES = 5      # start_kyoku 里 scores 个数不是 4 的行数
G_BAD_TEHAIS = 6      # start_kyoku 里 tehais 不是 4 组 × 13 张的行数（第二种流格式的庄家是 14 张，那种格式的每个小局都计一次）
G_BAD_DELTAS = 7      # hora / ryukyoku 里 deltas 个数不是 4 的行数
G_SYNTAX = 8          # 清点器读不懂的行数
G_NKEYS_UNKNOWN = 9   # 天凤解析器按“长度加首字母”会认错的键的行数（由 Python 端另算，这里留空）
G_T0 = 10             # 之后 17 列：按天凤解析器的类型编号分类的行数
G_NT = 17
G_LEN = G_T0 + G_NT
# G_T0 + 序号：序号 0 = 不认识，1..12 = EV_TSUMO..EV_RYUKYOKU，13 = start_game，14 = start_kyoku，15 = end_kyoku，16 = end_game
TYPE_SLOT_NAMES = ["unknown", "tsumo", "dahai", "chi", "pon", "daiminkan", "ankan", "kakan", "reach",
                   "reach_accepted", "dora", "hora", "ryukyoku", "start_game", "start_kyoku", "end_kyoku", "end_game"]

_LIT_TYPE = np.array(list(b"type"), dtype=np.uint8)
_LIT_NAMES = np.array(list(b"names"), dtype=np.uint8)
_LIT_SCORES = np.array(list(b"scores"), dtype=np.uint8)
_LIT_TEHAIS = np.array(list(b"tehais"), dtype=np.uint8)
_LIT_DELTAS = np.array(list(b"deltas"), dtype=np.uint8)
_LIT_CONSUMED = np.array(list(b"consumed"), dtype=np.uint8)
_LIT_URA = np.array(list(b"ura_markers"), dtype=np.uint8)
# 只有这三个键的字符串值（牌名、风）会按原文记进表里；其余键的字符串值只记长度，免得昵称混进清点表
_LIT_PAI = np.array(list(b"pai"), dtype=np.uint8)
_LIT_DORA_MARKER = np.array(list(b"dora_marker"), dtype=np.uint8)
_LIT_BAKAZE = np.array(list(b"bakaze"), dtype=np.uint8)


@njit(cache=True)
def _tidx(tid):
    if tid >= 1 and tid <= 12:
        return tid
    if tid >= 20 and tid <= 23:
        return tid - 7
    return 0


@njit(cache=True)
def _ws(buf, p, q):
    while p < q and (buf[p] == 32 or buf[p] == 9 or buf[p] == 13):
        p += 1
    return p


@njit(cache=True)
def _eq(buf, s, e, lit):
    if e - s != lit.shape[0]:
        return False
    for i in range(lit.shape[0]):
        if buf[s + i] != lit[i]:
            return False
    return True


@njit(cache=True)
def _fnv(tmp, n):
    h = np.int64(-3750763034362895579)
    for i in range(n):
        h = (h ^ np.int64(tmp[i])) * np.int64(1099511628211)
    return h


@njit(cache=True)
def _insert(tab_txt, tab_cnt, tab_len, tmp, n, ovf):
    if n > TXT_LEN:
        ovf[1] += 1
        return
    cap = tab_len.shape[0]
    h = _fnv(tmp, n)
    i = (h & np.int64(0x7FFFFFFFFFFFFFFF)) % cap
    for _ in range(cap):
        L = tab_len[i]
        if L == 0:
            tab_len[i] = n
            for j in range(n):
                tab_txt[i, j] = tmp[j]
            tab_cnt[i] = 1
            return
        if L == n:
            same = True
            for j in range(n):
                if tab_txt[i, j] != tmp[j]:
                    same = False
                    break
            if same:
                tab_cnt[i] += 1
                return
        i += 1
        if i >= cap:
            i = 0
    ovf[0] += 1


@njit(cache=True)
def _put_uint(tmp, n, v):
    """把非负整数的十进制写进 tmp[n:]，返回新的 n。"""
    if v == 0:
        tmp[n] = 48
        return n + 1
    d = 1
    t = v
    while t >= 10:
        t //= 10
        d *= 10
    while d > 0:
        tmp[n] = 48 + (v // d) % 10
        n += 1
        d //= 10
    return n


@njit(cache=True)
def _scan_array(buf, p, q, tok, nt):
    """buf[p] 是 '['。成功返回数组之后的位置，出错返回 -1。
    写 tok[nt, 2:4] = 区间（含括号），tok[nt, 4] = 4，tok[nt, 5] = 顶层元素个数，tok[nt, 6:10] = 前四个子数组的长度（没有为 -1）。"""
    vs = p
    i = p + 1
    depth = 1
    n = 0
    nsub = 0
    sub = 0
    for k in range(4):
        tok[nt, 6 + k] = -1
    while i < q:
        c = buf[i]
        if c == 34:
            if depth == 1:
                n += 1
            elif depth == 2:
                sub += 1
            i += 1
            while i < q and buf[i] != 34:
                if buf[i] == 92:
                    i += 1
                i += 1
            if i >= q:
                return -1
            i += 1
        elif c == 91 or c == 123:
            depth += 1
            if depth == 2:
                n += 1
                sub = 0
            i += 1
        elif c == 93 or c == 125:
            depth -= 1
            if depth == 1:
                if nsub < 4:
                    tok[nt, 6 + nsub] = sub
                nsub += 1
            if depth == 0:
                tok[nt, 2] = vs
                tok[nt, 3] = i + 1
                tok[nt, 4] = 4
                tok[nt, 5] = n
                return i + 1
            i += 1
        elif c == 44 or c == 32 or c == 9 or c == 13:
            i += 1
        else:
            if depth == 1:
                n += 1
            elif depth == 2:
                sub += 1
            while i < q and buf[i] != 44 and buf[i] != 93 and buf[i] != 125 and buf[i] != 32:
                i += 1
    return -1


@njit(cache=True)
def _skip_object(buf, p, q):
    """buf[p] 是 '{'。返回对象之后的位置，出错 -1。"""
    depth = 0
    i = p
    while i < q:
        c = buf[i]
        if c == 34:
            i += 1
            while i < q and buf[i] != 34:
                if buf[i] == 92:
                    i += 1
                i += 1
            if i >= q:
                return -1
            i += 1
            continue
        if c == 123 or c == 91:
            depth += 1
        elif c == 125 or c == 93:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


@njit(cache=True)
def _desc(buf, tok, i, tmp, n, exact):
    """把第 i 个令牌的值类别写进 tmp[n:]，返回新的 n。exact 为真时字符串值按原文记（限牌名、风），否则只记长度。"""
    kind = tok[i, 4]
    if kind == 1:
        tmp[n] = 115
        tmp[n + 1] = 58
        n += 2
        L = tok[i, 3] - tok[i, 2]
        if exact and L <= DESC_STR_MAX:
            for j in range(L):
                tmp[n + j] = buf[tok[i, 2] + j]
            return n + L
        tmp[n] = 108
        tmp[n + 1] = 101
        tmp[n + 2] = 110
        n += 3
        if L > 99:
            tmp[n] = 49
            tmp[n + 1] = 48
            tmp[n + 2] = 48
            tmp[n + 3] = 43
            return n + 4
        return _put_uint(tmp, n, L)
    if kind == 2:
        tmp[n] = 105
        tmp[n + 1] = 58
        n += 2
        v = tok[i, 5]
        if v < 0:
            tmp[n] = 110
            tmp[n + 1] = 101
            tmp[n + 2] = 103
            return n + 3
        if v <= 9:
            tmp[n] = 48 + v
            return n + 1
        if v <= 99:
            tmp[n] = 49
            tmp[n + 1] = 48
            tmp[n + 2] = 45
            tmp[n + 3] = 57
            tmp[n + 4] = 57
            return n + 5
        tmp[n] = 49
        tmp[n + 1] = 48
        tmp[n + 2] = 48
        tmp[n + 3] = 43
        return n + 4
    if kind == 3:
        tmp[n] = 108
        tmp[n + 1] = 58
        n += 2
        L = tok[i, 3] - tok[i, 2]
        if L > 6:
            L = 6
        for j in range(L):
            tmp[n + j] = buf[tok[i, 2] + j]
        return n + L
    if kind == 4:
        tmp[n] = 97
        tmp[n + 1] = 58
        n += 2
        c = tok[i, 5]
        if c > 99:
            tmp[n] = 49
            tmp[n + 1] = 48
            tmp[n + 2] = 48
            tmp[n + 3] = 43
            n += 4
        else:
            n = _put_uint(tmp, n, c)
        if tok[i, 6] >= 0:
            tmp[n] = 91
            n += 1
            for k in range(4):
                if tok[i, 6 + k] < 0:
                    break
                if k > 0:
                    tmp[n] = 44
                    n += 1
                n = _put_uint(tmp, n, tok[i, 6 + k])
            tmp[n] = 93
            n += 1
        return n
    tmp[n] = 111
    return n + 1


@njit(cache=True)
def _scan_line(buf, p, q, tok, tmp, tab_txt, tab_cnt, tab_len, ovf, gr, rec):
    """清点一行。返回 0 成功，1 读不懂。"""
    p = _ws(buf, p, q)
    if p >= q or buf[p] != 123:
        return 1
    p += 1
    nt = 0
    ts = -1
    te = -1
    while True:
        p = _ws(buf, p, q)
        if p >= q:
            return 1
        c = buf[p]
        if c == 125:
            break
        if c == 44:
            p += 1
            continue
        if c != 34:
            return 1
        ks = p + 1
        ke = ks
        while ke < q and buf[ke] != 34:
            if buf[ke] == 92:
                ke += 1
            ke += 1
        if ke >= q:
            return 1
        p = _ws(buf, ke + 1, q)
        if p >= q or buf[p] != 58:
            return 1
        p = _ws(buf, p + 1, q)
        if p >= q or nt >= MAX_TOK:
            return 1
        tok[nt, 0] = ks
        tok[nt, 1] = ke
        c = buf[p]
        if c == 34:
            vs = p + 1
            ve = vs
            while ve < q and buf[ve] != 34:
                if buf[ve] == 92:
                    ve += 1
                ve += 1
            if ve >= q:
                return 1
            tok[nt, 2] = vs
            tok[nt, 3] = ve
            tok[nt, 4] = 1
            p = ve + 1
        elif c == 45 or (c >= 48 and c <= 57):
            vs = p
            neg = False
            if c == 45:
                neg = True
                p += 1
            v = 0
            while p < q and buf[p] >= 48 and buf[p] <= 57:
                v = v * 10 + (int(buf[p]) - 48)
                p += 1
            isint = True
            if p < q and (buf[p] == 46 or buf[p] == 101 or buf[p] == 69):
                isint = False
                while p < q and buf[p] != 44 and buf[p] != 125 and buf[p] != 93 and buf[p] != 32:
                    p += 1
            tok[nt, 2] = vs
            tok[nt, 3] = p
            if isint:
                tok[nt, 4] = 2
                tok[nt, 5] = -1 if neg and v > 0 else v
            else:
                tok[nt, 4] = 3
        elif c == 116 or c == 102 or c == 110:
            vs = p
            while p < q and buf[p] >= 97 and buf[p] <= 122:
                p += 1
            tok[nt, 2] = vs
            tok[nt, 3] = p
            tok[nt, 4] = 3
        elif c == 91:
            p = _scan_array(buf, p, q, tok, nt)
            if p < 0:
                return 1
        elif c == 123:
            vs = p
            p = _skip_object(buf, p, q)
            if p < 0:
                return 1
            tok[nt, 2] = vs
            tok[nt, 3] = p
            tok[nt, 4] = 5
        else:
            return 1
        if _eq(buf, ks, ke, _LIT_TYPE) and tok[nt, 4] == 1:
            ts = tok[nt, 2]
            te = tok[nt, 3]
        nt += 1
    gr[G_LINES] += 1
    if ts < 0:
        gr[G_SYNTAX] += 1
        return 1
    tid = _type_id(buf, ts, te)
    gr[G_T0 + _tidx(tid)] += 1
    if tid == 0:
        gr[G_UNKNOWN] += 1
    # 每个对局的统计
    for i in range(nt):
        ks = tok[i, 0]
        ke = tok[i, 1]
        if tid == T_START_GAME and _eq(buf, ks, ke, _LIT_NAMES) and tok[i, 4] == 4 and gr[G_NAMES] < 0:
            gr[G_NAMES] = tok[i, 5]
        elif tid == T_START_KYOKU and _eq(buf, ks, ke, _LIT_SCORES) and tok[i, 4] == 4:
            if tok[i, 5] != 4:
                gr[G_BAD_SCORES] += 1
        elif tid == T_START_KYOKU and _eq(buf, ks, ke, _LIT_TEHAIS):
            ok = tok[i, 4] == 4 and tok[i, 5] == 4
            if ok:
                for k in range(4):
                    if tok[i, 6 + k] != 13:
                        ok = False
            if not ok:
                gr[G_BAD_TEHAIS] += 1
        elif (tid == 11 or tid == 12) and _eq(buf, ks, ke, _LIT_DELTAS):
            if tok[i, 4] != 4 or tok[i, 5] != 4:
                gr[G_BAD_DELTAS] += 1
    if tid == T_START_GAME:
        gr[G_N_START_GAME] += 1
    elif tid == T_START_KYOKU:
        gr[G_N_START_KYOKU] += 1
    if rec == 0:
        return 0
    # 记录 (类型, 键, 类别)
    tn = te - ts
    if tn > KEY_MAX:
        tn = KEY_MAX
    for j in range(tn):
        tmp[j] = buf[ts + j]
    base = tn
    tmp[base] = 0
    tmp[base + 1] = 0
    _insert(tab_txt, tab_cnt, tab_len, tmp, base + 2, ovf)      # 事件数：键为空
    for i in range(nt):
        ks = tok[i, 0]
        ke = tok[i, 1]
        if _eq(buf, ks, ke, _LIT_TYPE):
            continue
        kn = ke - ks
        if kn > KEY_MAX:
            kn = KEY_MAX
        n = base + 1
        for j in range(kn):
            tmp[n + j] = buf[ks + j]
        n += kn
        tmp[n] = 0
        n += 1
        ex = _eq(buf, ks, ke, _LIT_PAI) or _eq(buf, ks, ke, _LIT_DORA_MARKER) or _eq(buf, ks, ke, _LIT_BAKAZE)
        n = _desc(buf, tok, i, tmp, n, ex)
        _insert(tab_txt, tab_cnt, tab_len, tmp, n, ovf)
        # 字符串元素另记
        if tok[i, 4] == 4 and (_eq(buf, ks, ke, _LIT_CONSUMED) or _eq(buf, ks, ke, _LIT_URA)
                               or _eq(buf, ks, ke, _LIT_TEHAIS)):
            a = tok[i, 2] + 1
            b = tok[i, 3] - 1
            while a < b:
                if buf[a] == 34:
                    s = a + 1
                    e = s
                    while e < b and buf[e] != 34:
                        e += 1
                    n = base + 1
                    for j in range(kn):
                        tmp[n + j] = buf[ks + j]
                    n += kn
                    tmp[n] = 91
                    tmp[n + 1] = 93
                    tmp[n + 2] = 0
                    tmp[n + 3] = 115
                    tmp[n + 4] = 58
                    n += 5
                    L = e - s
                    if L > DESC_STR_MAX:
                        L = DESC_STR_MAX
                    for j in range(L):
                        tmp[n + j] = buf[s + j]
                    n += L
                    _insert(tab_txt, tab_cnt, tab_len, tmp, n, ovf)
                    a = e + 1
                else:
                    a += 1
    return 0


@njit(cache=True)
def scan_batch(buf, offs, ngames, tok, tmp, tab_txt, tab_cnt, tab_len, ovf, gout, rec):
    """buf[offs[g]:offs[g+1]] 是第 g 个对局；gout[g] 是它的统计行（调用者先清零，并把 G_NAMES 设为 -1）。
    rec = 0 时只算每局统计，不写表（给分类用）。"""
    for g in range(ngames):
        gr = gout[g]
        p = offs[g]
        hi = offs[g + 1]
        while p < hi:
            q = p
            while q < hi and buf[q] != 10:
                q += 1
            if _ws(buf, p, q) < q:
                err = _scan_line(buf, p, q, tok, tmp, tab_txt, tab_cnt, tab_len, ovf, gr, rec)
                if err != 0:
                    gr[G_SYNTAX] += 1
            p = q + 1


class ScanTable:
    """清点表：一个进程一份，可相加、可存盘。"""

    def __init__(self, cap: int = TAB_CAP):
        self.txt = np.zeros((cap, TXT_LEN), np.uint8)
        self.cnt = np.zeros(cap, np.int64)
        self.len = np.zeros(cap, np.int32)
        self.ovf = np.zeros(4, np.int64)
        self.tok = np.zeros((MAX_TOK, TOK_COLS), np.int64)
        self.tmp = np.zeros(TXT_LEN + 64, np.uint8)

    def entries(self) -> list[tuple[str, str, str, int]]:
        out = []
        for i in np.nonzero(self.len)[0]:
            raw = bytes(self.txt[i, :self.len[i]])
            parts = raw.split(b"\0")
            t = parts[0].decode("utf-8", "replace")
            k = parts[1].decode("utf-8", "replace") if len(parts) > 1 else ""
            d = parts[2].decode("utf-8", "replace") if len(parts) > 2 else ""
            out.append((t, k, d, int(self.cnt[i])))
        out.sort()
        return out


def merge_entries(parts: list[list[tuple[str, str, str, int]]]) -> dict[tuple[str, str, str], int]:
    tot: dict[tuple[str, str, str], int] = {}
    for ents in parts:
        for t, k, d, c in ents:
            tot[(t, k, d)] = tot.get((t, k, d), 0) + c
    return tot
