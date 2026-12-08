"""天凤原始牌谱 XML 的逐字节扫描（Numba）：只取牌山核对与里宝分析要用的内容。

和 data/tenhou_xml.py 一样不用会展开实体的 XML 解析器；这里更进一步直接扫字节。不读也不输出玩家名字（UN 标签整个跳过）。

每个 INIT 标签开一个“局行”，之后到下一个 INIT 之前的摸牌（T/U/V/W）、杠（N）、杠宝牌（DORA）、和了（AGARI）、
流局（RYUUKYOKU）、立直成立（REACH step=2）都记在这一行里。第 j 次摸牌是不是岭上牌：紧接在一次杠（N 标签里的
副露编码是大明杠、暗杠或加杠）之后的第一次摸牌是岭上牌，其余是普通摸牌。
"""
from __future__ import annotations

import numpy as np
from numba import njit

# ---------------------------------------------------------------- 局行（kinfo）的列
KI_GAME = 0        # 批内对局序号
KI_IDX = 1         # 局序号（对局内第几个 INIT，0 起）
KI_ROUND = 2       # INIT seed[0]：局序（0 东一局 … 7 南四局，8 起西场）
KI_HONBA = 3       # seed[1]
KI_KYOTAKU = 4     # seed[2]
KI_DICE0 = 5       # seed[3]：牌谱里的骰子（0–5）
KI_DICE1 = 6       # seed[4]
KI_DORA0 = 7       # seed[5]：开局宝牌指示牌的实物编号
KI_OYA = 8
KI_NDRAW = 9       # 普通摸牌次数
KI_NRIN = 10       # 岭上摸牌次数
KI_NKAN = 11       # 杠的次数
KI_NDTAG = 12      # DORA 标签个数
KI_NREACH2 = 13    # 立直成立次数（REACH step=2）
KI_RESULT = 14     # 0 没有结果标签，1 和了，2 流局
KI_RYUTYPE = 15    # 流局类型：0 荒牌（无 type），1 九种九牌 yao9，2 四家立直 reach4，3 三家和 ron3，4 四风连打 kaze4，5 四杠散了 kan4，6 流局满贯 nm，7 其他
KI_NAGARI = 16     # 和了标签个数
KI_DR_LO = 17      # 本局的摸牌行区间 [lo, hi)（批内摸牌数组）
KI_DR_HI = 18
KI_AG = 19         # 两个和了标签，每个 AG_W 列：和了者、放铳者、宝牌指示牌数、里宝指示牌数、此前普通摸牌次数、此前岭上摸牌次数
AG_WHO, AG_FROM, AG_NDORA, AG_NURA, AG_NDRAW, AG_NRIN = 0, 1, 2, 3, 4, 5
AG_W = 6
KI_SCANERR = KI_AG + 2 * AG_W      # 31：扫描时发现的异常位
KI_ERR = KI_SCANERR + 1            # 32：与重建牌山逐项核对的不符位（check.py 填）
KI_NBADDRAW = KI_ERR + 1           # 33：不符的普通摸牌个数
NKI = KI_NBADDRAW + 1              # 34

KI_NAMES = (
    ["game", "idx", "round", "honba", "kyotaku", "dice0", "dice1", "dora0", "oya", "n_draw", "n_rin", "n_kan",
     "n_dtag", "n_reach2", "result", "ryu_type", "n_agari", "dr_lo", "dr_hi"]
    + [f"ag{j}_{n}" for j in range(2) for n in ("who", "from", "ndora", "nura", "ndraw", "nrin")]
    + ["scan_err", "err", "n_bad_draw"]
)
assert len(KI_NAMES) == NKI

# 扫描异常位（KI_SCANERR）
SE_HAND = 1        # 某家配牌不是 13 枚或缺失
SE_INIT = 2        # INIT 的 seed 属性不是 6 个整数，或缺 oya
SE_DTAG = 4        # DORA 标签多于 4 个
SE_AGARI = 8       # 和了标签多于 2 个
SE_LIST = 16       # 和了标签里的指示牌列表超过 5 枚
SE_TILE = 64       # 有实物编号不在 0..135
SE_DRAWCAP = 128   # 摸牌数组容量不够（该局之后的摸牌被丢弃）

# 对局标志（scan_game 的返回值之一）
GF_DRCAP = 1
GF_KCAP = 2

MAX_K_PER_GAME = 512
MAX_D_PER_GAME = 50000


def _pat(s: bytes) -> np.ndarray:
    return np.array(list(s), dtype=np.uint8)


P_INIT = _pat(b"INIT")
P_DORA = _pat(b"DORA")
P_AGARI = _pat(b"AGARI")
P_REACH = _pat(b"REACH")
P_RYUU = _pat(b"RYUUKYOKU")
P_GO = _pat(b"GO")
P_SEED = _pat(b"seed")
P_OYA = _pat(b"oya")
P_HAI = _pat(b"hai")
P_WHO = _pat(b"who")
P_FROMWHO = _pat(b"fromWho")
P_M = _pat(b"m")
P_STEP = _pat(b"step")
P_TYPE = _pat(b"type")
P_DORAHAI = _pat(b"doraHai")
P_DORAURA = _pat(b"doraHaiUra")
P_YAO9 = _pat(b"yao9")
P_REACH4 = _pat(b"reach4")
P_RON3 = _pat(b"ron3")
P_KAZE4 = _pat(b"kaze4")
P_KAN4 = _pat(b"kan4")
P_NM = _pat(b"nm")


@njit(cache=True)
def _eq(b, s, e, pat):
    n = pat.shape[0]
    if e - s != n:
        return False
    for i in range(n):
        if b[s + i] != pat[i]:
            return False
    return True


@njit(cache=True)
def _parse_uint(b, s, e):
    v = 0
    ok = False
    for i in range(s, e):
        c = b[i]
        if c >= 48 and c <= 57:
            v = v * 10 + (np.int64(c) - 48)
            ok = True
        else:
            break
    return v, ok


@njit(cache=True)
def _parse_list(b, s, e, out):
    """逗号分隔的非负整数写进 out（超出容量的只计数）。返回整数个数。"""
    n = 0
    v = 0
    ind = False
    for i in range(s, e):
        c = b[i]
        if c >= 48 and c <= 57:
            v = v * 10 + (np.int64(c) - 48)
            ind = True
        elif c == 44:
            if ind:
                if n < out.shape[0]:
                    out[n] = v
                n += 1
            v = 0
            ind = False
    if ind:
        if n < out.shape[0]:
            out[n] = v
        n += 1
    return n


@njit(cache=True)
def _next_attr(b, q, t):
    """从 q 起在标签体 [q, t) 里取下一个属性：返回 (名起, 名止, 值起, 值止, 新位置)；没有了名起为 −1。"""
    while q < t and (b[q] == 32 or b[q] == 47 or b[q] == 10 or b[q] == 13 or b[q] == 9):
        q += 1
    if q >= t:
        return -1, -1, -1, -1, q
    ns = q
    while q < t and b[q] != 61 and b[q] != 32 and b[q] != 47:
        q += 1
    ne = q
    vs = q
    ve = q
    if q < t and b[q] == 61:
        q += 1
        if q < t and b[q] == 34:
            q += 1
            vs = q
            while q < t and b[q] != 34:
                q += 1
            ve = q
            if q < t:
                q += 1
    return ns, ne, vs, ve, q


@njit(cache=True)
def scan_game(b, s, e, gi, kinfo, kr0, hand, dtag, ag_dora, ag_ura, dr, dn0, tmp6):
    """扫描 b[s:e] 这一个对局。局行从 kinfo[kr0] 起；摸牌从 dr[dn0] 起。
    返回 (局行结束下标, 摸牌结束下标, GO 的 type（没有为 −1）, 对局标志)。"""
    cap_k = kinfo.shape[0]
    cap_d = dr.shape[0]
    kr = kr0 - 1
    dn = dn0
    go_type = -1
    gflags = 0
    pend = False
    p = s
    while p < e:
        if b[p] != 60:
            p += 1
            continue
        t = p + 1
        while t < e and b[t] != 62:
            t += 1
        if t >= e:
            break
        q = p + 1
        ns = q
        while q < t and ((b[q] >= 65 and b[q] <= 90) or (b[q] >= 97 and b[q] <= 122)):
            q += 1
        ne = q
        ds = q
        while q < t and b[q] >= 48 and b[q] <= 57:
            q += 1
        de = q
        nl = ne - ns
        nxt = t + 1
        if nl == 1 and de > ds:
            c = b[ns]
            if c >= 84 and c <= 87:                      # T U V W：摸牌
                if kr >= kr0:
                    tile, _ok = _parse_uint(b, ds, de)
                    if dn < cap_d and dn - dn0 < MAX_D_PER_GAME:
                        dr[dn, 0] = c - 84
                        dr[dn, 1] = tile
                        dr[dn, 2] = 1 if pend else 0
                        dn += 1
                    else:
                        kinfo[kr, KI_SCANERR] |= SE_DRAWCAP
                        gflags |= GF_DRCAP
                    if tile > 135:
                        kinfo[kr, KI_SCANERR] |= SE_TILE
                    if pend:
                        kinfo[kr, KI_NRIN] += 1
                        pend = False
                    else:
                        kinfo[kr, KI_NDRAW] += 1
        elif nl == 1 and de == ds and b[ns] == 78:       # N：鸣牌
            mval = -1
            qq = q
            while True:
                an, ae, av, avE, qq = _next_attr(b, qq, t)
                if an < 0:
                    break
                if _eq(b, an, ae, P_M):
                    mv, ok = _parse_uint(b, av, avE)
                    if ok:
                        mval = mv
            if mval >= 0 and kr >= kr0:
                chi = (mval & 4) != 0
                pon = (not chi) and (mval & 8) != 0
                kakan = (not chi) and (not pon) and (mval & 16) != 0
                nuki = (not chi) and (not pon) and (not kakan) and (mval & 32) != 0
                if kakan or ((not chi) and (not pon) and (not nuki)):
                    kinfo[kr, KI_NKAN] += 1
                    pend = True
        elif nl == 4 and _eq(b, ns, ne, P_INIT):
            if kr >= kr0:
                kinfo[kr, KI_DR_HI] = dn
            kr += 1
            if kr >= cap_k or kr - kr0 >= MAX_K_PER_GAME:
                kr -= 1
                gflags |= GF_KCAP
                break
            for j in range(NKI):
                kinfo[kr, j] = 0
            kinfo[kr, KI_GAME] = gi
            kinfo[kr, KI_IDX] = kr - kr0
            kinfo[kr, KI_DR_LO] = dn
            kinfo[kr, KI_OYA] = -1
            for sset in range(4):
                for j in range(13):
                    hand[kr, sset, j] = -1
            pend = False
            got_hand = 0
            qq = q
            while True:
                an, ae, av, avE, qq = _next_attr(b, qq, t)
                if an < 0:
                    break
                if _eq(b, an, ae, P_SEED):
                    for j in range(6):
                        tmp6[j] = -1
                    n6 = _parse_list(b, av, avE, tmp6)
                    if n6 != 6:
                        kinfo[kr, KI_SCANERR] |= SE_INIT
                    else:
                        kinfo[kr, KI_ROUND] = tmp6[0]
                        kinfo[kr, KI_HONBA] = tmp6[1]
                        kinfo[kr, KI_KYOTAKU] = tmp6[2]
                        kinfo[kr, KI_DICE0] = tmp6[3]
                        kinfo[kr, KI_DICE1] = tmp6[4]
                        kinfo[kr, KI_DORA0] = tmp6[5]
                elif _eq(b, an, ae, P_OYA):
                    ov, ok = _parse_uint(b, av, avE)
                    if ok:
                        kinfo[kr, KI_OYA] = ov
                elif ae - an == 4 and b[an] == 104 and b[an + 1] == 97 and b[an + 2] == 105 and b[an + 3] >= 48 and b[an + 3] <= 51:
                    seat = b[an + 3] - 48
                    n13 = _parse_list(b, av, avE, hand[kr, seat])
                    if n13 == 13:
                        got_hand += 1
                    else:
                        kinfo[kr, KI_SCANERR] |= SE_HAND
            if got_hand != 4:
                kinfo[kr, KI_SCANERR] |= SE_HAND
            if kinfo[kr, KI_OYA] < 0 or kinfo[kr, KI_OYA] > 3:
                kinfo[kr, KI_SCANERR] |= SE_INIT
        elif nl == 4 and _eq(b, ns, ne, P_DORA):
            if kr >= kr0:
                qq = q
                while True:
                    an, ae, av, avE, qq = _next_attr(b, qq, t)
                    if an < 0:
                        break
                    if _eq(b, an, ae, P_HAI):
                        tv, ok = _parse_uint(b, av, avE)
                        if ok:
                            j = kinfo[kr, KI_NDTAG]
                            if j < dtag.shape[1]:
                                dtag[kr, j] = tv
                            else:
                                kinfo[kr, KI_SCANERR] |= SE_DTAG
                            kinfo[kr, KI_NDTAG] = j + 1
        elif nl == 5 and _eq(b, ns, ne, P_AGARI):
            if kr >= kr0:
                j = kinfo[kr, KI_NAGARI]
                kinfo[kr, KI_RESULT] = 1
                kinfo[kr, KI_NAGARI] = j + 1
                if j < 2:
                    base = KI_AG + j * AG_W
                    kinfo[kr, base + AG_NDRAW] = kinfo[kr, KI_NDRAW]
                    kinfo[kr, base + AG_NRIN] = kinfo[kr, KI_NRIN]
                    qq = q
                    while True:
                        an, ae, av, avE, qq = _next_attr(b, qq, t)
                        if an < 0:
                            break
                        if _eq(b, an, ae, P_WHO):
                            v, ok = _parse_uint(b, av, avE)
                            if ok:
                                kinfo[kr, base + AG_WHO] = v
                        elif _eq(b, an, ae, P_FROMWHO):
                            v, ok = _parse_uint(b, av, avE)
                            if ok:
                                kinfo[kr, base + AG_FROM] = v
                        elif _eq(b, an, ae, P_DORAHAI):
                            n5 = _parse_list(b, av, avE, ag_dora[kr, j])
                            kinfo[kr, base + AG_NDORA] = n5
                            if n5 > 5:
                                kinfo[kr, KI_SCANERR] |= SE_LIST
                        elif _eq(b, an, ae, P_DORAURA):
                            n5 = _parse_list(b, av, avE, ag_ura[kr, j])
                            kinfo[kr, base + AG_NURA] = n5
                            if n5 > 5:
                                kinfo[kr, KI_SCANERR] |= SE_LIST
                else:
                    kinfo[kr, KI_SCANERR] |= SE_AGARI
        elif nl == 9 and _eq(b, ns, ne, P_RYUU):
            if kr >= kr0:
                kinfo[kr, KI_RESULT] = 2
                rt = 0
                qq = q
                while True:
                    an, ae, av, avE, qq = _next_attr(b, qq, t)
                    if an < 0:
                        break
                    if _eq(b, an, ae, P_TYPE):
                        if _eq(b, av, avE, P_YAO9):
                            rt = 1
                        elif _eq(b, av, avE, P_REACH4):
                            rt = 2
                        elif _eq(b, av, avE, P_RON3):
                            rt = 3
                        elif _eq(b, av, avE, P_KAZE4):
                            rt = 4
                        elif _eq(b, av, avE, P_KAN4):
                            rt = 5
                        elif _eq(b, av, avE, P_NM):
                            rt = 6
                        else:
                            rt = 7
                kinfo[kr, KI_RYUTYPE] = rt
        elif nl == 5 and _eq(b, ns, ne, P_REACH):
            if kr >= kr0:
                qq = q
                while True:
                    an, ae, av, avE, qq = _next_attr(b, qq, t)
                    if an < 0:
                        break
                    if _eq(b, an, ae, P_STEP):
                        v, ok = _parse_uint(b, av, avE)
                        if ok and v == 2:
                            kinfo[kr, KI_NREACH2] += 1
        elif nl == 2 and _eq(b, ns, ne, P_GO):
            qq = q
            while True:
                an, ae, av, avE, qq = _next_attr(b, qq, t)
                if an < 0:
                    break
                if _eq(b, an, ae, P_TYPE):
                    v, ok = _parse_uint(b, av, avE)
                    if ok and go_type < 0:
                        go_type = v
        p = nxt
    if kr >= kr0:
        kinfo[kr, KI_DR_HI] = dn
    return kr + 1, dn, go_type, gflags
