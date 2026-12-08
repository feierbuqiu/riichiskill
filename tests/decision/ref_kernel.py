"""座位级计数内核的独立参考实现（纯 Python，按 schema.py 里的定义逐条写，不看内核代码）。

输入与内核相同的数组（一批半庄的事件、副露、小局头、feats 的 16 位字、开局状态字、听牌面、宝牌数），
输出每个 (半庄, 座位) 一个 {列名: 数}。只用来在测试里核对内核，速度不重要。
"""
from __future__ import annotations

from collections import Counter, defaultdict

from riichiskill.decision import schema as S
from riichiskill.replay import consts as RC
from riichiskill.tiles import to34

ITEM_COLS = {
    "n_kyoku": ("n_kyoku", "n_kyoku_oya", "n_kyoku_s", "n_kyoku_r{}"),
    "agari": ("agari", "agari_oya", "agari_s", "agari_r{}"),
    "houju": ("houju", "houju_oya", "houju_s", "houju_r{}"),
    "riichi_ok": ("riichi_ok", "riichi_ok_oya", "riichi_ok_s", "riichi_ok_r{}"),
    "fuuro": ("fuuro_kyoku", "fuuro_oya", "fuuro_s", "fuuro_r{}"),
}


def sh_of(w: int) -> int:
    return (int(w) & 15) - 1


def eff_of(w: int) -> int:
    return (int(w) >> 4) & 127


def ref_kyoku(hdr, ev, meld, dense, start, mk, dr, out):
    """hdr 等已经是这一批自己的下标。out：四个 defaultdict(int)。"""
    bad = hdr[RC.KH_ERR] != 0 or any(int(start[s]) == 0xFFFF for s in range(4))
    if bad:
        for a in range(4):
            out[a]["n_skip"] += 1
        return
    oya, honba = int(hdr[RC.KH_OYA]), int(hdr[RC.KH_HONBA])
    south = int(hdr[RC.KH_BAKAZE]) >= 1
    score = [int(hdr[RC.KH_SCORE0 + a]) for a in range(4)]
    rank = [1 + sum(1 for q in range(4) if q != a and (score[q] > score[a] or (score[q] == score[a] and q < a)))
            for a in range(4)]

    def bump(a, item):
        names = ITEM_COLS[item]
        out[a][names[0]] += 1
        if a == oya:
            out[a][names[1]] += 1
        if south:
            out[a][names[2]] += 1
        out[a][names[3].format(rank[a])] += 1

    hand = [Counter(to34(int(hdr[RC.KH_TEHAI0 + 13 * a + j])) for j in range(13)) for a in range(4)]
    pub = Counter()
    pub[to34(int(hdr[RC.KH_DORA]))] += 1
    river = [set() for _ in range(4)]
    safe = [set() for _ in range(4)]
    ndisc = [0] * 4
    nopen = [0] * 4
    reach = [0] * 4
    st13 = [sh_of(start[a]) for a in range(4)]       # 最近一个 13−3m 枚状态的向听数
    st14 = [None] * 4                                # 当前 14−3m 枚状态的向听数（打牌前）
    pend = [False] * 4                               # 立直机会待结算
    pend_ctx = [0] * 4
    n_dec = [0] * 4
    last_cell = [None] * 4
    first_t = [[0 if st13[a] <= k else None for k in range(4)] for a in range(4)]
    fuuro_done = [False] * 4
    houju_done = [False] * 4
    tsumoed_done = [False] * 4
    vsr = [False] * 4
    declared = [False] * 4
    wall, rin = 70, False
    nhora = 0
    mi = int(hdr[RC.KH_MELD_LO])
    for a in range(4):
        bump(a, "n_kyoku")
    for i in range(int(hdr[RC.KH_EV_LO]), int(hdr[RC.KH_EV_HI])):
        t, a, tile, extra = (int(v) for v in ev[i])
        o = out[a] if a < 4 else None
        if t == RC.EV_TSUMO:
            hand[a][to34(tile)] += 1
            if rin:
                rin = False
            else:
                wall -= 1
            st14[a] = sh_of(dense[i][a])
            pend[a] = False
            if reach[a] == 0 and nopen[a] == 0 and st14[a] == 0 and score[a] >= 1000 and wall >= 4:
                pend[a] = True
                pend_ctx[a] = 1 if any(reach[q] >= 1 for q in range(4) if q != a) else 0
        elif t == RC.EV_DAHAI:
            tt = to34(tile)
            w = int(dense[i][a])
            after = sh_of(w)
            ctx = 1 if any(reach[q] == 2 for q in range(4) if q != a) else 0
            last_cell[a] = None
            if reach[a] == 0 and st14[a] is not None and st14[a] >= 0:
                shb = min(st14[a], 2)
                pre = f"dg_c{ctx}_{'mo'[1 if nopen[a] > 0 else 0]}_s{shb}_"
                o[pre + "n"] += 1
                d = after - st14[a]
                if d == 0:
                    o[pre + "keep"] += 1
                elif d == 1:
                    o[pre + "b1"] += 1
                elif d >= 2:
                    o[pre + "b2"] += 1
                else:
                    o["dg_neg"] += 1
                if ctx == 1:
                    riichi_players = [q for q in range(4) if q != a and reach[q] == 2]
                    if any(tt not in river[q] for q in riichi_players):
                        o[pre + "ns"] += 1
                    if any(tt not in river[q] and tt not in safe[q] for q in riichi_players):
                        o[pre + "nse"] += 1
                last_cell[a] = pre
            decl_now = reach[a] == 1
            if pend[a]:
                o["rdec_n"] += 1
                o["rdec_do"] += int(decl_now)
                n_dec[a] += 1
                if n_dec[a] == 1:
                    o["rdec1_n"] += 1
                    o["rdec1_do"] += int(decl_now)
                key = "rdec_c0" if pend_ctx[a] == 0 else "rdec_c1"
                o[key + "_n"] += 1
                o[key + "_do"] += int(decl_now)
                pend[a] = False
            elif decl_now:
                o["rdec_miss"] += 1
            hand[a][tt] -= 1
            pub[tt] += 1
            river[a].add(tt)
            for q in range(4):
                if q != a and reach[q] == 2:
                    safe[q].add(tt)
            ndisc[a] += 1
            turn = ndisc[a]
            st13[a] = after
            st14[a] = None
            if turn in (6, 9, 12):
                p = f"sh{turn}_"
                o[p + "n"] += 1
                o[p + "sum"] += after
                o[p + "le0"] += int(after <= 0)
                o[p + "le1"] += int(after <= 1)
                o[p + "eff"] += eff_of(w)
                o[p + "open"] += int(nopen[a] > 0)
            for k in range(4):
                if after <= k and first_t[a][k] is None:
                    first_t[a][k] = turn
            if decl_now:
                if any(reach[q] >= 1 for q in range(4) if q != a):
                    o["rch_chase"] += 1
                else:
                    o["rch_first"] += 1
                o["rch_turn_sum"] += turn
                if after == 0:
                    o["rch_wait_n"] += 1
                    o["rch_wait_sum"] += eff_of(w)
                    m = int(mk[i][a])
                    o["rch_wait_self_sum"] += sum(max(4 - pub[x] - hand[a][x], 0) for x in range(34) if (m >> x) & 1)
                o["rch_dora_sum"] += int(dr[i][a])
                if (w >> 12) & 1 or (w >> 13) & 1:
                    o["rch_furiten"] += 1
        elif t in (RC.EV_CHI, RC.EV_PON, RC.EV_DAIMINKAN):
            w = int(dense[i][a])
            ncons = 3 if t == RC.EV_DAIMINKAN else 2
            for j in range(ncons):
                x = to34(int(meld[mi][4 + j]))
                hand[a][x] -= 1
                pub[x] += 1
            mi += 1
            nopen[a] += 1
            before = st13[a]
            o["call_n"] += 1
            o[{RC.EV_CHI: "call_chi", RC.EV_PON: "call_pon", RC.EV_DAIMINKAN: "call_dkan"}[t]] += 1
            if not fuuro_done[a]:
                fuuro_done[a] = True
                bump(a, "fuuro")
                o["call_first_turn_sum"] += ndisc[a] + 1
            o["call_sh0" if before <= 0 else "call_sh1" if before == 1 else "call_sh2" if before == 2 else "call_sh3p"] += 1
            if any(reach[q] == 2 for q in range(4) if q != a):
                o["call_vsr"] += 1
            o["call_dora_sum"] += int(dr[i][a])
            pend[a] = False
            last_cell[a] = None
            after = sh_of(w)
            if t != RC.EV_DAIMINKAN:
                o["callcp_n"] += 1
                o["callcp_adv" if after < before else "callcp_flat" if after == before else "callcp_back"] += 1
                st14[a] = after
            else:
                st14[a] = None
                st13[a] = after
                wall -= 1
                rin = True
                for k in range(4):
                    if after <= k and first_t[a][k] is None:
                        first_t[a][k] = ndisc[a]
        elif t in (RC.EV_ANKAN, RC.EV_KAKAN):
            if t == RC.EV_ANKAN:
                for j in range(4):
                    x = to34(int(meld[mi][4 + j]))
                    hand[a][x] -= 1
                    pub[x] += 1
            else:
                x = to34(tile)
                hand[a][x] -= 1
                pub[x] += 1
            mi += 1
            wall -= 1
            rin = True
            o["ankan_n" if t == RC.EV_ANKAN else "kakan_n"] += 1
            pend[a] = False
            last_cell[a] = None
            st14[a] = None
            st13[a] = sh_of(dense[i][a])
            for k in range(4):
                if st13[a] <= k and first_t[a][k] is None:
                    first_t[a][k] = ndisc[a]
        elif t == RC.EV_REACH:
            reach[a] = 1
            declared[a] = True
            o["riichi_decl"] += 1
        elif t == RC.EV_REACH_ACCEPTED:
            reach[a] = 2
            o["riichi_ok"] += 0     # 计数在下面统一做，避免与 bump 重复
            bump(a, "riichi_ok")
            for q in range(4):
                if q != a:
                    vsr[q] = True
        elif t == RC.EV_DORA:
            pub[to34(tile)] += 1
        elif t == RC.EV_HORA:
            loser = extra
            base = RC.KH_H1 if nhora == 0 else RC.KH_H2
            negsum = -sum(int(hdr[base + RC.H_DELTA + q]) for q in range(4) if q != a)
            val = negsum - (300 * honba if (loser == a or nhora == 0) else 0)
            bump(a, "agari")
            o["agari_val_sum"] += val
            o["agari_turn_sum"] += ndisc[a] + 1
            o["agari_tsumo" if loser == a else "agari_ron"] += 1
            if reach[a] == 2:
                o["agari_riichi"] += 1
                o["agari_riichi_val_sum"] += val
                if loser == a:
                    o["agari_riichi_tsumo"] += 1
            elif nopen[a] > 0:
                o["agari_open"] += 1
                o["agari_open_val_sum"] += val
            else:
                o["agari_dama"] += 1
            if loser == a:
                for q in range(4):
                    if q != a and not tsumoed_done[q]:
                        tsumoed_done[q] = True
                        out[q]["tsumoed"] += 1
            else:
                ol = out[loser]
                ol["houju_hora"] += 1
                ol["houju_val_sum"] += val
                ol["houju_to_riichi" if reach[a] == 2 else "houju_to_open" if nopen[a] > 0 else "houju_to_dama"] += 1
                if not houju_done[loser]:
                    houju_done[loser] = True
                    bump(loser, "houju")
                    if reach[loser] == 2:
                        ol["houju_in_riichi"] += 1
                    if nopen[loser] > 0:
                        ol["fuuro_houju"] += 1
                    if any(reach[q] == 2 for q in range(4) if q != loser):
                        ol["houju_vsr"] += 1
                        if not declared[loser]:
                            ol["houju_vsr_nr"] += 1
                    if last_cell[loser] is not None:
                        ol[last_cell[loser] + "dealin"] += 1
            nhora += 1
        elif t == RC.EV_RYUKYOKU:
            if int(hdr[RC.KH_RESULT]) == RC.RES_EXHAUSTIVE:
                for s in range(4):
                    out[s]["ry_n"] += 1
                    w = int(dense[i][s])
                    if sh_of(w) == 0 and ((w >> 11) & 1) == 0:
                        out[s]["ry_tenpai"] += 1
    # 小局收尾
    ap = int(hdr[RC.KH_ABORT_PEND])
    for a in range(4):
        if reach[a] == 1 and (ap >> 8) & 1 and (ap >> (4 + a)) & 1:
            bump(a, "riichi_ok")
        o = out[a]
        for k in range(4):
            if first_t[a][k] is not None:
                o[f"t{k}_n"] += 1
                o[f"t{k}_sum"] += first_t[a][k]
                if k >= 1 and first_t[a][k - 1] is not None:
                    o[f"t{k}_sumnx"] += first_t[a][k]
        if vsr[a]:
            o["vsr_kyoku"] += 1
            if not declared[a]:
                o["vsr_kyoku_nr"] += 1
    # riichi_decl 在 EV_REACH 里已计；riichi_ok 的 bump 已含总数


def ref_chunk(ev, meld, kh, dense, start, mk, dr, gk_lo, gk_hi):
    """返回 [半庄][座位] -> defaultdict(int)。"""
    res = []
    for g in range(len(gk_lo)):
        out = [defaultdict(int) for _ in range(4)]
        for k in range(int(gk_lo[g]), int(gk_hi[g])):
            ref_kyoku(kh[k], ev, meld, dense, start[k], mk, dr, out)
        res.append(out)
    return res
