"""朴素重放：不用 Numba 内核，逐行 json.loads，用字典（Counter）记手牌、副露、牌河，未见牌每次按定义重算。

只做核对用，不求快。它独立于 riichiskill.replay 里的解析器和引擎（只借用事件类型编号、小局头列号这些常数，以及牌名到编号的映射），
把一个对局的 mjai 事件流变成：
  * 每个小局的规范化事件数组 (类型, 座位, 牌, 附加) 与副露数组（杠宝牌指示牌挪到开杠事件的紧后面，规则：同一小局里第 i 个开杠配第 i 个 dora 事件）；
  * 小局头（场风、局数、本场、供托、亲、起始点数、开局宝牌指示牌、四家配牌、和了详情、流局点数）；
  * 处理每个规范化事件之后的状态（四家手牌、副露、牌河里没被鸣走的牌、已翻指示牌、未见牌，以及各标量）；
  * 全部随机节点（开局指示牌、摸牌、岭上牌、杠宝牌指示牌、里宝牌指示牌）的类别、座位、牌、未见牌总数、巡目、状态、他家立直数、未见牌计数。
然后与缓存里读出的 GameArrays（以及引擎对它的重放结果）逐项比较，数出不符的个数。
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from riichiskill.replay import consts as C
from riichiskill.tiles import MJAI_NAMES, MJAI_TO_37

KANS = ("ankan", "daiminkan", "kakan")
RED_BASE = {34: 4, 35: 13, 36: 22}                 # 赤五 -> 对应的普通五
RED_OF = {4: 34, 13: 35, 22: 36}
CODE = {"tsumo": C.EV_TSUMO, "dahai": C.EV_DAHAI, "chi": C.EV_CHI, "pon": C.EV_PON, "daiminkan": C.EV_DAIMINKAN,
        "ankan": C.EV_ANKAN, "kakan": C.EV_KAKAN, "reach": C.EV_REACH, "reach_accepted": C.EV_REACH_ACCEPTED,
        "dora": C.EV_DORA, "hora": C.EV_HORA, "ryukyoku": C.EV_RYUKYOKU}


def t37(s: str) -> int:
    return MJAI_TO_37[s]


def load_lines(data: bytes) -> list[dict]:
    return [json.loads(x) for x in data.decode("utf-8").split("\n") if x.strip()]


def total_counts(aka: bool) -> list[int]:
    c = [4] * 34 + [0, 0, 0]
    if aka:
        for f, r in zip((4, 13, 22), (34, 35, 36)):
            c[f] = 3
            c[r] = 1
    return c


def split_game(lines: list[dict]):
    """-> (start_game 行, [(start_kyoku 行, [事件行...])])。事件行不含 start_kyoku、end_kyoku、end_game。"""
    sg = lines[0]
    assert sg["type"] == "start_game"
    kyokus = []
    cur = None
    for ln in lines[1:]:
        t = ln["type"]
        if t == "start_kyoku":
            cur = (ln, [])
            kyokus.append(cur)
        elif t in ("end_kyoku", "end_game"):
            cur = None
        else:
            cur[1].append(ln)
    return sg, kyokus


def _base(c: int) -> int:
    return RED_BASE.get(c, c)


def convert_b(lines: list[dict]) -> list[dict]:
    """第二种流格式（格式 B）的对局行 -> 标准格式的对局行。纯 Python，逐小局用字典记手牌，与 parse_x 里的转换同义，但另写一遍，
    用来独立核对 parse_x。转换内容：
      * 庄家 14 张里序号最大的一张（赤五记作对应的五，并列取后一张）拿出来，作为庄家的第一个 tsumo（放在小局事件的最前面）；
      * chi / pon / daiminkan 的 target 在 B 里等于 actor：换成上一张舍牌的座位；
      * B 的 kakan（只有 pai）是真正的暗杠：consumed 取该座位手里这个牌种的全部枚数（含赤五），事件名改成 ankan；
      * B 的 ankan（带四张 consumed）是真正的加杠：原碰的三枚作 consumed，四枚里剩下的一张作 pai，事件名改成 kakan；
      * 紧跟在开杠事件（加杠或暗杠）之后的 hora（hora 之间不算），target 换成开杠者。
    点数变动（deltas）与里宝列表在 B 里没有，这里不补。"""
    out = [dict(lines[0])]
    hands: list = []
    melds: list = []
    lastd = -1
    for ln in lines[1:]:
        t = ln["type"]
        if t == "start_kyoku":
            s = dict(ln)
            tehais = [list(x) for x in ln["tehais"]]
            oya = s["oya"]
            h14 = tehais[oya]
            if len(h14) != 14 or any(len(tehais[p]) != 13 for p in range(4) if p != oya):
                raise ValueError("格式 B 的开局应当是庄家 14 张、其余 13 张")
            bases = [_base(t37(x)) for x in h14]
            m = max(bases)
            j = max(i for i, b in enumerate(bases) if b == m)
            first = h14.pop(j)
            s["tehais"] = tehais
            out.append(s)
            out.append({"type": "tsumo", "actor": oya, "pai": first})
            hands = [Counter(t37(x) for x in tehais[p]) for p in range(4)]
            hands[oya][t37(first)] += 1
            melds = [[] for _ in range(4)]
            lastd = -1
            continue
        if t in ("end_kyoku", "end_game"):
            out.append(dict(ln))
            continue
        e = dict(ln)
        a = e.get("actor")
        if t == "tsumo":
            hands[a][t37(e["pai"])] += 1
        elif t == "dahai":
            hands[a][t37(e["pai"])] -= 1
            lastd = a
        elif t in ("chi", "pon", "daiminkan"):
            if e["target"] == a and lastd >= 0:
                e["target"] = lastd
            for c in e["consumed"]:
                hands[a][t37(c)] -= 1
            melds[a].append((t, [t37(e["pai"])] + [t37(c) for c in e["consumed"]]))
        elif t == "kakan":
            b = _base(t37(e["pai"]))
            cons: list[int] = []
            for c in [b] + ([RED_OF[b]] if b in RED_OF else []):
                cons += [c] * hands[a][c]
            cons = cons[:4]
            for c in cons:
                hands[a][c] -= 1
            e = {"type": "ankan", "actor": a, "consumed": [MJAI_NAMES[c] for c in cons]}
        elif t == "ankan":
            cons4 = [t37(c) for c in e["consumed"]]
            hit = None
            for i in range(len(melds[a]) - 1, -1, -1):
                kind, tiles = melds[a][i]
                if kind == "pon" and _base(tiles[0]) == _base(cons4[0]):
                    hit = i
                    break
            if hit is None:
                raise ValueError("B 的 ankan 没有对应的碰")
            tiles = melds[a][hit][1]
            rest = Counter(cons4) - Counter(tiles)
            if sum(rest.values()) != 1:
                raise ValueError("B 的 ankan 的四张牌里扣掉原碰的三枚后不是剩一张")
            added = next(iter(rest))
            hands[a][added] -= 1
            melds[a][hit] = ("kakan", tiles + [added])
            e = {"type": "kakan", "actor": a, "pai": MJAI_NAMES[added], "consumed": [MJAI_NAMES[c] for c in tiles]}
        elif t == "hora":
            j = len(out) - 1
            while j >= 0 and out[j]["type"] == "hora":
                j -= 1
            if j >= 0 and out[j]["type"] in ("kakan", "ankan"):
                e["target"] = out[j]["actor"]
        out.append(e)
    return out


def merge_triple(events: list[dict], variant: int):
    """三家和了：第三个 hora 的点数变动并入第二个 hora，第三个 hora 不进事件流。
    variant = 0：保留第一、第二家；variant = 1：第二个 hora 的 actor 改成第三家（保留第一、第三家）；
    variant = 2（正式处理）：只有“第一、第二家的立直都没有成立（第三个 hora 之前没有他们的 reach_accepted）、第三家的立直成立了”时
    同 variant = 1，其余同 variant = 0。
    返回 (事件列表, 是否合并过)。多于三个 hora 的小局抛 ValueError。"""
    idx = [i for i, e in enumerate(events) if e["type"] == "hora"]
    if len(idx) < 3:
        return events, False
    if len(idx) > 3:
        raise ValueError("hora 事件多于三个")
    ev = [dict(e) for e in events]
    i1, i2, i3 = idx
    swap = variant == 1
    if variant == 2:
        accepted = {e["actor"] for e in events[:i3] if e["type"] == "reach_accepted"}
        swap = (events[i1]["actor"] not in accepted and events[i2]["actor"] not in accepted
                and events[i3]["actor"] in accepted)
    if "deltas" in ev[i2] and "deltas" in ev[i3]:
        ev[i2]["deltas"] = [x + y for x, y in zip(ev[i2]["deltas"], ev[i3]["deltas"])]
    if swap:
        ev[i2]["actor"] = ev[i3]["actor"]
    del ev[i3]
    return ev, True


def normalize(events: list[dict]):
    """杠宝牌指示牌挪位。返回 (规范化事件列表 [(dict, between)], 未配对的杠数)。
    dora 事件按出现次序配开杠事件（暗杠、大明杠、加杠，按出现次序）。between = 原流里两者之间隔了几个事件。"""
    kan_idx = [i for i, e in enumerate(events) if e["type"] in KANS]
    dora_idx = [i for i, e in enumerate(events) if e["type"] == "dora"]
    if len(dora_idx) > len(kan_idx):
        raise ValueError("dora 事件多于开杠事件")
    pair = dict(zip(kan_idx, dora_idx))
    out = []
    for i, e in enumerate(events):
        if e["type"] == "dora":
            continue
        out.append((e, None))
        if i in pair:
            d = events[pair[i]]
            out.append(({"type": "dora", "dora_marker": d["dora_marker"], "actor": e["actor"]}, pair[i] - i - 1))
    return out, len(kan_idx) - len(dora_idx)


def event_rows(norm):
    """规范化事件 -> (事件数组 (n,4) uint8, 副露数组 (m,8) uint8)。"""
    ev, mel = [], []
    for e, between in norm:
        t = e["type"]
        c = CODE[t]
        if t == "tsumo":
            ev.append((c, e["actor"], t37(e["pai"]), 0))
        elif t == "dahai":
            ev.append((c, e["actor"], t37(e["pai"]), int(e["tsumogiri"])))
        elif t in ("chi", "pon", "daiminkan"):
            cons = [t37(x) for x in e["consumed"]]
            ev.append((c, e["actor"], t37(e["pai"]), e["target"]))
            mel.append((c, e["actor"], e["target"], t37(e["pai"])) + tuple(cons + [255] * (4 - len(cons))))
        elif t == "ankan":
            cons = [t37(x) for x in e["consumed"]]
            ev.append((c, e["actor"], cons[0], 0))
            mel.append((c, e["actor"], e["actor"], 255) + tuple(cons))
        elif t == "kakan":
            cons = [t37(x) for x in e["consumed"]]
            ev.append((c, e["actor"], t37(e["pai"]), 0))
            mel.append((c, e["actor"], e["actor"], t37(e["pai"])) + tuple(cons + [255] * (4 - len(cons))))
        elif t in ("reach", "reach_accepted"):
            ev.append((c, e["actor"], 255, 0))
        elif t == "dora":
            ev.append((c, e["actor"], t37(e["dora_marker"]), min(255, between)))
        elif t == "hora":
            ev.append((c, e["actor"], 255, e["target"]))
        elif t == "ryukyoku":
            ev.append((c, 255, 255, 0))
    return np.array(ev, np.uint8).reshape(-1, 4), np.array(mel, np.uint8).reshape(-1, 8)


class NaiveKyoku:
    """一个小局的朴素状态机。"""

    def __init__(self, start: dict, aka: bool):
        self.total = total_counts(aka)
        self.hands = [Counter(t37(x) for x in start["tehais"][p]) for p in range(4)]
        self.meld_tiles = [Counter() for _ in range(4)]
        self.melds = [[] for _ in range(4)]            # (kind, 来源座位, [牌...])
        self.river = [[] for _ in range(4)]            # [牌, 摸切, 被鸣走]
        self.ind = Counter()
        self.wall = 70
        self.ndora = 0
        self.nkan = 0
        self.pending = 0
        self.scores = list(start["scores"])
        self.kyotaku = start["kyotaku"]
        self.reach = [0, 0, 0, 0]
        self.nopen = [0, 0, 0, 0]                     # 吃、碰、大明杠的次数（加杠不减，暗杠不算）
        self.nreachacc = 0
        self.lastd = None
        self.nodes: list[dict] = []
        self.ura_done = False
        self.aka = aka
        self.start = start

    def unseen(self, extra: Counter | None = None) -> list[int]:
        n = list(self.total)
        for p in range(4):
            for c, k in self.hands[p].items():
                n[c] -= k
            for c, k in self.meld_tiles[p].items():
                n[c] -= k
            for tile, _tg, called in self.river[p]:
                if not called:
                    n[tile] -= 1
        for c, k in self.ind.items():
            n[c] -= k
        if extra:
            for c, k in extra.items():
                n[c] -= k
        return n

    def node(self, kind: int, seat: int, tile: int, ev: int, sub: int = 0, n: list[int] | None = None) -> None:
        n = self.unseen() if n is None else n
        turn = pst = nr = 0
        if kind in (C.NK_DRAW, C.NK_RINSHAN, C.NK_KAN_DORA) and 0 <= seat < 4:
            turn = len(self.river[seat]) + 1
            if self.reach[seat] >= 1:
                pst = 1
            elif self.nopen[seat] > 0:
                pst = 2
            nr = min(2, sum(1 for q in range(4) if q != seat and self.reach[q] >= 1))
        self.nodes.append(dict(kind=kind, seat=seat, tile=tile, total=sum(n), turn=turn, pstate=pst, nreach=nr,
                               ev=ev, sub=sub, n=np.array(n, np.int64)))

    def state(self) -> dict:
        hand = np.zeros((4, 37), np.int64)
        meld = np.zeros((4, 37), np.int64)
        river = np.zeros((4, 37), np.int64)
        ind = np.zeros(37, np.int64)
        for p in range(4):
            for c, k in self.hands[p].items():
                hand[p, c] = k
            for c, k in self.meld_tiles[p].items():
                meld[p, c] = k
            for tile, _tg, called in self.river[p]:
                if not called:
                    river[p, tile] += 1
        for c, k in self.ind.items():
            ind[c] = k
        return dict(hand=hand, meld=meld, river=river, ind=ind, n=np.array(self.unseen(), np.int64), wall=self.wall,
                    ndora=self.ndora, nkan=self.nkan, pending=self.pending, scores=list(self.scores),
                    reach=list(self.reach), kyotaku=self.kyotaku, nreachacc=self.nreachacc,
                    ndisc=[len(self.river[p]) for p in range(4)], nmeld=[len(self.melds[p]) for p in range(4)],
                    nopen=list(self.nopen))

    def apply(self, e: dict, rel: int, hora_count: int) -> None:
        t = e["type"]
        if t == "tsumo":
            a = e["actor"]
            tile = t37(e["pai"])
            rin = self.pending == 1
            self.node(C.NK_RINSHAN if rin else C.NK_DRAW, a, tile, rel)
            if self.unseen()[tile] <= 0:
                raise ValueError("摸到的牌没有未见枚数")
            self.hands[a][tile] += 1
            if rin:
                self.pending = 0
            else:
                self.wall -= 1
            self.lastd = None
        elif t == "dahai":
            a = e["actor"]
            tile = t37(e["pai"])
            if self.hands[a][tile] <= 0:
                raise ValueError("打出的牌不在手里")
            self.hands[a][tile] -= 1
            self.river[a].append([tile, int(e["tsumogiri"]), 0])
            self.lastd = (a, tile, len(self.river[a]) - 1)
        elif t in ("chi", "pon", "daiminkan"):
            a, x = e["actor"], e["target"]
            pai = t37(e["pai"])
            cons = [t37(c) for c in e["consumed"]]
            if self.lastd is None or self.lastd[0] != x or self.lastd[1] != pai:
                raise ValueError("被鸣的牌不是上一张舍牌")
            for c in cons:
                self.hands[a][c] -= 1
                if self.hands[a][c] < 0:
                    raise ValueError("副露用的牌不在手里")
                self.meld_tiles[a][c] += 1
            self.meld_tiles[a][pai] += 1
            self.river[x][self.lastd[2]][2] = 1
            self.melds[a].append((t, x, [pai] + cons))
            self.nopen[a] += 1
            self.lastd = None
            if t == "daiminkan":
                self.nkan += 1
                self.wall -= 1
                self.pending = 1
        elif t == "ankan":
            a = e["actor"]
            cons = [t37(c) for c in e["consumed"]]
            for c in cons:
                self.hands[a][c] -= 1
                if self.hands[a][c] < 0:
                    raise ValueError("暗杠用的牌不在手里")
                self.meld_tiles[a][c] += 1
            self.melds[a].append(("ankan", a, cons))
            self.nkan += 1
            self.wall -= 1
            self.pending = 1
        elif t == "kakan":
            a = e["actor"]
            pai = t37(e["pai"])
            cons = sorted(t37(c) for c in e["consumed"])
            hit = [i for i, m in enumerate(self.melds[a]) if m[0] == "pon" and sorted(m[2]) == cons]
            if not hit:
                raise ValueError("加杠没有对应的碰")
            i = hit[-1]
            if self.hands[a][pai] <= 0:
                raise ValueError("加杠的牌不在手里")
            self.hands[a][pai] -= 1
            self.meld_tiles[a][pai] += 1
            kind, frm, tiles = self.melds[a][i]
            self.melds[a][i] = ("kakan", frm, tiles + [pai])
            self.nkan += 1
            self.wall -= 1
            self.pending = 1
        elif t == "reach":
            self.reach[e["actor"]] = 1
        elif t == "reach_accepted":
            a = e["actor"]
            self.reach[a] = 2
            self.scores[a] -= 1000
            self.kyotaku += 1
            self.nreachacc += 1
        elif t == "dora":
            tile = t37(e["dora_marker"])
            self.node(C.NK_KAN_DORA, e["actor"], tile, rel)
            self.ind[tile] += 1
            self.ndora += 1
        elif t == "hora":
            if e.get("ura_markers") and not self.ura_done:
                n = self.unseen()
                for j, u in enumerate(e["ura_markers"]):
                    tile = t37(u)
                    self.node(C.NK_URA, e["actor"], tile, rel, sub=j, n=list(n))
                    n[tile] -= 1
                self.ura_done = True
        elif t == "ryukyoku":
            pass


def simulate_kyoku(start: dict, events: list[dict], aka: bool, tr_variant: int = 2) -> dict:
    """朴素重放一个小局。返回 dict：header、events、melds、states（含开局，共 n+1 个）、nodes、hora、ry_deltas、unmatched_kan、triple。
    含三个 hora 的小局先按 merge_triple 并成两个（与解析器的约定相同）。"""
    k = NaiveKyoku(start, aka)
    ind_tile = t37(start["dora_marker"])
    k.node(C.NK_OPEN_DORA, -1, ind_tile, -1)
    k.ind[ind_tile] += 1
    k.ndora = 1
    events, triple = merge_triple(events, tr_variant)
    norm, unmatched = normalize(events)
    ev, mel = event_rows(norm)
    states = [k.state()]
    horas = []
    ry = None
    for rel, (e, _b) in enumerate(norm):
        k.apply(e, rel, len(horas))
        if e["type"] == "hora":
            horas.append(dict(actor=e["actor"], target=e["target"], deltas=list(e["deltas"]) if "deltas" in e else None,
                              ura=[t37(u) for u in e.get("ura_markers", [])]))
        elif e["type"] == "ryukyoku":
            ry = list(e["deltas"]) if "deltas" in e else None
        states.append(k.state())
    header = dict(bakaze={"E": 0, "S": 1, "W": 2, "N": 3}[start["bakaze"]], kyoku=start["kyoku"], honba=start["honba"],
                  kyotaku=start["kyotaku"], oya=start["oya"], scores=list(start["scores"]), dora=ind_tile,
                  hands=[[t37(x) for x in start["tehais"][p]] for p in range(4)])
    return dict(header=header, events=ev, melds=mel, states=states, nodes=k.nodes, hora=horas, ry_deltas=ry,
                unmatched_kan=unmatched, triple=int(triple))


def simulate_game(data: bytes, fmt: str = "A", tr_variant: int = 2) -> dict:
    """fmt = "B" 时先用 convert_b 把格式 B 的行改成标准格式再重放。"""
    lines = load_lines(data)
    if fmt == "B":
        lines = convert_b(lines)
    sg, kyokus = split_game(lines)
    aka = bool(sg.get("aka_flag", True))
    return dict(aka=int(aka), kyoku_first=int(sg.get("kyoku_first", 0)),
                kyokus=[simulate_kyoku(s, evs, aka, tr_variant) for s, evs in kyokus])


# ---------------------------------------------------------------------------------------------------------
# 与缓存（GameArrays）和引擎重放结果比较
# ---------------------------------------------------------------------------------------------------------
CATS = ("games", "kyoku_count", "flags", "header", "hands", "events", "melds", "hora", "ryukyoku", "states",
        "state_hands", "nodes", "kan_dora_extra", "triple_ron_flag")


def new_tally() -> dict:
    return {c: [0, 0] for c in CATS}       # [比较次数, 不符次数]


def _tick(tally: dict, cat: str, ok: bool) -> None:
    tally[cat][0] += 1
    if not ok:
        tally[cat][1] += 1


def compare_game(ng: dict, ga, tally: dict, api, fmt: str = "A") -> None:
    """ng 是 simulate_game 的结果，ga 是缓存读出的 GameArrays。api 是 riichiskill.replay.api（用来取引擎快照与节点）。
    只比较引擎认为通过的小局（kh 的 err 列为 0）；有错的小局只比较事件与副露。
    fmt = "B"：原文没有点数变动与里宝列表，这两项不比；引擎里为让收尾核对通过而放的占位里宝节点不参与节点比较。"""
    _tick(tally, "games", True)
    _tick(tally, "kyoku_count", len(ng["kyokus"]) == ga.n_kyoku)
    _tick(tally, "flags", ng["aka"] == ga.aka and ng["kyoku_first"] == ga.kyoku_first)
    if len(ng["kyokus"]) != ga.n_kyoku:
        return
    res = api.replay_arrays(ga.copy(), check=2, nodes=True)
    # 朴素参照按引擎的旧顺序记节点（CORE-1b 之前的顺序），所以这里取旧顺序的表来比
    nodes = api.node_table(res.nodes, legacy_kan_order=True) if res.nodes is not None and len(res.nodes) else None
    nd_by_k: dict[int, list] = {}
    if nodes is not None:
        for i in range(len(nodes)):
            nd_by_k.setdefault(int(nodes["kyoku"][i]), []).append(i)
    for k, nk in enumerate(ng["kyokus"]):
        kh = ga.kh[k]
        h = nk["header"]
        ok = (h["bakaze"] == kh[C.KH_BAKAZE] and h["kyoku"] == kh[C.KH_KYOKU] and h["honba"] == kh[C.KH_HONBA] and
              h["kyotaku"] == kh[C.KH_KYOTAKU] and h["oya"] == kh[C.KH_OYA] and h["dora"] == kh[C.KH_DORA] and
              h["scores"] == [int(kh[C.KH_SCORE0 + p]) for p in range(4)])
        _tick(tally, "header", ok)
        ok = all(h["hands"][p] == [int(x) for x in kh[C.KH_TEHAI0 + 13 * p: C.KH_TEHAI0 + 13 * p + 13]]
                 for p in range(4))
        _tick(tally, "hands", ok)
        ev = ga.kyoku_events(k)
        _tick(tally, "events", ev.shape == nk["events"].shape and bool((ev == nk["events"]).all()))
        mlo, mhi = int(kh[C.KH_MELD_LO]), int(kh[C.KH_MELD_HI])
        ml = ga.meld[mlo:mhi]
        _tick(tally, "melds", ml.shape == nk["melds"].shape and bool((ml == nk["melds"]).all()))
        # 和了与流局详情
        hs = nk["hora"]
        ok = int(kh[C.KH_NHORA]) == len(hs)
        for j, hr in enumerate(hs[:2]):
            base = C.KH_H1 if j == 0 else C.KH_H2
            ok &= (int(kh[base + C.H_ACTOR]) == hr["actor"] and int(kh[base + C.H_TARGET]) == hr["target"])
            if fmt == "A":
                ok &= ([int(kh[base + C.H_DELTA + p]) for p in range(4)] == hr["deltas"] and
                       int(kh[base + C.H_NURA]) == len(hr["ura"]) and
                       [int(kh[base + C.H_URA + i]) for i in range(len(hr["ura"]))] == hr["ura"])
        _tick(tally, "hora", ok)
        if nk["ry_deltas"] is not None and fmt == "A":
            _tick(tally, "ryukyoku", [int(kh[C.KH_RY_DELTA0 + p]) for p in range(4)] == nk["ry_deltas"])
        _tick(tally, "kan_dora_extra", (int(kh[C.KH_PARSE_FLAGS]) & 2 != 0) == (nk["unmatched_kan"] > 0))
        _tick(tally, "triple_ron_flag", (int(kh[C.KH_PARSE_FLAGS]) & 4 != 0) == bool(nk["triple"]))
        if int(kh[C.KH_ERR]) != 0:
            continue
        # 逐事件状态
        err, tr = api.kyoku_trace(ga, k, check=2)
        if err != 0:
            _tick(tally, "states", False)
            continue
        for j, st in enumerate(nk["states"]):
            d = api.decode_snapshot(tr[j])
            S = d["S"]
            ok = ((st["n"] == d["n"]).all() and (st["ind"] == d["ind"]).all() and
                  (st["meld"] == d["meld"]).all() and (st["river"] == d["river"]).all() and
                  st["wall"] == S[C.S_WALL] and st["ndora"] == S[C.S_NDORA] and st["nkan"] == S[C.S_NKAN] and
                  st["pending"] == S[C.S_PENDING] and st["kyotaku"] == S[C.S_KYOTAKU] and
                  st["nreachacc"] == S[C.S_NREACHACC] and st["scores"] == [int(S[C.S_SCORE + p]) for p in range(4)] and
                  st["reach"] == [int(S[C.S_REACH + p]) for p in range(4)] and
                  st["ndisc"] == [int(S[C.S_NDISC + p]) for p in range(4)] and
                  st["nmeld"] == [int(S[C.S_NMELD + p]) for p in range(4)] and
                  st["nopen"] == [int(S[C.S_NOPEN + p]) for p in range(4)])
            _tick(tally, "states", bool(ok))
            _tick(tally, "state_hands", bool((st["hand"] == d["hand"]).all()))
        # 随机节点
        idx = nd_by_k.get(k, [])
        if fmt == "B":
            idx = [i for i in idx if int(nodes["kind"][i]) != C.NK_URA]
        mine = nk["nodes"]
        ok = len(idx) == len(mine)
        if ok:
            for i, m in zip(idx, mine):
                r = nodes[i]
                if not (int(r["kind"]) == m["kind"] and int(r["seat"]) == m["seat"] and int(r["tile"]) == m["tile"] and
                        int(r["total"]) == m["total"] and int(r["turn"]) == m["turn"] and
                        int(r["pstate"]) == m["pstate"] and int(r["nreach"]) == m["nreach"] and
                        int(r["ev"]) == m["ev"] and int(r["sub"]) == m["sub"] and (r["n"] == m["n"]).all()):
                    ok = False
                    break
        _tick(tally, "nodes", ok)
