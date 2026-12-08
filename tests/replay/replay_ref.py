"""纯 Python 的参考实现，用来核对 Numba 内核。

写法与内核刻意不同：直接吃 json 事件（mjai 原顺序），用 Counter 记牌，未见牌由“总枚数减去所有已见的牌”
按定义每次重算，杠宝牌指示牌靠向后查找 dora 事件挪位。只服务于测试，不求快。
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from riichiskill.replay import consts as C
from riichiskill.tiles import MJAI_TO_37, to34

KANS = ("ankan", "daiminkan", "kakan")


def t37(s: str) -> int:
    return MJAI_TO_37[s]


def split_game(lines):
    """把 json 事件列表拆成 (start_game, [每个小局的事件列表（不含 start_kyoku/end_kyoku）及其 start_kyoku])。"""
    sg = lines[0]
    kyokus = []
    cur = None
    for ln in lines[1:]:
        if ln["type"] == "start_kyoku":
            cur = dict(start=ln, events=[])
            kyokus.append(cur)
        elif ln["type"] == "end_kyoku":
            cur = None
        elif ln["type"] == "end_game":
            pass
        else:
            cur["events"].append(ln)
    return sg, kyokus


def normalize(events):
    """杠宝牌指示牌挪到开杠事件紧后面（向后查找法）。返回 [(事件 dict, 与原位置的距离或 None)]。"""
    kan_idx = [i for i, e in enumerate(events) if e["type"] in KANS]
    dora_idx = [i for i, e in enumerate(events) if e["type"] == "dora"]
    assert len(dora_idx) <= len(kan_idx), "dora 多于杠"
    out = []
    pair = dict(zip(kan_idx, dora_idx))
    for i, e in enumerate(events):
        if e["type"] == "dora":
            continue
        out.append((e, None))
        if i in pair:
            d = dict(type="dora", dora_marker=events[pair[i]]["dora_marker"], actor=e["actor"])
            out.append((d, pair[i] - i - 1))
    return out


def total_counts(aka=True):
    c = Counter()
    for i in range(34):
        c[i] = 4
    if aka:
        for f, r in zip((4, 13, 22), (34, 35, 36)):
            c[f] = 3
            c[r] = 1
    return c


class RefKyoku:
    """一个小局的参考状态机。每处理一个（规范化后的）事件就产出一个状态字典。"""

    def __init__(self, start, aka=True):
        self.total = total_counts(aka)
        self.hands = [Counter(t37(x) for x in start["tehais"][p]) for p in range(4)]
        self.melds = [[] for _ in range(4)]          # (kind, from, [tiles...])
        self.river = [[] for _ in range(4)]          # [tile, tsumogiri, called]
        self.ind = Counter([t37(start["dora_marker"])])
        self.wall = 70
        self.ndora = 1
        self.nkan = 0
        self.pending = 0
        self.kanseat = -1
        self.scores = list(start["scores"])
        self.kyotaku = start["kyotaku"]
        self.reach = [0] * 4
        self.ippatsu = [0] * 4
        self.nreachacc = 0
        self.phase = "draw"
        self.expect = start["oya"]
        self.cur = -1
        self.lastd = None                              # (seat, tile, idx)
        self.drawn = [-1] * 4
        self.nodes = []

    # 未见牌按定义重算
    def unseen(self):
        n = Counter()
        for c in range(37):
            n[c] = self.total[c]
        for p in range(4):
            for c, k in self.hands[p].items():
                n[c] -= k
            for kind, frm, tiles in self.melds[p]:
                for c in tiles:
                    n[c] -= 1
            for tile, tg, called in self.river[p]:
                if not called:
                    n[tile] -= 1
        for c, k in self.ind.items():
            n[c] -= k
        return n

    def node(self, kind, seat, tile, n=None):
        n = self.unseen() if n is None else n
        turn = pstate = nreach = 0
        if kind in ("draw", "rinshan", "kan_dora") and seat >= 0:
            turn = len(self.river[seat]) + 1
            if self.reach[seat] >= 1:
                pstate = 1
            elif any(m[0] != "ankan" for m in self.melds[seat]):
                pstate = 2
            nreach = min(2, sum(1 for q in range(4) if q != seat and self.reach[q] >= 1))
        self.nodes.append(dict(kind=kind, seat=seat, tile=tile, n=np.array([n[c] for c in range(37)]),
                               total=sum(n.values()), turn=turn, pstate=pstate, nreach=nreach))

    def state(self):
        n = self.unseen()
        hand = np.zeros((4, 37), np.int64)
        meld = np.zeros((4, 37), np.int64)
        river = np.zeros((4, 37), np.int64)
        for p in range(4):
            for c, k in self.hands[p].items():
                hand[p, c] = k
            for kind, frm, tiles in self.melds[p]:
                for c in tiles:
                    meld[p, c] += 1
            for tile, tg, called in self.river[p]:
                if not called:
                    river[p, tile] += 1
        ind = np.zeros(37, np.int64)
        for c, k in self.ind.items():
            ind[c] = k
        return dict(
            hand=hand, meld=meld, river=river, ind=ind, n=np.array([n[c] for c in range(37)]),
            wall=self.wall, ndora=self.ndora, nkan=self.nkan, pending=self.pending, scores=list(self.scores),
            reach=list(self.reach), ippatsu=list(self.ippatsu), kyotaku=self.kyotaku, nreachacc=self.nreachacc,
            ndisc=[len(self.river[p]) for p in range(4)], nmeld=[len(self.melds[p]) for p in range(4)],
            nopen=[sum(1 for m in self.melds[p] if m[0] != "ankan") for p in range(4)],
            riv=[[(r[0], r[1], r[2]) for r in self.river[p]] for p in range(4)],
            mel=[[(m[0], m[1], tuple(m[2])) for m in self.melds[p]] for p in range(4)],
        )

    def apply(self, e):
        t = e["type"]
        if t == "tsumo":
            a = e["actor"]
            tile = t37(e["pai"])
            rin = self.pending == 1
            self.node("rinshan" if rin else "draw", a, tile)
            assert self.unseen()[tile] > 0
            self.hands[a][tile] += 1
            if rin:
                self.pending = 0
            else:
                self.wall -= 1
            self.drawn[a] = tile
            self.phase = "act"
            self.cur = a
            self.lastd = None
        elif t == "dahai":
            a = e["actor"]
            tile = t37(e["pai"])
            assert self.hands[a][tile] > 0
            self.hands[a][tile] -= 1
            self.river[a].append([tile, int(e["tsumogiri"]), 0])
            self.ippatsu[a] = 0
            self.drawn[a] = -1
            self.lastd = (a, tile, len(self.river[a]) - 1)
            self.phase = "draw"
            self.expect = (a + 1) % 4
        elif t in ("chi", "pon", "daiminkan"):
            a = e["actor"]
            x = e["target"]
            pai = t37(e["pai"])
            cons = [t37(c) for c in e["consumed"]]
            assert self.lastd[0] == x and self.lastd[1] == pai
            for c in cons:
                self.hands[a][c] -= 1
                assert self.hands[a][c] >= 0
            self.river[x][self.lastd[2]][2] = 1
            self.melds[a].append((t, x, [pai] + cons))
            self.lastd = None
            self.drawn[a] = -1
            self.ippatsu = [0] * 4
            if t == "daiminkan":
                self.nkan += 1
                self.wall -= 1
                self.pending = 1
                self.kanseat = a
                self.phase = "rinshan"
            else:
                self.phase = "act"
                self.cur = a
        elif t == "ankan":
            a = e["actor"]
            cons = [t37(c) for c in e["consumed"]]
            for c in cons:
                self.hands[a][c] -= 1
                assert self.hands[a][c] >= 0
            self.melds[a].append(("ankan", a, cons))
            self.drawn[a] = -1
            self.nkan += 1
            self.wall -= 1
            self.pending = 1
            self.kanseat = a
            self.phase = "rinshan"
            self.ippatsu = [0] * 4
        elif t == "kakan":
            a = e["actor"]
            pai = t37(e["pai"])
            cons = sorted(t37(c) for c in e["consumed"])
            mi = [i for i, m in enumerate(self.melds[a]) if m[0] == "pon" and sorted(m[2]) == cons]
            assert mi, "没有对应的碰"
            kind, frm, tiles = self.melds[a][mi[-1]]
            assert sorted(tiles) == cons
            assert self.hands[a][pai] > 0
            self.hands[a][pai] -= 1
            self.melds[a][mi[-1]] = ("kakan", frm, tiles + [pai])
            self.drawn[a] = -1
            self.nkan += 1
            self.wall -= 1
            self.pending = 1
            self.kanseat = a
            self.phase = "rinshan"
            self.ippatsu = [0] * 4
        elif t == "reach":
            self.reach[e["actor"]] = 1
        elif t == "reach_accepted":
            a = e["actor"]
            self.reach[a] = 2
            self.scores[a] -= 1000
            self.kyotaku += 1
            self.ippatsu[a] = 1
            self.nreachacc += 1
        elif t == "dora":
            tile = t37(e["dora_marker"])
            self.node("kan_dora", e["actor"], tile)
            self.ind[tile] += 1
            self.ndora += 1
        elif t == "hora":
            self.phase = "end"
            if e["ura_markers"] and not getattr(self, "_ura_done", False):
                n = self.unseen()
                for u in e["ura_markers"]:
                    self.node("ura", e["actor"], t37(u), n=n)
                    n = Counter(n)
                    n[t37(u)] -= 1
                self._ura_done = True
        elif t == "ryukyoku":
            # 中途流局时只宣言没成立的立直：状态保持 1，点数是否已付由下一小局起始点数决定（不属于小局内状态）
            self.phase = "end"


def ref_kyoku_states(start, events, aka=True):
    """返回 (规范化事件列表, 状态列表, 节点列表)。状态 j 是处理了前 j 个规范化事件之后的（j=0 是开局，已翻开局指示牌）。"""
    k = RefKyoku(start, aka)
    # 开局宝牌指示牌节点：翻开之前的未见牌
    ind_tile = t37(start["dora_marker"])
    k.ind = Counter()
    k.node("open_dora", -1, ind_tile)
    k.ind[ind_tile] += 1
    norm = normalize(events)
    states = [k.state()]
    for e, _ in norm:
        k.apply(e)
        states.append(k.state())
    return norm, states, k.nodes


def compare_state(ref, dec, tag=""):
    """ref 是参考状态字典，dec 是 api.decode_snapshot 的结果。不一致就抛 AssertionError。"""
    S = dec["S"]
    assert (ref["hand"] == dec["hand"]).all(), f"{tag} hand"
    assert (ref["meld"] == dec["meld"]).all(), f"{tag} meld"
    assert (ref["river"] == dec["river"]).all(), f"{tag} river"
    assert (ref["ind"] == dec["ind"]).all(), f"{tag} ind"
    assert (ref["n"] == dec["n"]).all(), f"{tag} n"
    assert ref["wall"] == S[C.S_WALL], f"{tag} wall {ref['wall']} {S[C.S_WALL]}"
    assert ref["ndora"] == S[C.S_NDORA], f"{tag} ndora"
    assert ref["nkan"] == S[C.S_NKAN], f"{tag} nkan"
    assert ref["pending"] == S[C.S_PENDING], f"{tag} pending"
    assert ref["scores"] == [int(S[C.S_SCORE + p]) for p in range(4)], f"{tag} scores"
    assert ref["reach"] == [int(S[C.S_REACH + p]) for p in range(4)], f"{tag} reach"
    assert ref["ippatsu"] == [int(S[C.S_IPPATSU + p]) for p in range(4)], f"{tag} ippatsu"
    assert ref["kyotaku"] == S[C.S_KYOTAKU], f"{tag} kyotaku"
    assert ref["nreachacc"] == S[C.S_NREACHACC], f"{tag} nreachacc"
    assert ref["ndisc"] == [int(S[C.S_NDISC + p]) for p in range(4)], f"{tag} ndisc"
    assert ref["nmeld"] == [int(S[C.S_NMELD + p]) for p in range(4)], f"{tag} nmeld"
    assert ref["nopen"] == [int(S[C.S_NOPEN + p]) for p in range(4)], f"{tag} nopen"
    for p in range(4):
        rl = int(S[C.S_RLEN + p])
        assert rl == len(ref["riv"][p]), f"{tag} rlen"
        for j, (tile, tg, called) in enumerate(ref["riv"][p]):
            assert int(dec["riv"][p, j]) == 1 + tile + 64 * called + 128 * tg, f"{tag} riv {p} {j}"
        for m, (kind, frm, tiles) in enumerate(ref["mel"][p]):
            row = [int(v) for v in dec["mel"][p, m]]
            kc = {"chi": C.EV_CHI, "pon": C.EV_PON, "daiminkan": C.EV_DAIMINKAN, "ankan": C.EV_ANKAN,
                  "kakan": C.EV_KAKAN}[kind]
            tl = list(tiles) + [-1] * (4 - len(tiles))
            assert row[0] == kc and row[1] == frm and row[2:] == tl, f"{tag} mel {p} {m} {row} {kind} {frm} {tiles}"


def ref_event_rows(norm):
    """规范化事件 -> (事件数组 (n,4) uint8, 副露数组 (m,8) uint8)，定义与 consts 里的约定一致。"""
    ev = []
    mel = []
    code = {"tsumo": C.EV_TSUMO, "dahai": C.EV_DAHAI, "chi": C.EV_CHI, "pon": C.EV_PON,
            "daiminkan": C.EV_DAIMINKAN, "ankan": C.EV_ANKAN, "kakan": C.EV_KAKAN, "reach": C.EV_REACH,
            "reach_accepted": C.EV_REACH_ACCEPTED, "dora": C.EV_DORA, "hora": C.EV_HORA, "ryukyoku": C.EV_RYUKYOKU}
    for e, dist in norm:
        t = e["type"]
        c = code[t]
        if t == "tsumo":
            ev.append((c, e["actor"], t37(e["pai"]), 0))
        elif t == "dahai":
            ev.append((c, e["actor"], t37(e["pai"]), int(e["tsumogiri"])))
        elif t in ("chi", "pon", "daiminkan"):
            ev.append((c, e["actor"], t37(e["pai"]), e["target"]))
            cons = [t37(x) for x in e["consumed"]]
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
            ev.append((c, e["actor"], t37(e["dora_marker"]), min(255, dist or 0)))
        elif t == "hora":
            ev.append((c, e["actor"], 255, e["target"]))
        elif t == "ryukyoku":
            ev.append((c, 255, 255, 0))
    return np.array(ev, np.uint8).reshape(-1, 4), np.array(mel, np.uint8).reshape(-1, 8)


def load_lines(data: bytes):
    return [json.loads(x) for x in data.decode().split(chr(10)) if x]
