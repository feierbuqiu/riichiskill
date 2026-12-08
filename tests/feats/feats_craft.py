"""手工构造单个小局的事件数组并交给增量内核（不经过重放引擎），用来检查振听、宝牌等语义。

用法::

    s = Scn(hands=[h0, h1, h2, h3], indicator="4p")      # 每家 13 枚，用 mjai 牌名（5mr 是赤五万）
    s.tsumo(0, "5p"); s.dahai(0, "5p", tsumogiri=True); s.pon(2, target=0, pai="5p", c=("5p", "5p"))
    r = s.run()
    r.sh[row, seat], r.eff[row, seat], r.fr[row, seat], r.fp[row, seat], r.mask[row, seat], r.dora[row, seat]

行 0 是开局，行 j 是处理了 j 个事件之后（与 YearFeats.kyoku_states 一致）。
"""
from __future__ import annotations

import numpy as np

from riichiskill.feats import consts as FC
from riichiskill.feats import kernel as K
from riichiskill.feats.reader import _fill_rows, decode_words
from riichiskill.hand import get_tables
from riichiskill.replay import consts as RC
from riichiskill.tiles import MJAI_TO_37


def T(name: str) -> int:
    return MJAI_TO_37[name]


def hand(text: str) -> list[str]:
    """“123m456p77z” 这样的写法：数字加花色，字牌用 1z–7z（东南西北白发中）。5 可写成 0 表示赤五（0m 0p 0s）。"""
    out = []
    digits = ""
    honors = ["E", "S", "W", "N", "P", "F", "C"]
    for ch in text:
        if ch.isdigit():
            digits += ch
        elif ch in "mps":
            for d in digits:
                out.append("5" + ch + "r" if d == "0" else d + ch)
            digits = ""
        elif ch == "z":
            for d in digits:
                out.append(honors[int(d) - 1])
            digits = ""
        else:
            raise ValueError(ch)
    assert not digits
    return out


class Res:
    pass


class Scn:
    def __init__(self, hands: list[list[str]], indicator: str, err: int = 0):
        assert len(hands) == 4 and all(len(h) == 13 for h in hands), "每家必须 13 枚"
        self.hands = [[T(x) for x in h] for h in hands]
        self.ind = T(indicator)
        self.err = err
        self.ev: list[tuple] = []
        self.meld: list[tuple] = []

    # ---------------------------------------------------------------- 事件
    def tsumo(self, seat, tile):
        self.ev.append((RC.EV_TSUMO, seat, T(tile), 0))
        return self

    def dahai(self, seat, tile, tsumogiri=False):
        self.ev.append((RC.EV_DAHAI, seat, T(tile), 1 if tsumogiri else 0))
        return self

    def chi(self, seat, target, pai, c):
        self.ev.append((RC.EV_CHI, seat, T(pai), target))
        self.meld.append((RC.EV_CHI, seat, target, T(pai), T(c[0]), T(c[1]), 255, 255))
        return self

    def pon(self, seat, target, pai, c):
        self.ev.append((RC.EV_PON, seat, T(pai), target))
        self.meld.append((RC.EV_PON, seat, target, T(pai), T(c[0]), T(c[1]), 255, 255))
        return self

    def daiminkan(self, seat, target, pai, c):
        self.ev.append((RC.EV_DAIMINKAN, seat, T(pai), target))
        self.meld.append((RC.EV_DAIMINKAN, seat, target, T(pai), T(c[0]), T(c[1]), T(c[2]), 255))
        return self

    def ankan(self, seat, c):
        self.ev.append((RC.EV_ANKAN, seat, T(c[0]), 0))
        self.meld.append((RC.EV_ANKAN, seat, seat, 255, T(c[0]), T(c[1]), T(c[2]), T(c[3])))
        return self

    def kakan(self, seat, tile, pon_tiles):
        self.ev.append((RC.EV_KAKAN, seat, T(tile), 0))
        self.meld.append((RC.EV_KAKAN, seat, seat, T(tile), T(pon_tiles[0]), T(pon_tiles[1]), T(pon_tiles[2]), 255))
        return self

    def reach(self, seat):
        self.ev.append((RC.EV_REACH, seat, 255, 0))
        return self

    def reach_accepted(self, seat):
        self.ev.append((RC.EV_REACH_ACCEPTED, seat, 255, 0))
        return self

    def dora(self, tile, seat=0):
        self.ev.append((RC.EV_DORA, seat, T(tile), 0))
        return self

    def hora(self, seat, target):
        self.ev.append((RC.EV_HORA, seat, 255, target))
        return self

    def ryukyoku(self):
        self.ev.append((RC.EV_RYUKYOKU, 255, 255, 0))
        return self

    # ---------------------------------------------------------------- 运行
    def run(self) -> Res:
        suit_tab, hon_tab = get_tables()
        n, m = len(self.ev), len(self.meld)
        ev = np.array(self.ev, np.uint8).reshape(n, 4)
        meld = np.array(self.meld, np.uint8).reshape(m, 8)
        dense = np.zeros((n, 4), np.uint16)
        start = np.zeros((1, 4), np.uint16)
        rec = np.zeros(4 * n + 4 + 16, np.int64)
        cnt = np.zeros(1, np.int32)
        stats = np.zeros(FC.SX_LEN, np.int64)
        nrec = K.build_chunk(ev, meld, np.array([0], np.int64), np.array([n], np.int64), np.array([0], np.int64),
                             np.array([m], np.int64), np.array([self.hands], np.uint8),
                             np.array([self.ind], np.uint8), np.array([self.err], np.int64), suit_tab, hon_tab, dense,
                             start, rec, cnt, stats)
        words = np.concatenate([start, dense], axis=0)
        mk = np.zeros((n + 1, 4), np.int64)
        dr = np.zeros((n + 1, 4), np.int64)
        _fill_rows(rec, 0, nrec, 0, n + 1, mk, dr)
        d = decode_words(words)
        r = Res()
        r.words, r.mask, r.dora, r.stats = words, mk, dr, stats
        r.valid, r.sh, r.eff, r.st14 = d["valid"], d["shanten"].astype(int), d["eff"].astype(int), d["st14"]
        r.fr, r.fp, r.nw = d["furiten_river"], d["furiten_pass"], d["nowait"]
        r.nrec, r.cnt = int(nrec), int(cnt[0])
        return r


def bit(name: str) -> int:
    """牌名对应的 type34 位。"""
    from riichiskill.tiles import to34
    return 1 << to34(T(name))


def mask_of(*names: str) -> int:
    m = 0
    for x in names:
        m |= bit(x)
    return m
