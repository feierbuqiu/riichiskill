"""随机生成合法的 mjai 对局事件流（性质测试用）。

按天凤的实际事件形状生成：配牌、摸打、立直（reach / dahai / reach_accepted）、碰吃、大明杠、暗杠、加杠、
抢杠、岭上开花、荣和与双响、九种九牌、四风连打、四家立直、三家和、荒牌流局；杠宝牌指示牌按真实数据里的
顺序出现（暗杠紧跟、大明杠与加杠在岭上摸牌之后）。手牌是否真的和牌不检查（引擎也不检查），
只保证牌的来去、轮次和点数衔接合法。
"""
from __future__ import annotations

import json
import random

from riichiskill.tiles import MJAI_NAMES, to34

NAME = MJAI_NAMES
YAOCHUU34 = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}


def _wall(rng):
    tiles = []
    for c in range(34):
        if c in (4, 13, 22):
            tiles += [c] * 3 + [34 + (0 if c == 4 else 1 if c == 13 else 2)]
        else:
            tiles += [c] * 4
    rng.shuffle(tiles)
    return tiles


def _force_winds(order, w):
    """把四张 w（一种风牌）换到四家配牌的第一张位置上：每家恰好手里有一张。"""
    placed = set()
    for p in range(4):
        target = 13 * p
        j = next(i for i in range(len(order)) if order[i] == w and i not in placed)
        order[target], order[j] = order[j], order[target]
        placed.add(target)


def gen_game(rng: random.Random, n_kyoku: int = 3, p_call: float = 1.0, p_kan: float = 1.0, p_reach: float = 1.0,
             p_end: float = 1.0, p_suufon: float = 0.0) -> list[str]:
    """返回事件 json 行的列表（含 start_game / end_game）。各 p_* 是相应事件频率的倍率；
    p_suufon 是“这个小局四家第一巡都打同一种风牌（四风连打）”的概率。"""
    lines = [json.dumps(dict(type="start_game", names=["P0", "P1", "P2", "P3"], kyoku_first=0, aka_flag=True))]
    scores = [25000] * 4
    kyotaku = 0
    oya = 0
    for kn in range(n_kyoku):
        order = _wall(rng)
        force_wind = None
        if rng.random() < p_suufon:
            force_wind = rng.choice([27, 28, 29, 30])
            _force_winds(order, force_wind)
        hands = [order[13 * p: 13 * p + 13] for p in range(4)]
        dead = order[52:66]
        live = order[66:]
        lines.append(json.dumps(dict(type="start_kyoku", bakaze="E", dora_marker=NAME[dead[0]], kyoku=kn % 4 + 1,
                                     honba=0, kyotaku=kyotaku, oya=oya, scores=list(scores),
                                     tehais=[[NAME[t] for t in h] for h in hands])))
        k = _Kyoku(rng, hands, live, dead[0:5], dead[5:10], dead[10:14], oya, lines, p_call, p_kan, p_reach, p_end)
        k.force_wind = force_wind
        flags, dsum, hora = k.run()
        scores = [scores[p] - 1000 * flags[p] + dsum[p] for p in range(4)]
        kyotaku = 0 if hora else kyotaku + sum(flags)
        lines.append(json.dumps(dict(type="end_kyoku")))
        oya = (oya + 1) % 4
    lines.append(json.dumps(dict(type="end_game")))
    return lines


class _Kyoku:
    def __init__(self, rng, hands, live, ind, ura, rin, oya, out, p_call, p_kan, p_reach, p_end):
        self.rng, self.hands, self.live, self.ind, self.ura, self.rin = rng, hands, live, ind, ura, rin
        self.out = out
        self.p_call, self.p_kan, self.p_reach, self.p_end = p_call, p_kan, p_reach, p_end
        self.seat = oya
        self.melds = [[] for _ in range(4)]
        self.reached = [0] * 4
        self.ndisc = [0] * 4
        self.rivers = [[] for _ in range(4)]
        self.ndora = 1
        self.nkan = 0
        self.any_call = False
        self.total_disc = 0
        self.rin_pending = False
        self.dora_pending = False
        self.dsum = [0, 0, 0, 0]
        self.force_wind = None

    def forced(self):
        """四风连打的剧本还在进行：前四张舍牌都是 force_wind，期间没有和牌、九种九牌、杠和鸣牌。"""
        return self.force_wind is not None and self.total_disc < 4

    # ----------------------------------------------------------------- 小工具
    def ev(self, **kw):
        self.out.append(json.dumps(kw))

    def rand_deltas(self):
        d = [self.rng.randrange(-30, 30) * 100 for _ in range(3)]
        d = d + [-sum(d)]
        for p in range(4):
            self.dsum[p] += d[p]
        return d

    def flags(self):
        return [1 if r == 2 else 0 for r in self.reached]

    def ura_for(self, winners):
        return [NAME[u] for u in self.ura[:self.ndora]] if any(self.reached[w] == 2 for w in winners) else []

    def end_hora(self, winners, target):
        ul = self.ura_for(winners)
        for w in winners:
            self.ev(type="hora", actor=w, target=target, deltas=self.rand_deltas(), ura_markers=ul)
        return self.flags(), self.dsum, True

    def end_draw(self, deltas=None):
        d = deltas if deltas is not None else [0, 0, 0, 0]
        for p in range(4):
            self.dsum[p] += d[p]
        self.ev(type="ryukyoku", deltas=d)
        return self.flags(), self.dsum, False

    def end_abort(self, deltas=None):
        """中途流局（四风连打、三家和、四家立直）：宣言了立直却没有 reach_accepted 的座位，
        点数是否已付随机决定，两种情形在真实数据里都出现过。"""
        d = deltas if deltas is not None else [0, 0, 0, 0]
        for p in range(4):
            self.dsum[p] += d[p]
        self.ev(type="ryukyoku", deltas=d)
        fl = self.flags()
        for p in range(4):
            if self.reached[p] == 1 and self.rng.random() < 0.5:
                fl[p] = 1
        return fl, self.dsum, False

    # ----------------------------------------------------------------- 主循环
    def run(self):
        rng = self.rng
        while True:
            seat = self.seat
            # ------------------------------------------------ 摸牌
            if self.rin_pending:
                tile = self.rin.pop(0)
                self.ev(type="tsumo", actor=seat, pai=NAME[tile])
                if self.dora_pending:
                    self.ev(type="dora", dora_marker=NAME[self.ind[self.ndora]])
                    self.ndora += 1
                    self.dora_pending = False
                self.rin_pending = False
            else:
                if not self.live:
                    d = [rng.choice([-1500, 0, 1500]) for _ in range(3)]
                    return self.end_draw(d + [-sum(d)])
                tile = self.live.pop(0)
                self.ev(type="tsumo", actor=seat, pai=NAME[tile])
            hand = self.hands[seat]
            hand.append(tile)
            # ------------------------------------------------ 自摸和了、九种九牌
            if not self.forced() and rng.random() < 0.02 * self.p_end:
                return self.end_hora([seat], seat)
            if not self.forced() and self.ndisc[seat] == 0 and not self.any_call and \
                    len({to34(t) for t in hand if to34(t) in YAOCHUU34}) >= 9 and rng.random() < 0.5:
                return self.end_draw()
            # ------------------------------------------------ 暗杠、加杠
            if not self.forced() and self.reached[seat] == 0 and self.nkan < 4 and len(self.live) > 1                     and rng.random() < 0.25 * self.p_kan:
                by34 = {}
                for t in hand:
                    by34.setdefault(to34(t), []).append(t)
                quads = [v for v in by34.values() if len(v) == 4]
                kakans = [(mi, t) for mi, (kind, tl) in enumerate(self.melds[seat]) if kind == "pon"
                          for t in hand if to34(t) == to34(tl[0])]
                if quads and (not kakans or rng.random() < 0.5):
                    q = rng.choice(quads)
                    for t in q:
                        hand.remove(t)
                    self.ev(type="ankan", actor=seat, consumed=[NAME[t] for t in q])
                    self.melds[seat].append(("ankan", q))
                    self.ev(type="dora", dora_marker=NAME[self.ind[self.ndora]])
                    self.ndora += 1
                    self.nkan += 1
                    self.live.pop()
                    self.any_call = True
                    self.rin_pending = True
                    continue
                if kakans:
                    mi, t = rng.choice(kakans)
                    kind, tl = self.melds[seat][mi]
                    hand.remove(t)
                    self.ev(type="kakan", actor=seat, pai=NAME[t], consumed=[NAME[x] for x in tl])
                    self.melds[seat][mi] = ("kakan", tl + [t])
                    self.nkan += 1
                    self.live.pop()
                    self.any_call = True
                    robbers = [p for p in ((seat + 1) % 4, (seat + 2) % 4, (seat + 3) % 4)
                               if rng.random() < 0.03 * self.p_end]
                    if robbers:
                        return self.end_hora(robbers[:2], seat)
                    self.rin_pending = True
                    self.dora_pending = True
                    continue
            # ------------------------------------------------ 立直宣言与打牌
            declare = False
            if self.reached[seat] == 0 and all(k == "ankan" for k, _ in self.melds[seat]) and len(self.live) >= 4 \
                    and rng.random() < 0.06 * self.p_reach:
                declare = True
                self.ev(type="reach", actor=seat)
                self.reached[seat] = 1
            if self.forced():
                out_tile = self.force_wind
            else:
                out_tile = tile if self.reached[seat] == 2 else rng.choice(hand)
            hand.remove(out_tile)
            self.ev(type="dahai", actor=seat, pai=NAME[out_tile], tsumogiri=bool(out_tile == tile))
            res = self.after_discard(seat, out_tile, declare)
            if res is not None:
                return res

    def after_discard(self, seat, out_tile, declare):
        """处理一张舍牌之后的荣和、立直成立、鸣牌。返回 None 表示继续，否则返回小局结果。"""
        rng = self.rng
        discarder = seat
        while True:
            self.ndisc[discarder] += 1
            self.total_disc += 1
            self.rivers[discarder].append(out_tile)
            # 四风连打
            if self.total_disc == 4 and not self.any_call and all(len(r) == 1 for r in self.rivers) \
                    and len({to34(r[0]) for r in self.rivers}) == 1 and to34(self.rivers[0][0]) in (27, 28, 29, 30):
                return self.end_abort()
            ronners = [p for p in ((discarder + 1) % 4, (discarder + 2) % 4, (discarder + 3) % 4)
                       if not (self.force_wind is not None and self.total_disc <= 4) and rng.random() < 0.015 * self.p_end]
            if len(ronners) == 3:
                return self.end_abort()
            if ronners:
                return self.end_hora(ronners, discarder)
            if declare:
                declare = False
                if sum(1 for r in self.reached if r >= 1) == 4:
                    return self.end_abort()
                self.ev(type="reach_accepted", actor=discarder)
                self.reached[discarder] = 2
            # 鸣牌
            claim = None
            if not (self.force_wind is not None and self.total_disc <= 4) and rng.random() < 0.35 * self.p_call                     and self.live:
                for p in range(4):
                    if p == discarder or self.reached[p] != 0:
                        continue
                    same = [t for t in self.hands[p] if to34(t) == to34(out_tile)]
                    if len(same) >= 3 and self.nkan < 4 and len(self.live) > 1 and rng.random() < 0.15 * self.p_kan:
                        claim = ("daiminkan", p, same[:3])
                        break
                    if len(same) >= 2 and rng.random() < 0.4:
                        claim = ("pon", p, same[:2])
                        break
                    if p == (discarder + 1) % 4 and to34(out_tile) < 27:
                        d34 = to34(out_tile)
                        r = d34 % 9
                        opts = []
                        for lo in (r - 2, r - 1, r):
                            if lo < 0 or lo + 2 > 8:
                                continue
                            pick = []
                            for k in range(3):
                                if lo + k == r:
                                    continue
                                cand = [t for t in self.hands[p] if to34(t) == d34 - r + lo + k]
                                if not cand:
                                    break
                                pick.append(cand[0])
                            else:
                                opts.append(pick)
                        if opts and rng.random() < 0.4:
                            claim = ("chi", p, rng.choice(opts))
                            break
            if claim is None:
                self.seat = (discarder + 1) % 4
                return None
            kind, p, cons = claim
            for t in cons:
                self.hands[p].remove(t)
            self.ev(type=kind, actor=p, target=discarder, pai=NAME[out_tile], consumed=[NAME[t] for t in cons])
            self.melds[p].append((kind, [out_tile] + cons))
            self.rivers[discarder].pop()
            self.any_call = True
            if kind == "daiminkan":
                self.nkan += 1
                self.live.pop()
                self.rin_pending = True
                self.dora_pending = True
                self.seat = p
                return None
            # 碰、吃：鸣牌者直接打牌
            out_tile = rng.choice(self.hands[p])
            self.hands[p].remove(out_tile)
            self.ev(type="dahai", actor=p, pai=NAME[out_tile], tsumogiri=False)
            discarder = p
