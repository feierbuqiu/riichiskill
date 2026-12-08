"""里宝枚举：立直者和了时，里宝指示牌是从当时的未见牌里不放回抽出的 k 枚（k = 已翻开的宝牌指示牌数）。

里宝只增加番数，不改变符与其他役；每一枚里宝指示牌指向的宝牌，在和了者 14 枚牌（含暗杠的 4 枚、赤五按五算）里有几枚，
就加几番。本模块给出
  * 手牌计数与里宝番数的计算（ura_han_of、hand_counts34、meld_tiles34）；
  * 单个和了者的里宝番数分布（ura_distribution）与两个立直和了者共用同一组里宝指示牌时的联合分布
    （ura_joint_distribution）。k = 1 按 37 种指示牌逐一算；k ≥ 2 先按“这种指示牌指到的宝牌在手里有几枚”归并，再做多元超几何
    （等价于不放回的有序抽取，测试里与逐一枚举的结果逐项相等）；
  * 带点数变动的枚举（enumerate_ura）：对每一种里宝番数合计，用 points.score_hand 算四家点数变动。
概率都由整数个数相除得到：exact=True 时给出精确的分数。未见牌计数由别的模块提供；这里只用传入的 37 种计数。
时间线规则（定理与证明 第五节）：里宝放在和了时刻；k 取和了时已翻的宝牌指示牌数，被抢杠的加杠不翻新指示牌。
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Sequence

from riichiskill.tiles import N37, dora_of_indicator, to34

from .points import Win, score_hand

# 类型 37 的指示牌 → 它指向的宝牌（type34）。赤五的指示牌与同花色的五相同（指向六）。
DORA_OF_T37: tuple[int, ...] = tuple(dora_of_indicator(to34(c)) for c in range(N37))


# ---------------------------------------------------------------- 手牌计数

def meld_tiles34(m: int) -> list[int]:
    """天凤 XML 副露编码 → 这个副露的牌种（type34）列表：吃、碰 3 枚，杠 4 枚（加杠含后加的那枚），拔北 1 枚。"""
    if m & 0x4:                               # 吃：m >> 10 是（最小的牌、被吃的牌）的编码
        t = (m >> 10) // 3
        base = (t // 7) * 9 + t % 7
        return [base, base + 1, base + 2]
    if m & 0x8:                               # 碰
        return [((m >> 9) // 3)] * 3
    if m & 0x10:                              # 加杠
        return [((m >> 9) // 3)] * 4
    if m & 0x20:                              # 拔北（三人麻将）
        return [(m >> 8) // 4]
    return [((m >> 8) // 4)] * 4              # 大明杠或暗杠


def hand_counts34(hand_t37: Sequence[int], meld_codes: Sequence[int] = ()) -> list[int]:
    """和了者 14 枚牌里各牌种（type34）的枚数：门内的牌（含和了牌）加上全部副露，赤五按五算。"""
    h = [0] * 34
    for t in hand_t37:
        h[to34(t)] += 1
    for m in meld_codes:
        for t in meld_tiles34(m):
            h[t] += 1
    return h


def ura_han_of(hand34: Sequence[int], indicators_t37: Sequence[int]) -> int:
    """给定的里宝指示牌（type37）能数出的里宝番数：每枚指示牌所指的宝牌在手里的枚数之和。"""
    return sum(hand34[DORA_OF_T37[c]] for c in indicators_t37)


# ---------------------------------------------------------------- 分布

def _groups(hands34: Sequence[Sequence[int]], unseen37: Sequence[int]) -> dict[tuple[int, ...], int]:
    """把 37 种指示牌按“对每个和了者各指到几枚宝牌”归并：键是各和了者的里宝番数元组，值是该组的未见牌枚数。"""
    if len(unseen37) != N37:
        raise ValueError("unseen37 must have 37 entries")
    g: dict[tuple[int, ...], int] = {}
    for c in range(N37):
        n = unseen37[c]
        if n < 0:
            raise ValueError("negative unseen count")
        if n:
            d = DORA_OF_T37[c]
            key = tuple(h[d] for h in hands34)
            g[key] = g.get(key, 0) + n
    return g


def _ordered_counts_k1(groups_by_type: Sequence[tuple[tuple[int, ...], int]]) -> dict[tuple[int, ...], int]:
    out: dict[tuple[int, ...], int] = {}
    for key, n in groups_by_type:
        out[key] = out.get(key, 0) + n
    return out


def _joint_counts(hands34: Sequence[Sequence[int]], k: int, unseen37: Sequence[int]) -> tuple[dict[tuple[int, ...], int], int]:
    """返回 ({各和了者里宝番数元组: 组合个数}, 总组合数 C(N, k))。k = 1 时按 37 种逐一数；k ≥ 2 用归并后的多元超几何。"""
    nw = len(hands34)
    total_unseen = sum(unseen37)
    if k < 0:
        raise ValueError("k must be >= 0")
    if total_unseen < k:
        raise ValueError(f"only {total_unseen} unseen tiles, cannot draw {k} indicators")
    if k == 0:
        return {(0,) * nw: 1}, 1
    if k == 1:
        per_type = []
        for c in range(N37):
            n = unseen37[c]
            if n:
                d = DORA_OF_T37[c]
                per_type.append((tuple(h[d] for h in hands34), n))
        return _ordered_counts_k1(per_type), total_unseen
    groups = _groups(hands34, unseen37)
    states: dict[tuple[int, tuple[int, ...]], int] = {(0, (0,) * nw): 1}
    for key, n_g in groups.items():
        new: dict[tuple[int, tuple[int, ...]], int] = {}
        for (j, sums), ways in states.items():
            for m in range(0, min(n_g, k - j) + 1):
                s2 = tuple(s + v * m for s, v in zip(sums, key))
                kk = (j + m, s2)
                new[kk] = new.get(kk, 0) + ways * comb(n_g, m)
        states = new
    out: dict[tuple[int, ...], int] = {}
    for (j, sums), ways in states.items():
        if j == k:
            out[sums] = out.get(sums, 0) + ways
    return out, comb(total_unseen, k)


def ura_joint_distribution(hands34: Sequence[Sequence[int]], k: int, unseen37: Sequence[int], exact: bool = False
                           ) -> dict[tuple[int, ...], float | Fraction]:
    """几个立直和了者（两家同时荣和）共用同一组 k 枚里宝指示牌时，各人里宝番数的联合分布 {(番数_1, 番数_2, …): 概率}。"""
    counts, total = _joint_counts(hands34, k, unseen37)
    if exact:
        return {key: Fraction(v, total) for key, v in counts.items()}
    return {key: v / total for key, v in counts.items()}


def ura_distribution(hand34: Sequence[int], k: int, unseen37: Sequence[int], exact: bool = False
                     ) -> dict[int, float | Fraction]:
    """单个和了者的里宝番数合计的分布 {里宝番数: 概率}。"""
    j = ura_joint_distribution([hand34], k, unseen37, exact)
    return {key[0]: p for key, p in j.items()}


# ---------------------------------------------------------------- 带点数变动的枚举

@dataclass(frozen=True)
class UraWinner:
    """参与枚举的和了者。han_without_ura 是去掉里宝之后的总番数（含宝牌、赤宝牌）；役满手牌 yakuman 为倍数（里宝不起作用）。"""
    winner: int
    hand34: Sequence[int]
    han_without_ura: int
    fu: int
    yakuman: int = 0
    pao: int | None = None
    riichi: bool = True


@dataclass(frozen=True)
class UraOutcome:
    ura_han: tuple[int, ...]                  # 与输入的和了者顺序一一对应；非立直者与役满手牌为 0
    prob: float | Fraction
    delta: tuple[int, int, int, int]          # 四家点数变动（含本场与供托，不含立直成立时付出的 1000）


def enumerate_ura(winners: Sequence[UraWinner], *, k: int, unseen37: Sequence[int], dealer: int, is_tsumo: bool,
                  loser: int | None, honba: int, sticks: int, exact: bool = False) -> list[UraOutcome]:
    """对每一种里宝番数合计（双响时是两家的番数元组），给出概率与四家点数变动。

    k 是和了时已翻开的宝牌指示牌数；unseen37 是当时的未见牌 37 种计数。只有 riichi 为真且不是役满的和了者参与里宝抽取；
    其余和了者的番数固定。两家同时荣和且都立直时用联合分布。结果按里宝番数元组排序，概率之和为 1。
    """
    live = [i for i, w in enumerate(winners) if w.riichi and w.yakuman == 0]
    n = len(winners)
    if live:
        joint, total = _joint_counts([winners[i].hand34 for i in live], k, unseen37)
    else:
        joint, total = {(): 1}, 1
    out: list[UraOutcome] = []
    for key in sorted(joint):
        ura = [0] * n
        for pos, i in enumerate(live):
            ura[i] = key[pos]
        wins = [Win(winner=w.winner, han=w.han_without_ura + ura[i], fu=w.fu, yakuman=w.yakuman, pao=w.pao)
                for i, w in enumerate(winners)]
        delta = score_hand(wins, dealer=dealer, is_tsumo=is_tsumo, loser=loser, honba=honba, sticks=sticks)
        cnt = joint[key]
        out.append(UraOutcome(tuple(ura), Fraction(cnt, total) if exact else cnt / total, delta))
    return out


def enumerate_ura_single(hand34: Sequence[int], *, k: int, unseen37: Sequence[int], han_without_ura: int, fu: int,
                         winner: int, dealer: int, is_tsumo: bool, loser: int | None = None, honba: int = 0,
                         sticks: int = 0, pao: int | None = None, exact: bool = False) -> list[UraOutcome]:
    """一个立直和了者（非役满）的里宝枚举，enumerate_ura 的单家写法。hand34 是 14 枚牌的 34 种计数（含暗杠的 4 枚，赤五按五算）。"""
    w = UraWinner(winner=winner, hand34=hand34, han_without_ura=han_without_ura, fu=fu, pao=pao)
    return enumerate_ura([w], k=k, unseen37=unseen37, dealer=dealer, is_tsumo=is_tsumo, loser=loser, honba=honba,
                         sticks=sticks, exact=exact)


def merge_by_delta(outcomes: Sequence[UraOutcome]) -> dict[tuple[int, int, int, int], float | Fraction]:
    """把里宝番数不同但四家点数变动相同的结果（满贯封顶等）合并：{点数变动: 概率}。"""
    m: dict[tuple[int, int, int, int], float | Fraction] = {}
    for o in outcomes:
        m[o.delta] = m.get(o.delta, 0) + o.prob
    return m
