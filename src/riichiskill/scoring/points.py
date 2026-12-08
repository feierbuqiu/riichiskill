"""点数重算：由“番数、符、役满倍数、自摸或荣和、和了者与放铳者、亲家、本场、供托、包牌者”算出四家点数变动。

采用的规则（由 2009–2024 年全部和了核对得出，核对报告见 results/scoring_checks/）：

基本点
    役满                       8000 × 倍数（倍数 = 这手牌的役满种类数；四暗刻单骑、国士十三面、纯正九莲、大四喜各算 1 倍）
    13 番以上（数え役满）       8000
    11、12 番                  6000
    8 到 10 番                 4000
    6、7 番                    3000
    5 番                       2000
    1 到 4 番                  符 × 2^(番+2)，超过 2000 的按 2000（满贯）。没有切上满贯：30 符 4 番是 1920，不进成满贯
支付
    荣和：子家和了放铳者付 基本点 × 4，亲家和了付 基本点 × 6，各向上取整到百点。
    自摸：亲家和了每家付 基本点 × 2；子家和了亲家付 基本点 × 2、另两家各付 基本点 × 1，每笔各自向上取整到百点。
本场与供托
    荣和每本场由放铳者多付 300；自摸每本场每个付款人多付 100；和了者收走全部供托（每根 1000）。
    双响（两家荣和同一张牌）：本场和供托全部归第一个和了者（从放铳者的下家起按逆时针顺序数先到的那位），
    第二个和了者只收基本点支付，不拿本场也不拿供托。三家和了是流局（ron3），不在这里算点。
包牌（天凤只有大三元出现过包牌，338 次）
    自摸：包牌者付全部（三家份加三本场份），其他人不付。
    荣和：支付额由放铳者与包牌者各付一半，本场加成 300 × 本场数由包牌者付。包牌者与放铳者是同一人时按普通荣和。
    多个役满并存时（大三元加字一色）包牌者承担整手牌的全部支付额。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

# 天凤 XML 役编号里的役满（编号 37 到 51）。每一种算 1 倍：天凤没有四暗刻单骑、国士十三面、纯正九莲、大四喜的双倍
YAKUMAN_IDS = frozenset(range(37, 52))
YAKUMAN_NAMES = {
    37: "天和", 38: "地和", 39: "大三元", 40: "四暗刻", 41: "四暗刻单骑", 42: "字一色", 43: "绿一色", 44: "清老头",
    45: "九莲宝灯", 46: "纯正九莲宝灯", 47: "国士无双", 48: "国士无双十三面", 49: "大四喜", 50: "小四喜", 51: "四杠子",
}

MANGAN_BASE = 2000


def ceil100(x: int) -> int:
    """向上取整到百点。"""
    return -(-x // 100) * 100


def yakuman_multiple(yakuman_ids: Sequence[int]) -> int:
    """这手牌的役满倍数：不同役满种类的个数（每种 1 倍）。"""
    return len(set(yakuman_ids))


def base_points(han: int, fu: int, yakuman: int = 0) -> int:
    """基本点（尚未乘 4、6、2）。yakuman 为役满倍数（0 表示不是役满）；数え役满由 han ≥ 13 触发。"""
    if yakuman > 0:
        return 8000 * yakuman
    if han >= 13:
        return 8000
    if han >= 11:
        return 6000
    if han >= 8:
        return 4000
    if han >= 6:
        return 3000
    if han >= 5:
        return MANGAN_BASE
    if han < 1:
        raise ValueError(f"han must be >= 1 for a non-yakuman hand, got {han}")
    b = fu * (1 << (han + 2))
    return b if b < MANGAN_BASE else MANGAN_BASE


def score_win(*, han: int, fu: int, yakuman: int = 0, winner: int, dealer: int, is_tsumo: bool,
              loser: int | None = None, honba: int = 0, sticks: int = 0, pao: int | None = None) -> tuple[int, int, int, int]:
    """一个和了者的四家点数变动（不含本局立直成立时各自付出的 1000）。

    honba、sticks 是“这个和了者收到的”本场和供托：单家和了时就是场上的本场与供托；
    双响时只有第一个和了者有，第二个传 0、0（见 score_hand）。
    """
    base = base_points(han, fu, yakuman)
    d = [0, 0, 0, 0]
    win_is_dealer = winner == dealer
    if is_tsumo:
        if win_is_dealer:
            pays = {s: ceil100(2 * base) for s in range(4) if s != winner}
        else:
            pays = {s: (ceil100(2 * base) if s == dealer else ceil100(base)) for s in range(4) if s != winner}
        if pao is not None and pao != winner:
            total = sum(pays.values()) + 300 * honba
            d[pao] -= total
            d[winner] += total
        else:
            for s, p in pays.items():
                q = p + 100 * honba
                d[s] -= q
                d[winner] += q
    else:
        if loser is None or loser == winner:
            raise ValueError("ron needs a loser different from the winner")
        pay = ceil100((6 if win_is_dealer else 4) * base)
        if pao is not None and pao != winner and pao != loser:
            half = pay // 2
            d[loser] -= pay - half
            d[pao] -= half + 300 * honba
        else:
            d[loser] -= pay + 300 * honba
        d[winner] += pay + 300 * honba
    d[winner] += 1000 * sticks
    return d[0], d[1], d[2], d[3]


def win_points(*, han: int, fu: int, yakuman: int = 0, winner: int, dealer: int, is_tsumo: bool) -> int:
    """牌谱里“这手牌的点数”（AGARI 的 ten 第二个数）：荣和是放铳者付的基本支付额，自摸是三家支付额之和；不含本场与供托。"""
    base = base_points(han, fu, yakuman)
    if is_tsumo:
        if winner == dealer:
            return 3 * ceil100(2 * base)
        return ceil100(2 * base) + 2 * ceil100(base)
    return ceil100((6 if winner == dealer else 4) * base)


@dataclass(frozen=True)
class Win:
    """一个和了者。han 是总番数（含宝牌、赤宝牌、里宝牌）；役满手牌 han 随意，yakuman 为倍数。"""
    winner: int
    han: int
    fu: int
    yakuman: int = 0
    pao: int | None = None


def ron_order(winners: Sequence[int], loser: int) -> list[int]:
    """荣和的和了者顺序：从放铳者的下家起按逆时针数先到的在前（头跳的优先顺序）。"""
    return sorted(winners, key=lambda w: (w - loser) % 4)


def score_hand(wins: Sequence[Win], *, dealer: int, is_tsumo: bool, loser: int | None, honba: int, sticks: int
               ) -> tuple[int, int, int, int]:
    """一局里全部和了者的四家点数变动合计。单家和了与自摸直接算；双响时本场和供托归第一个和了者。
    三家和了是流局，这里拒绝。"""
    if not wins:
        raise ValueError("no winner")
    if is_tsumo:
        if len(wins) != 1:
            raise ValueError("tsumo has exactly one winner")
        w = wins[0]
        return score_win(han=w.han, fu=w.fu, yakuman=w.yakuman, winner=w.winner, dealer=dealer, is_tsumo=True,
                         honba=honba, sticks=sticks, pao=w.pao)
    if loser is None:
        raise ValueError("ron needs a loser")
    if len(wins) > 2:
        raise ValueError("three winners on one discard is an abortive draw (ron3), not a win")
    order = ron_order([w.winner for w in wins], loser)
    by_seat = {w.winner: w for w in wins}
    if len(by_seat) != len(wins):
        raise ValueError("duplicate winner")
    total = [0, 0, 0, 0]
    for i, seat in enumerate(order):
        w = by_seat[seat]
        d = score_win(han=w.han, fu=w.fu, yakuman=w.yakuman, winner=seat, dealer=dealer, is_tsumo=False, loser=loser,
                      honba=honba if i == 0 else 0, sticks=sticks if i == 0 else 0, pao=w.pao)
        for s in range(4):
            total[s] += d[s]
    return total[0], total[1], total[2], total[3]
