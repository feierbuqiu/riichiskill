"""小局转移函数：由一局的起始状态与这一局的结果，推出下一局的起始状态，或者“对局结束”加四家终局点数与名次。

只依赖输入，不读任何牌谱：和了者是谁、亲家是否听牌、四家点数变动、立直成立的座位都由调用者给出，
所以可以对“假设的点数变动”（比如里宝少中一枚）使用。

约定
    state.points      本局开始时的四家点数；state.sticks 是本局开始时场上的供托棒数（不含本局新成立的立直）
    result.delta      四家点数变动：和了时含本场与供托的收取（即 points.score_hand 的输出），流局时是罚符
                      （荒牌、流し满贯的听牌费，途中流局全 0）；不含本局立直成立时各自付出的 1000
    result.riichi     本局立直宣言成立的座位，每人在本局付出 1000，供托棒数相应增加
    本局结束后的点数 = state.points + result.delta − 1000 × (立直成立者)
局数编号 round_no：0..3 东一到东四，4..7 南一到南四，8..11 西一到西四；亲家座位由 state.dealer 给出
（无连庄累积时 = round_no mod 4）。

规则（天凤四人东南战）见下面的 Rules 与 TENHOU；规则表和核对结果在交回报告与 results/scoring_checks/。
天凤的规则在 2009–2010 年有过两处改动，用 rules_for_game(对局编号) 按对局开局时间取对应的规则。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

AGARI = "agari"
EXHAUST = "exhaust"          # 荒牌平局
NAGASHI = "nm"               # 流し满贯
ABORTIVE = frozenset({"yao9", "reach4", "ron3", "kan4", "kaze4"})   # 途中流局
DRAW_BY_TENPAI = frozenset({EXHAUST, NAGASHI})
RESULT_KINDS = frozenset({AGARI}) | DRAW_BY_TENPAI | ABORTIVE

SOUTH4 = 7
WEST4 = 11


@dataclass(frozen=True)
class KyokuState:
    round_no: int
    honba: int
    sticks: int
    dealer: int
    points: tuple[int, int, int, int]


@dataclass(frozen=True)
class KyokuResult:
    kind: str
    delta: tuple[int, int, int, int]
    riichi: tuple[int, ...] = ()
    winners: tuple[int, ...] = ()
    dealer_tenpai: bool = False


@dataclass(frozen=True)
class GameEnd:
    points: tuple[int, int, int, int]       # 终局点数：剩余供托已归一位
    ranks: tuple[int, int, int, int]        # 名次 1..4；同分时座位编号小的靠前
    reason: str
    leftover_sticks: int = 0


@dataclass(frozen=True)
class Rules:
    """终局规则的开关。默认值就是现行天凤四人东南战（TENHOU）；前几项是早期规则与对照实验用的取值。"""
    bust_below: int = 0                       # 有人点数严格小于它即结束
    target: int = 30000                       # 南四局结束与西场结束的“达到”线（大于或等于）
    south4: int = SOUTH4                      # 正规的最后一局
    west4: int = WEST4                        # 延长战的最后一局（这一局亲家轮转时必定结束）
    agari_stop: bool = True                   # 南四局及西场：亲家和了，且亲家是一位并达到线，结束
    tenpai_stop: bool = True                  # 南四局及西场：亲家荒牌（或流し满贯）听牌，且亲家是一位并达到线，结束
    stop_applies_to_abortive: bool = False    # 途中流局时亲家止也适用（实际不适用）
    west_end_on_any_hand: bool = False        # 西场：亲家连庄时只要有人达到线就结束（实际不是：只看亲家是不是一位）
    count_leftover_sticks_for_target: bool = False   # 判断“达到线”时一位是否先加上剩余供托（实际不加）
    west4_end_even_if_renchan: bool = False   # 西四局亲家连庄也结束（实际不结束，连庄继续）


TENHOU = Rules()

# 早期规则（由全部对局核对得出，边界日期只能框定在区间内，见交回报告）：
#   2010-06-01 之前没有“听牌止”：南四局和西场里亲家荒牌听牌且是一位并达到线时仍然连庄；
#   2009 年夏之前西四局亲家轮转后若没人达到线，对局继续往下打（只在 2 个对局里出现过）。
TENHOU_BEFORE_2010_06 = replace(TENHOU, tenpai_stop=False)
TENHOU_EARLY_2009 = replace(TENHOU, tenpai_stop=False, west4=32)

# 对局开局时间（对局编号前十位：年月日时，日本时间）的分界。分界点取在数据允许的区间内：
#   听牌止：2010-06-01 06:02 的对局没有，2010-06-01 19:08 的对局有
#   西四局之后继续：2009-06-18 22:10 的对局有，2009-08-16 06:30 的对局没有（取首个带洗牌种子的对局的开局时间）
TENPAI_STOP_FROM = "2010060112"
WEST_EXTENSION_UNTIL = "2009072218"


def rules_for_game(game_id: str) -> Rules:
    """按对局开局时间（对局编号前十位）取规则。"""
    t = game_id[:10]
    if t >= TENPAI_STOP_FROM:
        return TENHOU
    if t >= WEST_EXTENSION_UNTIL:
        return TENHOU_BEFORE_2010_06
    return TENHOU_EARLY_2009


def ranks_of(points: Sequence[int]) -> tuple[int, int, int, int]:
    """名次：点数从高到低；同分时座位编号小的靠前（0 号座是起家）。"""
    order = sorted(range(4), key=lambda i: (-points[i], i))
    r = [0] * 4
    for pos, seat in enumerate(order):
        r[seat] = pos + 1
    return r[0], r[1], r[2], r[3]


def settle(points: Sequence[int], leftover_sticks: int, reason: str) -> GameEnd:
    """终局：剩余供托棒（每根 1000）全部归点数最高者（同分取座位编号小的），然后定名次。"""
    top = min(range(4), key=lambda i: (-points[i], i))
    final = list(points)
    final[top] += 1000 * leftover_sticks
    return GameEnd(tuple(final), ranks_of(final), reason, leftover_sticks)


def after_points(state: KyokuState, result: KyokuResult) -> tuple[int, int, int, int]:
    """本局结束后的四家点数（供托棒的分配之前）。"""
    p = list(state.points)
    for i in range(4):
        p[i] += result.delta[i]
    for s in result.riichi:
        p[s] -= 1000
    return p[0], p[1], p[2], p[3]


def dealer_continues(state: KyokuState, result: KyokuResult) -> bool:
    """亲家是否连庄（不含终局判断）。和了：亲家在和了者里；荒牌与流し满贯：亲家听牌；途中流局：一律连庄。"""
    k = result.kind
    if k == AGARI:
        return state.dealer in result.winners
    if k in DRAW_BY_TENPAI:
        return result.dealer_tenpai
    if k in ABORTIVE:
        return True
    raise ValueError(f"unknown result kind {k!r}")


def next_kyoku(state: KyokuState, result: KyokuResult, rules: Rules = TENHOU) -> KyokuState | GameEnd:
    """下一局的起始状态，或者对局结束。

    本场：亲家和了连庄时 +1，闲家和了清零；流局（荒牌、流し满贯、途中流局）一律 +1。
    供托：和了者收走全部供托，下一局为 0；流局时累计（起始供托加本局立直成立数）。
    亲家：连庄不变；否则轮到下家，局数 +1。
    结束：先判飞（任何一局），再按局数分支，见 Rules。
    """
    kind = result.kind
    pts = after_points(state, result)
    if kind == AGARI:
        if not result.winners:
            raise ValueError("agari without winners")
        sticks = 0                                    # 和了者收走全部供托
    else:
        sticks = state.sticks + len(result.riichi)
    continues = dealer_continues(state, result)

    # 1 飞：有人点数低于 0 即结束，不论第几局
    if min(pts) < rules.bust_below:
        return settle(pts, sticks, "bust")

    top = min(range(4), key=lambda i: (-pts[i], i))
    top_pts = pts[top] + (1000 * sticks if rules.count_leftover_sticks_for_target else 0)
    r = state.round_no

    if continues:
        if r >= rules.south4:
            if r > rules.south4 and rules.west_end_on_any_hand and top_pts >= rules.target:
                return settle(pts, sticks, "west_target")
            if top == state.dealer and top_pts >= rules.target:
                if kind == AGARI and rules.agari_stop:
                    return settle(pts, sticks, "dealer_stop_agari")
                if kind in DRAW_BY_TENPAI and rules.tenpai_stop:
                    return settle(pts, sticks, "dealer_stop_tenpai")
                if kind in ABORTIVE and rules.stop_applies_to_abortive:
                    return settle(pts, sticks, "dealer_stop_abortive")
            if r >= rules.west4 and rules.west4_end_even_if_renchan:
                return settle(pts, sticks, "west4_end")
        return KyokuState(r, state.honba + 1, sticks, state.dealer, pts)

    # 亲家轮转
    honba = 0 if kind == AGARI else state.honba + 1
    nxt_dealer = (state.dealer + 1) % 4
    if r < rules.south4:
        return KyokuState(r + 1, honba, sticks, nxt_dealer, pts)
    if r == rules.south4:
        if top_pts >= rules.target:
            return settle(pts, sticks, "south4_target")
        return KyokuState(r + 1, honba, sticks, nxt_dealer, pts)
    # 西场
    if top_pts >= rules.target:
        return settle(pts, sticks, "west_target")
    if r >= rules.west4:
        return settle(pts, sticks, "west4_end")
    return KyokuState(r + 1, honba, sticks, nxt_dealer, pts)
