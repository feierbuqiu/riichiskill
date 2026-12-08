"""和了牌型的固定番符模型：由还原出的和了者牌型（hora_state.py）用 mahjong 库算出“不含里宝的番数 han0”、符数 fu，以及是否役满。

雀魂的数据里没有番数和符数，只有每个和了的点数变动与里宝指示牌；里宝的修正项需要“如果里宝指示牌不同，点数会怎样变”，
所以番符由这个固定模型给出。模型只用里宝揭示之前就已确定的信息（牌型、副露、场风与自风、宝牌指示牌、立直与一发等场况），
因此它是里宝节点之前信息的固定函数；修正项的零期望不依赖模型是否准确（见 ura.py 的说明），模型不准只会让方差缩减变小。

规则选项按雀魂段位场：有食断、有赤宝牌（三赤）、有双倍役满、没有切上满贯、食平和形副底 30 符、平和自摸 20 符、人和按 5 番（不当役满）。
同一牌型有多种拆法时由库取不含里宝时点数最高的那一种；里宝出现后另一种拆法可能更高，这种情形不单独处理。
"""
from __future__ import annotations

from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld

from riichiskill.tiles import FIVE_34, RED_37, to34

from .hora_state import (F_CHANKAN, F_CHIIHOU, F_DOUBLE, F_HAITEI, F_HOUTEI, F_IPPATSU, F_RENHOU, F_RIICHI, F_RINSHAN,
                         F_TENHOU, F_TSUMO)

EAST = 27           # mahjong 库里风牌的 type34：东 27 南 28 西 29 北 30

ST_OK = 0
ST_YAKUMAN = 1
ST_FAIL = 2         # 牌型无法还原成和牌（张数、副露、库报错）


def _options() -> OptionalRules:
    return OptionalRules(has_open_tanyao=True, has_aka_dora=True, has_double_yakuman=True, kiriage=False,
                         fu_for_open_pinfu=True, fu_for_pinfu_tsumo=False, renhou_as_yakuman=False)


def _fresh_pool() -> dict[int, list[int]]:
    p: dict[int, list[int]] = {}
    for t in range(34):
        p[t] = [4 * t + 1, 4 * t + 2, 4 * t + 3] if t in FIVE_34 else [4 * t, 4 * t + 1, 4 * t + 2, 4 * t + 3]
    for t, r in zip(FIVE_34, RED_37):
        p[r] = [4 * t]
    return p


_MELD_TYPE = {1: (Meld.CHI, True), 2: (Meld.PON, True), 3: (Meld.KAN, True), 4: (Meld.KAN, False), 5: (Meld.SHOUMINKAN, True)}


def evaluate_winner(hand37, melds, nmeld: int, win37: int, flags: int, seat: int, dealer: int, bakaze: int, dora37) -> tuple[int, int, int]:
    """一个和了者的 (状态, han0, 符)。
    hand37：门内牌（含和了牌）的 type37 计数（长度 37）；melds：(4,5) 数组 [种类 1 吃 2 碰 3 大明杠 4 暗杠 5 加杠, 牌 type37 × 4（没有为 255）]；
    win37：和了牌 type37；flags：hora_state 的位；dora37：已翻开的宝牌指示牌 type37 列表。
    状态 ST_OK 时 han0 含宝牌、赤宝牌、一发等，不含里宝；役满返回 ST_YAKUMAN（han0 与符记 0）。"""
    pool = _fresh_pool()
    tiles: list[int] = []
    mobj: list[Meld] = []
    try:
        for i in range(nmeld):
            kind = int(melds[i][0])
            ids = []
            for c in range(1, 5):
                t = int(melds[i][c])
                if t == 255:
                    continue
                ids.append(pool[t].pop())
            mt, opened = _MELD_TYPE[kind]
            mobj.append(Meld(meld_type=mt, tiles=ids, opened=opened))
            tiles.extend(ids)
        win_id = -1
        for t in range(37):
            n = int(hand37[t])
            for _ in range(n):
                tid = pool[t].pop()
                tiles.append(tid)
                if t == win37:
                    win_id = tid
        if win_id < 0:
            return ST_FAIL, 0, 0
        riichi = bool(flags & F_RIICHI)
        dbl = bool(flags & F_DOUBLE)
        cfg = HandConfig(
            is_tsumo=bool(flags & F_TSUMO), is_riichi=riichi, is_ippatsu=bool(flags & F_IPPATSU),
            is_rinshan=bool(flags & F_RINSHAN), is_chankan=bool(flags & F_CHANKAN), is_haitei=bool(flags & F_HAITEI),
            is_houtei=bool(flags & F_HOUTEI), is_daburu_riichi=dbl, is_tenhou=bool(flags & F_TENHOU),
            is_chiihou=bool(flags & F_CHIIHOU), is_renhou=bool(flags & F_RENHOU),
            player_wind=EAST + (seat - dealer) % 4, round_wind=EAST + bakaze, options=_options())
        dora = [4 * to34(int(c)) for c in dora37]
        res = HandCalculator.estimate_hand_value(tiles, win_id, mobj, dora, cfg)
    except Exception:       # noqa: BLE001  牌型还原失败（张数不符、库的内部检查）
        return ST_FAIL, 0, 0
    if res.error is not None or res.han is None:
        return ST_FAIL, 0, 0
    if any(getattr(y, "is_yakuman", False) for y in (res.yaku or [])):
        return ST_YAKUMAN, 0, 0
    return ST_OK, int(res.han), int(res.fu)


def hand34_of(hand37, melds, nmeld: int) -> list[int]:
    """和了者 14 枚牌（含暗杠、杠的 4 枚）里各牌种（type34）的枚数，赤五按五算。"""
    h = [0] * 34
    for t in range(37):
        n = int(hand37[t])
        if n:
            h[to34(t)] += n
    for i in range(nmeld):
        for c in range(1, 5):
            t = int(melds[i][c])
            if t != 255:
                h[to34(t)] += 1
    return h
