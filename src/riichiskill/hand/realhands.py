"""从 mjai 事件流里取手牌快照（核对向听数用）。只读牌谱，不写。

对一个半庄的事件流逐行重放，维护四家未副露部分的 type34 枚数和各家副露组数，取下面几类快照：
  deal     每局开始时四家各 13 枚配牌
  draw     摸牌之后（含岭上牌）摸牌者的手牌（14−3m 枚）
  discard  打牌之后打牌者的手牌（13−3m 枚）
  call     吃、碰之后（还没打牌）副露者的手牌（14−3m 枚）
  kan      杠之后（还没摸岭上牌）杠者的手牌（13−3m 枚）
  agari    和了时和了者的手牌（含和了牌，14−3m 枚）
每个快照是 (counts uint8[34], n_meld, kind)。
"""
from __future__ import annotations

import json

import numpy as np

from riichiskill.tiles import MJAI_TO_37, to34

KINDS = ("deal", "draw", "discard", "call", "kan", "agari")
_T34 = {name: to34(i) for name, i in MJAI_TO_37.items()}


def snapshots_from_events(events_text: str, rng: np.random.Generator, n_other: int = 50, stats: dict | None = None):
    """返回该半庄的快照列表。deal 和 agari 全取，其余按均匀随机取 n_other 个。
    stats 是个计数字典，用来记录守恒检查的失败次数（枚数与副露数对不上）。"""
    hands = np.zeros((4, 34), np.int16)
    melds = [0] * 4
    fixed: list[tuple[np.ndarray, int, int]] = []       # deal 与 agari
    others: list[tuple[np.ndarray, int, int]] = []
    last_tile = None                                    # 最近一次打出的牌（或加杠的牌），荣和用
    last_actor = None
    bad = 0

    def snap(seat, kind, extra_tile=None):
        nonlocal bad
        c = hands[seat].copy()
        if extra_tile is not None:
            c[extra_tile] += 1
        n = int(c.sum())
        m = melds[seat]
        if c.min() < 0 or c.max() > 4 or n not in (13 - 3 * m, 14 - 3 * m):
            bad += 1
            return None
        return (c.astype(np.uint8), m, KINDS.index(kind))

    for line in events_text.split("\n"):
        if not line.strip():
            continue
        e = json.loads(line)
        ty = e["type"]
        if ty == "start_kyoku":
            hands[:] = 0
            melds = [0] * 4
            for seat in range(4):
                for nm in e["tehais"][seat]:
                    hands[seat, _T34[nm]] += 1
                s = snap(seat, "deal")
                if s is not None:
                    fixed.append(s)
        elif ty == "tsumo":
            a = e["actor"]
            hands[a, _T34[e["pai"]]] += 1
            s = snap(a, "draw")
            if s is not None:
                others.append(s)
        elif ty == "dahai":
            a = e["actor"]
            t = _T34[e["pai"]]
            hands[a, t] -= 1
            last_tile, last_actor = t, a
            s = snap(a, "discard")
            if s is not None:
                others.append(s)
        elif ty in ("chi", "pon"):
            a = e["actor"]
            for nm in e["consumed"]:
                hands[a, _T34[nm]] -= 1
            melds[a] += 1
            s = snap(a, "call")
            if s is not None:
                others.append(s)
        elif ty == "daiminkan":
            a = e["actor"]
            for nm in e["consumed"]:
                hands[a, _T34[nm]] -= 1
            melds[a] += 1
            s = snap(a, "kan")
            if s is not None:
                others.append(s)
        elif ty == "ankan":
            a = e["actor"]
            for nm in e["consumed"]:
                hands[a, _T34[nm]] -= 1
            melds[a] += 1
            s = snap(a, "kan")
            if s is not None:
                others.append(s)
        elif ty == "kakan":
            a = e["actor"]
            t = _T34[e["pai"]]
            hands[a, t] -= 1
            last_tile, last_actor = t, a
            s = snap(a, "kan")
            if s is not None:
                others.append(s)
        elif ty == "hora":
            a, tg = e["actor"], e["target"]
            if a == tg:                                  # 自摸：手牌已含和了牌
                s = snap(a, "agari")
            elif last_tile is not None and last_actor == tg:
                s = snap(a, "agari", extra_tile=last_tile)
            else:
                s = None
            if s is not None:
                fixed.append(s)
    if stats is not None:
        stats["bad_snapshots"] = stats.get("bad_snapshots", 0) + bad
    out = list(fixed)
    if others:
        k = min(n_other, len(others))
        pick = rng.choice(len(others), size=k, replace=False)
        out.extend(others[i] for i in pick)
    return out
