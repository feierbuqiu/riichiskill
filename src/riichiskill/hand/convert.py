"""手牌的文字表示与 34 种枚数数组之间的转换。

字符串写法同常见的牌理记法：``123m456p789s1122z``。m 万、p 筒、s 索、z 字（1z 东 … 7z 中）。
数牌里的 0 表示赤五，并入五。
"""
from __future__ import annotations

import numpy as np

from riichiskill.tiles import MJAI_TO_37, to34

_SUIT_BASE = {"m": 0, "p": 9, "s": 18, "z": 27}
_HONOR_NAMES = ("东", "南", "西", "北", "白", "发", "中")


def counts_from_string(s: str) -> np.ndarray:
    """``"123m456p789s1122z"`` → uint8[34]。"""
    counts = np.zeros(34, np.uint8)
    digits: list[str] = []
    for ch in s.replace(" ", ""):
        if ch.isdigit():
            digits.append(ch)
        elif ch in _SUIT_BASE:
            for d in digits:
                n = int(d)
                if ch == "z":
                    if not 1 <= n <= 7:
                        raise ValueError(f"字牌只有 1z..7z：{d}z")
                    idx = 27 + n - 1
                else:
                    if n == 0:
                        n = 5
                    if not 1 <= n <= 9:
                        raise ValueError(f"数牌只有 1..9（0 为赤五）：{d}{ch}")
                    idx = _SUIT_BASE[ch] + n - 1
                counts[idx] += 1
            digits = []
        else:
            raise ValueError(f"无法识别的字符：{ch!r}")
    if digits:
        raise ValueError("字符串末尾缺少花色字母")
    return counts


def tile_name34(t: int) -> str:
    """type34 → 短名，如 5m、东。"""
    if t >= 27:
        return _HONOR_NAMES[t - 27]
    return f"{t % 9 + 1}{'mps'[t // 9]}"


def counts_to_string(counts) -> str:
    """uint8[34] → 牌理记法（按 m p s z 顺序，每种花色内从小到大）。"""
    a = np.asarray(counts)
    out = []
    for suit, base, n in (("m", 0, 9), ("p", 9, 9), ("s", 18, 9), ("z", 27, 7)):
        digits = "".join(str(i + 1) * int(a[base + i]) for i in range(n))
        if digits:
            out.append(digits + suit)
    return "".join(out)


def counts_from_mjai(names) -> np.ndarray:
    """mjai 牌名列表（``1m``…``9s``、``E S W N P F C``、``5mr 5pr 5sr``）→ uint8[34]。"""
    counts = np.zeros(34, np.uint8)
    for nm in names:
        counts[to34(MJAI_TO_37[nm])] += 1
    return counts


