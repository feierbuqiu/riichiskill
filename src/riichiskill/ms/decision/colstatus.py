"""MS-3 第二步：座位级计数表逐列的“雀魂里能不能算、含义有没有变”清单（A 通道、B 通道分开）。

雀魂两种牌谱格式：
  A（新格式）：每个 hora / ryukyoku 带点数变动，有杠宝牌（dora 事件）和里宝指示牌；2023-05-23 及以前的对局里亲家的第一个 tsumo 是转换工具指定的牌
              （14 枚里序号最大的一枚，不是真实摸牌），2023-05-24 起是真实摸牌。
  B（旧格式，只有玉之间）：没有点数变动（由下一小局的开局点数反推，每个对局最后一个小局推不出，记为 0）、没有杠宝牌事件、里宝指示牌是占位的假牌；
              亲家的第一个 tsumo 一律是指定牌。
座位级计数内核（riichiskill.ms.decision.kernel）不用里宝；用到点数变动、杠宝牌、亲家第一摸的列只有下面几类，其余列的定义与天凤一列对一列相同。
"""
from __future__ import annotations

from . import schema as S

SAME = "相同"
T_PREFIX = ("t3_", "t2_", "t1_", "t0_")
VALUE_SUMS = ("agari_val_sum", "houju_val_sum", "agari_riichi_val_sum", "agari_open_val_sum")
VALUE_NS = ("agari_val_n", "houju_val_n", "agari_riichi_val_n", "agari_open_val_n")
DORA_COLS = ("rch_dora_sum", "call_dora_sum")
PUB_COLS = ("rch_wait_self_sum",)

NOTE_T = ("首达时刻 t_k：亲家在“亲家第一摸为指定牌”的小局里，开局（第 0 巡）那个 13 枚状态的观测记为缺失（真实的 13 枚状态推不出来），"
          "所以亲家的 t_k 偏大、t_k 的小局数少一些；其他座位、其他巡目不受影响")


def status(name: str) -> tuple[str, str, bool, bool, str]:
    """返回 (A 通道说明, B 通道说明, A 通道是否有变, B 通道是否有变, 备注)。"""
    if name.startswith(T_PREFIX):
        return ("2023-05-23 及以前的对局：亲家第 0 巡观测缺失；2023-05-24 起相同", "每个小局的亲家第 0 巡观测缺失", True, True, NOTE_T)
    if name in VALUE_SUMS:
        return (SAME + "（点数变动由事件给出）",
                "变：只累计点数变动推得出的和了（每个对局最后一个小局的和了不计入；双响的第二个和了者取第一个 hora 上记的点数变动）；"
                "平均点数 = 本列 ÷ 对应的有效次数列", False, True, "和了点数 = 所有非和了者付出之和 − 300×本场")
    if name in VALUE_NS:
        return ("新增列，等于对应的次数列", "新增列：只数点数推得出的和了，比对应的次数列少（少的是每个对局最后一个小局里的和了）", False, True,
                "平均点数的分母")
    if name in DORA_COLS:
        return (SAME + "（杠宝牌指示牌已计入）", "变：缓存里没有杠宝牌事件，杠之后新翻开的宝牌指示牌没有计入，杠之后的宝牌枚数偏少", False, True,
                "不含里宝（A、B 都不用里宝）")
    if name in PUB_COLS:
        return (SAME + "（杠宝牌指示牌已计入公开牌）", "变：杠宝牌指示牌没有计入公开牌，杠之后的剩余枚数偏多", False, True, "")
    if name == "ry_n":
        return ("含义相同；目录库在 A 通道没有中途流局的原因，牌山摸完时同时发生的三家和、四杠散了仍记为荒牌（极少）",
                "相同（牌山摸完时的四杠散了、三家和按目录库的原因改回）", False, False, "")
    if name == "n_oya_desig":
        return ("追加的诊断列", "追加的诊断列", False, False, "本家是亲家且亲家第一摸为指定牌的小局数")
    return (SAME, SAME, False, False, "")


def table() -> list[dict]:
    rows = []
    for i, n in enumerate(S.NAMES):
        a, b, ca, cb, note = status(n)
        rows.append(dict(col=i, name=n, group=int(S.GROUP[i]), definition=S.DESC[i], channel_A=a, channel_B=b, changed_A=ca, changed_B=cb,
                         note=note))
    return rows
