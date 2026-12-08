"""小局表（CORE-2 第一部分）：从天凤原始 XML 的 INIT / REACH / AGARI / RYUUKYOKU 标签逐局取出起始状态与结果。

一行是一个对局里的一个小局。点数单位是点（不是百点），座位 0 是起家，日期等对局级信息在 games 表里。

列的含义：
  kyoku        该局在对局里的序号（INIT 的第几个，从 0 数），与 hora.kyoku、ryuukyoku.kyoku 对应
  round_no     INIT seed 的第一个数：0..3 东一到东四，4..7 南一到南四，8 以上西入
  honba        本场数（INIT seed 第二个数）
  sticks       本局开始时场上的供托棒数（INIT seed 第三个数，不含本局新成立的立直）
  dealer       亲家座位（INIT oya）
  pts0..3      四家起始点数
  dora_ind_*   开局宝牌指示牌（INIT seed 第六个数；id136 是天凤实物编号，t37 是项目统一编码）
  result_kind  'agari' 和了；流局取 RYUUKYOKU 的 type（exhaust 荒牌，yao9 九种九牌，reach4 四家立直，ron3 三家和，
               kan4 四开杠，kaze4 四风连打，nm 流し满贯）；一个结果标签也没有时为 'none'
  n_agari      这一局的 AGARI 标签数（0、1、2；双响为 2）
  winner_mask  和了者座位的位掩码（座位 i 对应第 i 位）；流局为 0
  loser        放铳者座位；自摸、流局为空；双响时两个和了者的放铳者相同
  is_tsumo     自摸为真；荣和为假；流局为空
  delta0..3    四家点数变动合计（双响时两个 AGARI 的变动相加）：取 sc 里的变动值。和了时含本场与供托的收取，
               不含本局立直成立时各自付出的 1000
  pre0..3      结果标签里记录的“结果发生时的点数”（取该局第一个结果标签 sc 的第一个数；此时本局成立的立直已扣 1000）
  tenpai_mask  RYUUKYOKU 里亮出手牌的座位位掩码（荒牌与流し满贯即听牌者；途中流局只表示亮牌）；其余为 0
  n_riichi     本局立直宣言成立的次数（REACH step=2）
  riichi_seats 立直宣言成立的座位，按成立先后排列
  has_owari    这一局的结果标签带 owari（即对局的最后一局）
"""
from __future__ import annotations

import re

import pyarrow as pa

from riichiskill.data.tenhou_xml import T37_AKA, T37_NOAKA, attrs_of

_b = pa.bool_()
_i8, _i16, _i32 = pa.int8(), pa.int16(), pa.int32()
_u8 = pa.uint8()
_s = pa.string()

KYOKU = pa.schema([
    ("game_id", _s), ("kyoku", _i16), ("rule_type", _i16),
    ("round_no", _i8), ("honba", _i8), ("sticks", _i8), ("dealer", _i8),
    ("pts0", _i32), ("pts1", _i32), ("pts2", _i32), ("pts3", _i32),
    ("dora_ind_id136", _u8), ("dora_ind_t37", _u8),
    ("result_kind", _s), ("n_agari", _i8), ("winner_mask", _i8), ("loser", _i8), ("is_tsumo", _b),
    ("delta0", _i32), ("delta1", _i32), ("delta2", _i32), ("delta3", _i32),
    ("pre0", _i32), ("pre1", _i32), ("pre2", _i32), ("pre3", _i32),
    ("tenpai_mask", _i8), ("n_riichi", _i8), ("riichi_seats", pa.list_(_i8)), ("has_owari", _b),
])

_TAG_RE = re.compile(r"<(GO|INIT|REACH|AGARI|RYUUKYOKU)\b([^>]*)>")


def _ints(s: str | None) -> list[int]:
    if not s:
        return []
    return [int(x) for x in s.split(",") if x != ""]


def _finish(game_id: str, k: int, rule_type, t37, cur: dict) -> tuple:
    n_agari = cur["n_agari"]
    if n_agari > 0:
        kind = "agari"
    elif cur["ryuu_type"] is not None:
        kind = cur["ryuu_type"]
    else:
        kind = "none"
    pre = cur["pre"] or [None] * 4
    delta = cur["delta"]
    return (
        game_id, k, rule_type,
        cur["round_no"], cur["honba"], cur["sticks"], cur["dealer"],
        cur["pts"][0], cur["pts"][1], cur["pts"][2], cur["pts"][3],
        cur["dora"], t37[cur["dora"]],
        kind, n_agari, cur["winner_mask"], cur["loser"], cur["is_tsumo"],
        delta[0], delta[1], delta[2], delta[3],
        pre[0], pre[1], pre[2], pre[3],
        cur["tenpai_mask"], len(cur["riichi"]), cur["riichi"], cur["has_owari"],
    )


def scan_kyoku(game_id: str, xml: str) -> list[tuple]:
    """把一个对局的 XML 扫成小局表的行（元组顺序与 KYOKU 一致）。扫不出任何 INIT 时返回空列表。
    属性转换出错（ValueError、KeyError、IndexError）时向上抛，由调用者记为这个对局的解析失败。"""
    rows: list[tuple] = []
    cur: dict | None = None
    rule_type = None
    t37 = T37_AKA
    k = -1
    for m in _TAG_RE.finditer(xml):
        tag = m.group(1)
        if tag == "INIT":
            if cur is not None:
                rows.append(_finish(game_id, k, rule_type, t37, cur))
            a = attrs_of(m.group(2))
            seed = _ints(a["seed"])
            ten = _ints(a["ten"])
            if len(seed) != 6 or len(ten) != 4:
                raise ValueError("INIT")
            k += 1
            cur = {
                "round_no": seed[0], "honba": seed[1], "sticks": seed[2], "dora": seed[5],
                "dealer": int(a["oya"]), "pts": [x * 100 for x in ten],
                "result": False, "ryuu_type": None, "n_agari": 0, "winner_mask": 0, "loser": None, "is_tsumo": None,
                "delta": [0, 0, 0, 0], "pre": None, "tenpai_mask": 0, "riichi": [], "has_owari": False,
            }
        elif tag == "REACH":
            if cur is not None and 'step="2"' in m.group(2):
                cur["riichi"].append(int(attrs_of(m.group(2))["who"]))
        elif tag == "AGARI" or tag == "RYUUKYOKU":
            if cur is None:
                raise ValueError("result before INIT")
            a = attrs_of(m.group(2))
            sc = _ints(a["sc"])
            if len(sc) != 8:
                raise ValueError("sc")
            if cur["pre"] is None:
                cur["pre"] = [sc[0] * 100, sc[2] * 100, sc[4] * 100, sc[6] * 100]
            for i in range(4):
                cur["delta"][i] += sc[2 * i + 1] * 100
            if "owari" in a:
                cur["has_owari"] = True
            if tag == "AGARI":
                who, frm = int(a["who"]), int(a["fromWho"])
                cur["n_agari"] += 1
                cur["winner_mask"] |= 1 << who
                cur["is_tsumo"] = who == frm
                cur["loser"] = None if who == frm else frm
            else:
                cur["ryuu_type"] = a.get("type") or "exhaust"
                cur["tenpai_mask"] = sum(1 << i for i in range(4) if ("hai%d" % i) in a)
        elif tag == "GO":
            if rule_type is None:
                try:
                    rule_type = int(attrs_of(m.group(2))["type"])
                except (KeyError, ValueError):
                    rule_type = None
                else:
                    t37 = T37_NOAKA if rule_type & 0x02 else T37_AKA
    if cur is not None:
        rows.append(_finish(game_id, k, rule_type, t37, cur))
    return rows
