"""天凤原始牌谱（mjlog XML）的解析：用正则逐标签扫描，不用会展开实体的 XML 解析器。

下载物按不可信数据处理：gzip 解压设 5 MB 上限；只匹配固定的几种标签；属性值只用 int/float 转换，转换失败就把这个对局记为解析失败。
本模块只做纯函数，不读写文件。表的列定义在 catalog_schema.py。

规则类型 GO type 的位标志（公开资料 + 本项目用全部对局核对，见实现细则第十二章）：
    0x01 联机标志（本项目只照实记录，不解释）
    0x02 赤宝牌：该位为 0 表示有赤
    0x04 喰断：该位为 0 表示允许喰断
    0x08 东南战（半庄）
    0x10 三人麻将
    0x20、0x80 房间：(0x20, 0x80) 组合 = 一般 / 上级 / 特上 / 凤凰（0 / 1 / 2 / 3）
    0x40 速
"""
from __future__ import annotations

import re
import zlib
from urllib.parse import unquote

from riichiskill.tiles import id136_to_37

MAX_XML_BYTES = 5_000_000
HEAD_BYTES = 8192

_TAG_RE = re.compile(r"<(SHUFFLE|GO|UN|INIT|AGARI|RYUUKYOKU|REACH)\b([^>]*)>")
_HEAD_RE = re.compile(r"<(SHUFFLE|GO|UN)\b([^>]*)>")
_ATTR_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"')

T37_AKA = tuple(id136_to_37(i, True) for i in range(136))
T37_NOAKA = tuple(id136_to_37(i, False) for i in range(136))

# 段位编码 -> 段数 d（凤凰桌：16 七段 … 19 十段，20 天凤位按十段配分算）
DAN_TO_D = {16: 7, 17: 8, 18: 9, 19: 10, 20: 10}
YAKU_DORA, YAKU_URA, YAKU_AKA = 52, 53, 54
YAKU_RIICHI = (1, 21)                 # 立直、两立直


# ---------------------------------------------------------------- 解压

class XmlDecodeError(Exception):
    """gzip 内容不可用；args[0] 是简短的原因代码。"""


def gunzip_limited(blob, limit: int = MAX_XML_BYTES, prefix: int | None = None) -> bytes:
    """gzip 解压，输出上限 `limit` 字节。prefix 不为 None 时只取开头 prefix 字节（不要求流完整）。"""
    if blob is None:
        raise XmlDecodeError("blob_missing")
    if isinstance(blob, str):
        blob = blob.encode("utf-8", "replace")
    if len(blob) < 10 or blob[0] != 0x1F or blob[1] != 0x8B:
        raise XmlDecodeError("not_gzip")
    d = zlib.decompressobj(31)
    try:
        if prefix is not None:
            return d.decompress(blob, prefix)
        out = d.decompress(blob, limit + 1)
    except zlib.error:
        raise XmlDecodeError("gzip_error") from None
    if len(out) > limit:
        raise XmlDecodeError("too_large")
    if not d.eof:
        raise XmlDecodeError("gzip_truncated")
    return out


# ---------------------------------------------------------------- 规则类型

def decode_rule_type(t: int) -> dict:
    return {
        "is_hanchan": bool(t & 0x08),
        "is_sanma": bool(t & 0x10),
        "is_fast": bool(t & 0x40),
        "has_aka": not (t & 0x02),
        "has_kuitan": not (t & 0x04),
        "room": ((t >> 5) & 1) | (((t >> 7) & 1) << 1),
        "flag_0x01": bool(t & 0x01),
    }


# ---------------------------------------------------------------- 名次与净 PT

def ranks_from_scores(scores) -> list[int]:
    """名次：终局点数从高到低；同分时座位编号小的靠前（0 号座是起家）。返回每个座位的名次（1 起）。"""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    rank = [0] * len(scores)
    for r, i in enumerate(order):
        rank[i] = r + 1
    return rank


def net_pt(rank: int, dan: int | None) -> int | None:
    """按本人段位结算的凤凰桌东南战净 PT：一位 +90，二位 +45，三位 0，四位 −(15d+30)。
    段位编码不在 16..20 时返回 None。"""
    if dan is None:
        return None
    d = DAN_TO_D.get(dan)
    if d is None:
        return None
    if rank == 1:
        return 90
    if rank == 2:
        return 45
    if rank == 3:
        return 0
    if rank == 4:
        return -(15 * d + 30)
    return None


# ---------------------------------------------------------------- 属性

def attrs_of(body: str) -> dict[str, str]:
    return dict(_ATTR_RE.findall(body))


def _ints(s: str | None) -> list[int]:
    if not s:
        return []
    return [int(x) for x in s.split(",") if x != ""]


def decode_name(raw: str) -> str:
    return unquote(raw, encoding="utf-8", errors="replace")


def parse_header(text: str):
    """从开头一段文本里取（GO 的 type、lobby，是否有洗牌种子，第一个完整的 UN 属性字典）。
    “完整”指 n0..n3 四个属性都在；断线重连产生的只带一个名字的 UN 会被忽略。"""
    go = None
    has_seed = False
    un = None
    for m in _HEAD_RE.finditer(text):
        tag = m.group(1)
        if tag == "UN":
            if un is None:
                a = attrs_of(m.group(2))
                if "n0" in a and "n1" in a and "n2" in a and "n3" in a:
                    un = a
                    if go is not None:
                        break
        elif tag == "GO":
            if go is None:
                go = attrs_of(m.group(2))
        elif tag == "SHUFFLE":
            if m.group(2).find('seed="') >= 0 and not has_seed:
                a = attrs_of(m.group(2))
                has_seed = bool(a.get("seed"))
    return go, has_seed, un


class ParsedGame:
    __slots__ = ("go", "has_seed", "un", "inits", "agari", "ryuu", "owari", "reach2", "err", "last_kind")

    def __init__(self):
        self.go = None            # GO 属性字典
        self.has_seed = False
        self.un = None            # 第一个完整 UN 的属性字典
        self.inits = []           # 每局：(round, honba, sticks, dice0, dice1, dora_ind, ten[4], oya)
        self.agari = []           # [(局序号, 属性字典)]
        self.ryuu = []            # [(局序号, 属性字典)]
        self.owari = None         # owari 属性原文
        self.reach2 = []          # 每局成立的立直棒数（REACH step=2）
        self.err = None
        self.last_kind = None     # 'A' 或 'R'：最后一个结果标签


def parse_game(xml: str) -> ParsedGame:
    pg = ParsedGame()
    cur = -1
    try:
        for m in _TAG_RE.finditer(xml):
            tag = m.group(1)
            if tag == "INIT":
                a = attrs_of(m.group(2))
                s = _ints(a.get("seed"))
                ten = _ints(a.get("ten"))
                if len(s) != 6 or len(ten) != 4:
                    raise ValueError("INIT")
                pg.inits.append((s[0], s[1], s[2], s[3], s[4], s[5], [t * 100 for t in ten], int(a.get("oya", "-1"))))
                pg.reach2.append(0)
                cur += 1
            elif tag == "REACH":
                if cur >= 0 and 'step="2"' in m.group(2):
                    pg.reach2[cur] += 1
            elif tag == "AGARI" or tag == "RYUUKYOKU":
                a = attrs_of(m.group(2))
                if cur < 0:
                    raise ValueError("result before INIT")
                if tag == "AGARI":
                    pg.agari.append((cur, a))
                    pg.last_kind = "A"
                else:
                    pg.ryuu.append((cur, a))
                    pg.last_kind = "R"
                if pg.owari is None and "owari" in a:
                    pg.owari = a["owari"]
            elif tag == "UN":
                if pg.un is None:
                    a = attrs_of(m.group(2))
                    if "n0" in a and "n1" in a and "n2" in a and "n3" in a:
                        pg.un = a
            elif tag == "GO":
                if pg.go is None:
                    pg.go = attrs_of(m.group(2))
            elif tag == "SHUFFLE":
                if not pg.has_seed:
                    pg.has_seed = bool(attrs_of(m.group(2)).get("seed"))
    except (ValueError, IndexError) as e:
        pg.err = f"bad_attr:{e}"
    return pg


def parse_owari(s: str | None):
    """owari="s0,p0,s1,p1,s2,p2,s3,p3"：点数（以百点计）与终局得点（浮点）。解析不了返回 None。"""
    if not s:
        return None
    bits = s.split(",")
    if len(bits) < 8:
        return None
    try:
        pts = [int(bits[0]), int(bits[2]), int(bits[4]), int(bits[6])]
        pf = [float(bits[1]), float(bits[3]), float(bits[5]), float(bits[7])]
    except ValueError:
        return None
    return pts, pf


# ---------------------------------------------------------------- 行构造

def _seat_values(un: dict):
    names = [decode_name(un[f"n{i}"]) for i in range(4)]
    dan = _ints(un.get("dan"))
    rate = [float(x) for x in un.get("rate", "").split(",") if x != ""]
    sx = [x for x in un.get("sx", "").split(",") if x != ""]
    return names, dan, rate, sx


def hora_row(game_id: str, kyoku: int, seq: int, init: tuple, a: dict, t37):
    ba = _ints(a.get("ba"))
    ten = _ints(a.get("ten"))
    who = int(a["who"])
    from_who = int(a["fromWho"])
    sc = _ints(a.get("sc"))
    if len(ten) != 3 or len(sc) != 8 or not (0 <= who <= 3 and 0 <= from_who <= 3):
        raise ValueError("AGARI")
    yk = _ints(a.get("yaku"))
    if len(yk) % 2:
        raise ValueError("yaku")
    yids, yhan = yk[0::2], yk[1::2]
    hand = _ints(a.get("hai"))
    dora = _ints(a.get("doraHai"))
    ura = _ints(a.get("doraHaiUra"))
    machi = int(a["machi"])
    pao = a.get("paoWho")
    h_dora = h_ura = h_aka = 0
    for i, h in zip(yids, yhan):
        if i == YAKU_DORA:
            h_dora += h
        elif i == YAKU_URA:
            h_ura += h
        elif i == YAKU_AKA:
            h_aka += h
    # 立直：役里有立直/两立直；役满手牌不列役，但立直者必带里宝指示牌（数据里“带里宝指示牌”与“役里有立直”在非役满手牌上完全一致）
    riichi = any(i in YAKU_RIICHI for i in yids) or bool(ura)
    return (
        game_id, kyoku, seq, init[0], init[7],
        ba[0] if len(ba) > 0 else None, ba[1] if len(ba) > 1 else None,
        who, None if from_who == who else from_who, from_who == who, int(pao) if pao not in (None, "") else None,
        ten[0], ten[1], ten[2],
        sum(yhan), h_dora, h_aka, h_ura,
        yids, yhan, _ints(a.get("yakuman")), riichi,
        dora, [t37[x] for x in dora], ura, [t37[x] for x in ura],
        hand, [t37[x] for x in hand], _ints(a.get("m")),
        machi, t37[machi],
        sc[1] * 100, sc[3] * 100, sc[5] * 100, sc[7] * 100,
    )


def ryuu_row(game_id: str, kyoku: int, init: tuple, a: dict):
    ba = _ints(a.get("ba"))
    sc = _ints(a.get("sc"))
    if len(sc) != 8:
        raise ValueError("RYUUKYOKU")
    tp = [("hai%d" % i) in a for i in range(4)]
    return (
        game_id, kyoku, init[0], init[7],
        ba[0] if len(ba) > 0 else None, ba[1] if len(ba) > 1 else None,
        a.get("type") or "exhaust",
        sc[1] * 100, sc[3] * 100, sc[5] * 100, sc[7] * 100,
        tp[0], tp[1], tp[2], tp[3], sum(tp),
    )


def build_game_rows(game_id: str, year: int, date: str, db_flags: tuple, pg: ParsedGame | None,
                    note: str | None, name_to_id) -> tuple:
    """把一个对局整理成各表的行。返回 (games 行, [seats 行], [hora 行], [ryuukyoku 行])。
    pg 为 None（解压失败）时 note 是失败原因。"""
    hour = int(date[11:13]) if len(date) >= 13 and date[11:13].isdigit() else None
    db_np, db_ton, db_proc, db_err = db_flags
    go_type = None
    lobby = None
    flags = None
    n_kyoku = n_agari = n_ryuu = None
    has_seed = None
    n_names = n_dan = n_rate = None
    pts = [None] * 4
    ranks = [None] * 4
    match = None
    end_sticks = end_sticks_calc = None
    seat_rows: list = []
    hora_rows: list = []
    ryuu_rows: list = []
    names = dan = rate = sx = None
    owari_pf = [None] * 4
    ok = False
    if pg is not None:
        has_seed = pg.has_seed
        n_kyoku, n_agari, n_ryuu = len(pg.inits), len(pg.agari), len(pg.ryuu)
        if pg.go is not None:
            try:
                go_type = int(pg.go["type"])
            except (KeyError, ValueError):
                go_type = None
            try:
                lobby = int(pg.go.get("lobby", ""))
            except ValueError:
                lobby = None
            if go_type is not None:
                flags = decode_rule_type(go_type)
        if pg.un is not None:
            try:
                names, dan, rate, sx = _seat_values(pg.un)
                n_names = sum(1 for x in names if x)
                n_dan, n_rate = len(dan), len(rate)
            except ValueError:
                note = note or "bad_attr:UN"
        ow = parse_owari(pg.owari)
        if ow is not None:
            p100, owari_pf = ow
            pts = [x * 100 for x in p100]
            ranks = ranks_from_scores(pts)
            match = ranks == ranks_from_scores(owari_pf)
        if note is None:
            if pg.err:
                note = pg.err
            elif go_type is None:
                note = "no_go"
            elif pg.un is None:
                note = "no_un"
            elif names is None:
                note = "bad_attr:UN"
            elif not pg.inits:
                note = "no_init"
            elif ow is None:
                note = "no_owari"
        if pg.inits and pg.last_kind is not None:
            last = pg.inits[-1]
            if pg.last_kind == "A":
                end_sticks = 0
            else:
                ba = _ints(pg.ryuu[-1][1].get("ba"))
                end_sticks = ba[1] if len(ba) > 1 else None
            end_sticks_calc = 0 if pg.last_kind == "A" else last[2] + pg.reach2[-1]
        if note is None:
            aka = flags["has_aka"]
            t37 = T37_AKA if aka else T37_NOAKA
            try:
                seq_in: dict[int, int] = {}
                for kyoku, a in pg.agari:
                    s = seq_in.get(kyoku, 0)
                    seq_in[kyoku] = s + 1
                    hora_rows.append(hora_row(game_id, kyoku, s, pg.inits[kyoku], a, t37))
                for kyoku, a in pg.ryuu:
                    ryuu_rows.append(ryuu_row(game_id, kyoku, pg.inits[kyoku], a))
            except (ValueError, KeyError, IndexError) as e:
                note = f"bad_attr:{e}"
                hora_rows, ryuu_rows = [], []
        ok = note is None
        if names is not None:
            for i in range(4):
                nm = names[i]
                aid = name_to_id.get(nm) if nm else None
                d = dan[i] if i < len(dan) else None
                r = ranks[i]
                seat_rows.append((
                    game_id, date, i, aid, d, rate[i] if i < len(rate) else None,
                    sx[i] if i < len(sx) else None, r, pts[i], owari_pf[i],
                    net_pt(r, d) if r is not None else None,
                ))
    rt = flags or {}
    game_row = (
        game_id, year, date, hour, go_type,
        rt.get("is_hanchan"), rt.get("is_sanma"), rt.get("is_fast"), rt.get("has_aka"), rt.get("has_kuitan"),
        rt.get("room"), rt.get("flag_0x01"), lobby,
        n_kyoku, n_agari, n_ryuu, has_seed, n_names, n_dan, n_rate,
        pts[0], pts[1], pts[2], pts[3], ranks[0], ranks[1], ranks[2], ranks[3], match,
        end_sticks, end_sticks_calc,
        db_np, db_ton, db_proc, db_err, ok, note,
    )
    return game_row, seat_rows, hora_rows, ryuu_rows
