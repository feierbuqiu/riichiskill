"""脚本共用的小函数。"""


def parse_rooms(txt: str) -> list[tuple[str, int]]:
    """'throne:2019-2024,jade:2019-2020' → [(房间, 年份), ...]"""
    out = []
    for part in txt.split(","):
        room, yrs = part.split(":")
        lo, hi = (int(x) for x in yrs.split("-")) if "-" in yrs else (int(yrs), int(yrs))
        out += [(room, y) for y in range(lo, hi + 1)]
    return out
