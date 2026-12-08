"""MS-3 的路径、缓存清单与进度记录。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[4]
HOME = Path(os.path.expanduser("~"))
MS_ROOT = HOME / "riichiskill" / "ms"
FEATS_ROOT = MS_ROOT / "feats"                      # <通道>/<房间>/<年份>/
RUN = MS_ROOT / "runs" / "ms3"
SEAT_STATS = RUN / "seat_stats"                     # <通道>/<房间>/<年份>.parquet
WORK = RUN / "work"                                 # 账号层面的中间结果（单个账号的数值只在这里）
RESULTS = PROJECT / "results" / "ms3"
PROGRESS = PROJECT / "progress" / "MS-3.txt"
CATALOG = MS_ROOT / "catalog"
TENHOU_SEAT_STATS = HOME / "riichiskill" / "runs" / "dec1" / "seat_stats"

YEARS = list(range(2019, 2025))
ROOMS = {"jade": 0, "throne": 1}                    # 目录库 room 列：0 玉之间、1 王座之间

# 通道 → 重放缓存根目录（YearCache(year, root=<根>/<房间>) 读）
REPLAY_BASE = {"A": MS_ROOT / "replay", "B": MS_ROOT / "replay_b"}


def replay_root(channel: str, room: str) -> str:
    return str(REPLAY_BASE[channel] / room)


def feats_root(channel: str, room: str) -> str:
    return str(FEATS_ROOT / channel / room)


def cache_exists(channel: str, room: str, year: int) -> bool:
    return (REPLAY_BASE[channel] / room / str(year) / "meta.json").exists()


def cache_games(channel: str, room: str, year: int) -> int:
    with open(REPLAY_BASE[channel] / room / str(year) / "meta.json", encoding="utf-8") as f:
        return int(json.load(f)["games"])


def all_caches(include_empty: bool = False) -> list[tuple[str, str, int]]:
    """(通道, 房间, 年份) 清单，A 通道在前、B 通道在后；默认去掉没有对局的缓存。"""
    out = []
    for ch, rooms in (("A", ("throne", "jade")), ("B", ("jade",))):
        for room in rooms:
            for y in YEARS:
                if not cache_exists(ch, room, y):
                    continue
                if not include_empty and cache_games(ch, room, y) == 0:
                    continue
                out.append((ch, room, y))
    return out


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/MS-3.txt（不含任何账号层面的数值）。"""
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    if echo:
        print(line, flush=True)
    if progress:
        try:
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
