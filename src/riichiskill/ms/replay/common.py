"""MS-2 的路径与进度记录。"""
from __future__ import annotations

import os
import time

PROJECT = os.environ.get(
    "MS2_PROJECT",
    __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../..")))
PROGRESS = os.environ.get("MS2_PROGRESS", os.path.join(PROJECT, "progress", "MS-2.txt"))
RESULTS = os.path.join(PROJECT, "results", "ms2")
MS_ROOT = os.path.expanduser("~/riichiskill/ms")
CACHE_ROOT = os.path.join(MS_ROOT, "replay")           # <房间>/<年份>/
RUNS = os.path.join(MS_ROOT, "runs", "ms2")
INV_DIR = os.path.join(RUNS, "inventory")
CHECK_DIR = os.path.join(RUNS, "checks")
# 格式 B（庄家 14 张的第二种流格式）的缓存与结果与格式 A 分开放
CACHE_ROOT_B = os.path.join(MS_ROOT, "replay_b")       # <房间>/<年份>/
CHECK_DIR_B = os.path.join(RUNS, "checks_b")
FINE_DIR = os.path.join(RUNS, "fine")
FINE_DIR_B = os.path.join(RUNS, "fine_b")


def cache_root_for(fmt: str) -> str:
    return CACHE_ROOT if fmt == "A" else CACHE_ROOT_B


def check_dir_for(fmt: str) -> str:
    return CHECK_DIR if fmt == "A" else CHECK_DIR_B


def fine_dir_for(fmt: str) -> str:
    return FINE_DIR if fmt == "A" else FINE_DIR_B


def room_root(room: str, cache_root: str | None = None) -> str:
    """YearCache(year, root=room_root(room)) 读 <缓存根>/<房间>/<年份>/。"""
    return os.path.join(cache_root or CACHE_ROOT, room)


def note(msg: str, progress: bool = True) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if progress:
        try:
            with open(PROGRESS, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
        except OSError:
            pass
