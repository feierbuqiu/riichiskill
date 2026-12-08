"""进度日志：追加一行带时间的文字到 progress/DEC-1.txt（任务可能被额度中断，靠它接着做）。"""
from __future__ import annotations

import os
import time
from pathlib import Path

PROGRESS_FILE = Path(__file__).resolve().parents[3] / "progress" / "DEC-1.txt"


def log(msg: str, echo: bool = True) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    if echo:
        print(line, flush=True)
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
