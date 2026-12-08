"""IND-2 的路径、常数与进度记录。

读写分区（任务单“规矩”）
  可写  ~/riichiskill/ms/runs/ind2/（运行目录，不超过 5 GB；个别账号的数只放这里）、results/ind2/、progress/IND-2.txt、
        src/riichiskill/ms/ind/c_*.py、evaluate2.py 的新增入口、scripts/ms/ind/v5_*、tests/ms/ind/test_ind_v5.py
  只读  其余一切（IND-1 的代码与参数、目录库、MS-4 与 MS-5 的修正项导出表、DEC-2 与 DEC-3 的技术分表）
2025、2026 年封存，任何情况下不碰；不碰 ~/riichiskill/ms/private/；不打开 accounts.parquet；不联网。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
HOME = Path(os.path.expanduser("~"))
MS = HOME / "riichiskill" / "ms"
RUN1 = MS / "runs" / "ind1"                  # IND-1 的运行目录（只读）：账号半庄表与参数文件
RUN = MS / "runs" / "ind2"
RESULTS = PROJECT / "results" / "ind2"
PROGRESS = PROJECT / "progress" / "IND-2.txt"
CATALOG = MS / "catalog"
MS4_CORR = MS / "runs" / "ms4" / "corrections"
MS5_CORR = MS / "runs" / "ms5" / "corrections"

YEARS = list(range(2019, 2025))              # 2025、2026 年封存

FOLD_SALT = 20261205                          # 与 IND-1 相同的折（账号编号经 splitmix64 取模 2）


def _progress_on(progress: bool) -> bool:
    """环境变量 IND2_NOPROGRESS=1 时只打屏幕、不写 progress/IND-2.txt（试算用，免得进度文件里混进重复的段）。"""
    return progress and os.environ.get("IND2_NOPROGRESS") != "1"


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/IND-2.txt（只放人群层面的数）。"""
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    if echo:
        print(line, flush=True)
    if _progress_on(progress):
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def block(title: str, lines: list[str], progress: bool = True, echo: bool = True) -> None:
    """一段带时间的标题加若干缩进的行（表格用），追加到 progress/IND-2.txt。只放人群层面的汇总数，每格不少于 20 个账号。"""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S ")
    text = stamp + title + "\n" + "\n".join("    " + ln for ln in lines) + "\n"
    if echo:
        print(text, flush=True)
    if _progress_on(progress):
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            _drop_block(title)                       # 同标题的旧段（重跑时）先去掉，进度文件里每个标题只留最新的一段
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass


def _drop_block(title: str) -> None:
    """删掉 progress/IND-2.txt 里标题相同的旧段（标题行 = 时间戳 + 标题；其后缩进 4 格的行属于这一段）。"""
    if not PROGRESS.exists():
        return
    lines = PROGRESS.read_text(encoding="utf-8").split("\n")
    out, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        if len(ln) > 20 and ln[19] == " " and ln[20:] == title and ln[:4].isdigit():
            i += 1
            while i < n and lines[i].startswith("    "):
                i += 1
            continue
        out.append(ln)
        i += 1
    PROGRESS.write_text("\n".join(out), encoding="utf-8")


def run_dir(*parts) -> Path:
    p = RUN.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(*parts) -> Path:
    p = RESULTS.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_csv(path, rows: list[dict], digits: int = 5) -> None:
    """把 dict 列表写成 CSV（UTF-8，带 BOM，便于 Excel 打开）；浮点数按有效位数写。"""
    import csv
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.{digits}g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
