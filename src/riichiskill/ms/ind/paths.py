"""IND-1 的路径、常数与进度记录。

读写分区
  可写  ~/riichiskill/ms/runs/ind1/（账号的半庄表、参数文件、中间结果；不超过 5 GB）、~/riichiskill/ms/private/ind1_subjects.txt、
        results/ind1/、progress/IND-1.txt、src/riichiskill/ms/ind/、scripts/ms/ind/、tests/ms/ind/
  只读  其余一切（目录库、MS-4 与 MS-5 的修正项导出表、DEC-2 与 DEC-3 的技术分表）
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
HOME = Path(os.path.expanduser("~"))
MS = HOME / "riichiskill" / "ms"
RUN = MS / "runs" / "ind1"
PRIVATE = MS / "private"
RESULTS = PROJECT / "results" / "ind1"
PROGRESS = PROJECT / "progress" / "IND-1.txt"

CATALOG = MS / "catalog"
MS4_CORR = MS / "runs" / "ms4" / "corrections"
MS5_CORR = MS / "runs" / "ms5" / "corrections"
TECH_JADE = MS / "runs" / "dec3" / "work" / "seat_tech3_jade.parquet"
TECH_THRONE = MS / "runs" / "dec2" / "work" / "techscore_ms.parquet"
TECH_JADE_ON_THRONE = MS / "runs" / "dec3" / "work" / "seat_tech3_throne.parquet"

YEARS = list(range(2019, 2025))          # 2025、2026 年封存，任何情况下不碰

# 名次权重（参考段位）：玉之间雀豪二、王座之间雀圣二
WJ = np.array([125.0, 60.0, -5.0, -195.0])
WT = np.array([135.0, 65.0, -5.0, -240.0])
WEIGHTS = {"jade": WJ, "throne": WT}

FOLD_SALT = 20261205                      # 参数估计的两折（与 DEC 系列的折盐 20261204 不同）

# 各房间要检验的 N 与参数表要给的 N
CALIB_N = {"jade": (50, 100, 200, 500), "throne": (200, 500, 1000)}
PARAM_N = {"jade": (20, 50, 100, 200, 500), "throne": (20, 50, 100, 200, 500, 1000)}


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/IND-1.txt（不含任何账号层面的数值）。"""
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    if echo:
        print(line, flush=True)
    if progress:
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def block(title: str, lines: list[str], progress: bool = True, echo: bool = True) -> None:
    """一段带时间的标题加若干缩进的行（表格用），追加到 progress/IND-1.txt。只放人群层面的汇总数。"""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S ")
    text = stamp + title + "\n" + "\n".join("    " + ln for ln in lines) + "\n"
    if echo:
        print(text, flush=True)
    if progress:
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass


def run_dir(*parts) -> Path:
    p = RUN.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS


def trunc_score(pts, rank, weights) -> np.ndarray:
    """向上取整((点数 − 25000) ÷ 1000) + 名次权重[名次]（名次 1 到 4）。截断成绩用最后一个小局开局时的点数与名次，真实终局成绩用终局的。"""
    pts = np.asarray(pts, dtype=np.float64)
    rank = np.asarray(rank).astype(np.int64)
    return np.ceil((pts - 25000.0) / 1000.0 - 1e-9) + np.asarray(weights)[rank - 1]
