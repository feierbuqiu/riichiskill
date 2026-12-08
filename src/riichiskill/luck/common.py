"""路径、年份与切分、对局筛选、指标权重。

切分（任务单）：
  main  评价期 2023–2024，f/g 用 2009–2022 的非验证集拟合，G 用 G3
  rep   复核期 2021–2022，f/g 用 2009–2020 的非验证集拟合，G 用 G2
  验证集：对局编号的哈希（规则同 VAL-1：riichiskill.value.data.is_val_game，约 5%）；用来挑模型和拟合各类修正项的缩放系数。
不打开 2025 年及以后（重放缓存与派生特征的读取接口本身就拒绝这些年份）。
只取规则类型 169；排除 results/grp/excluded_games.txt 里的对局，以及缓存里 err 非零的小局所在的对局。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from riichiskill.value.data import is_val_game  # noqa: F401  (规则同 VAL-1)

ROOT = Path(__file__).resolve().parents[3]                       # 项目文件夹
RUN_ROOT = Path(os.path.expanduser("~/riichiskill/runs/luck_baseline"))
CATALOG = Path(os.path.expanduser("~/riichiskill/catalog"))
EXCLUDED_FILE = ROOT / "results" / "grp" / "excluded_games.txt"
RESULTS = ROOT / "results" / "luck_baseline"
PROGRESS = ROOT / "progress" / "VAL-2.txt"

RULE_TYPE = 169
YEARS_ALL = tuple(range(2009, 2025))

SETS = {
    "main": dict(train=tuple(range(2009, 2023)), eval=(2023, 2024), G="G3"),
    "rep": dict(train=tuple(range(2009, 2021)), eval=(2021, 2022), G="G2"),
}

CATS = ("start", "deal", "ind", "draw", "ura")      # 五类修正项
N_CAT = len(CATS)

# 指标：名称 → 四个名次（一位到四位）上的权重
METRICS = {
    "平均顺位": np.array([1.0, 2.0, 3.0, 4.0]),
    "一位": np.array([1.0, 0.0, 0.0, 0.0]),
    "二位": np.array([0.0, 1.0, 0.0, 0.0]),
    "三位": np.array([0.0, 0.0, 1.0, 0.0]),
    "四位": np.array([0.0, 0.0, 0.0, 1.0]),
    "七段净PT": np.array([90.0, 45.0, 0.0, -135.0]),
    "八段净PT": np.array([90.0, 45.0, 0.0, -150.0]),
    "九段净PT": np.array([90.0, 45.0, 0.0, -165.0]),
    "十段净PT": np.array([90.0, 45.0, 0.0, -180.0]),
}


def check_year(year: int) -> int:
    if not (2009 <= int(year) <= 2024):
        raise ValueError(f"年份 {year} 不在 2009–2024 之内（2025 及以后是封存数据）")
    return int(year)


def excluded_game_ids() -> frozenset:
    ids = set()
    with open(EXCLUDED_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                ids.add(line)
    return frozenset(ids)


def note(msg: str, progress: bool = True) -> None:
    """打印并追加到 progress/VAL-2.txt。"""
    import time
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if progress:
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def run_dir(*parts) -> Path:
    p = RUN_ROOT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
