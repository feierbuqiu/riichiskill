"""MS-5（玉之间旧格式对局上的牌运修正）共用的路径、常数、进度记录。

读写分区
  可写  ~/riichiskill/ms/runs/ms5/（不超过 25 GB）、results/ms5/、progress/MS-5.txt、src/riichiskill/ms/luck/b5*.py、scripts/ms/luck5/、tests/ms/luck5/
  只读  其余一切（MS-4 的网络、对局表、修正项表；DEC-3 的账号层表与技术分；重放缓存、目录库、特征）

三条硬规则在代码里的落点
  1. 网络没见过被修正的对局：网络只取 MS-4 的交叉微调网络 FT2/PTS1（只在 A 通道训练）；A 通道的对局用 1 − 折号 的网络（check_crossfit）；
     B 通道的对局任何一折的网络都没见过。本任务不训练网络。
  2. 节点算不算进去，在节点发生之前就确定：同一小局里第一次开杠之前的节点（ctx 的 C_NKAN == 0）才算；局序（C_RIDX）< 7（东一局到南三局）的是第 0 组，
     ≥ 7（南四局各本场与西入）是第 1 组。“是不是最后一个小局”不进入任何筛选（它只在植入错误的对照里出现）。
  3. 系数只在 A 通道上估（装作旧格式的做法），原样用到 B 通道。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
HOME = Path(os.path.expanduser("~"))
MS_ROOT = HOME / "riichiskill" / "ms"
RUN = MS_ROOT / "runs" / "ms5"
RUN4 = MS_ROOT / "runs" / "ms4"
DEC3 = MS_ROOT / "runs" / "dec3"
CATALOG = MS_ROOT / "catalog"
B_REPLAY = MS_ROOT / "replay_b"
B_FEATS = MS_ROOT / "feats" / "B"
NETS_FT2 = RUN4 / "nets" / "FT2"
NETS_PTS1 = RUN4 / "nets" / "PTS1"
RESULTS = PROJECT / "results" / "ms5"
PROGRESS = PROJECT / "progress" / "MS-5.txt"

# A 通道（对局数：王座之间 7,603 / 20,916 / 40,805 / 158,644 / 243,752 / 288,341，玉之间 12,464 / 29,133）与 B 通道（玉之间旧格式 2019–2024）
A_ROOM_YEARS = [("throne", y) for y in range(2019, 2025)] + [("jade", 2019), ("jade", 2020)]
B_YEARS = list(range(2019, 2025))

# 三种计分在名次 1..4 上的权重（玉之间规则雀豪二、王座之间规则雀圣二、平均顺位）
SCORINGS = {
    "jade": np.array([125.0, 60.0, -5.0, -195.0]),
    "throne": np.array([135.0, 65.0, -5.0, -240.0]),
    "rank": np.array([1.0, 2.0, 3.0, 4.0]),
}
SCORING_ZH = {"jade": "玉之间规则", "throne": "王座之间规则", "rank": "平均顺位"}
HAS_PTS = {"jade": True, "throne": True, "rank": False}      # 平均顺位只看名次，没有素点部分

# 节点类别与组：类别 deal / ind / draw 各两组（组 0 = 南四局之前，组 1 = 南四局及以后），起家 start 只有一个（发生在所有小局之前）
NODE_CATS = ("deal", "ind", "draw")
GROUP_RIDX = 7                     # C_RIDX ≥ 7 → 第 1 组
CLASSES = ("start", "deal0", "deal1", "ind0", "ind1", "draw0", "draw1")
CLASS_ZH = {"start": "起家", "deal0": "配牌·南四局之前", "deal1": "配牌·南四局及以后", "ind0": "开局宝牌指示牌·南四局之前",
            "ind1": "开局宝牌指示牌·南四局及以后", "draw0": "摸牌·南四局之前", "draw1": "摸牌·南四局及以后"}
NCLS = len(CLASSES)

# 累计槽：类别（3）× 组（2）× 开杠之后（2）× 最后一个小局（2）；每槽 20 个数 = 16 个名次分量（绝对座位 × 名次）+ 4 个素点分量（绝对座位，千点）
NSLOT = 24
NVAL = 20


def slot_id(cat: int, grp, after, last):
    """cat：0 deal、1 ind、2 draw。"""
    return ((cat * 2 + grp) * 2 + after) * 2 + last


def class_slots(ci: int) -> list[int]:
    """类别（CLASSES 里 deal0.. draw1）→ 它的“开杠之前、不论是否最后小局”的槽编号（last = 0 与 1 两个）。"""
    name = CLASSES[ci]
    cat = {"deal": 0, "ind": 1, "draw": 2}[name[:-1]]
    g = int(name[-1])
    return [slot_id(cat, g, 0, 0), slot_id(cat, g, 0, 1)]


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/MS-5.txt（不含任何账号层面的数值）。"""
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    if echo:
        print(line, flush=True)
    if progress and not os.environ.get("MS5_NO_PROGRESS"):                      # 试跑时设这个环境变量，不往进度文件里写
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def run_dir(*parts) -> Path:
    p = RUN.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(*parts) -> Path:
    p = RESULTS.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ry_name(room: str, year: int) -> str:
    return f"{room}-{int(year)}"
