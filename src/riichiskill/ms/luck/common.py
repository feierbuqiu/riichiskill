"""MS-4（雀魂上的牌运修正）共用的路径、房间-年份清单、两折与验证集的散列、进度记录。

只处理 A 通道（新格式）：王座之间 2019–2024 全部，玉之间 2019、2020 的一部分（共 801,658 个对局）。2025 年及以后不碰
（YearCache、YearFeats 本身就拒绝这些年份）。账号只用账号编号，不碰昵称。

读写分区
  可写  ~/riichiskill/ms/runs/ms4/（不超过 25 GB）、results/ms4/、progress/MS-4.txt
  只读  ~/riichiskill/runs/（天凤的网络、对局表、G 值表）、~/riichiskill/ms/{catalog,replay,feats}/
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[4]
HOME = Path(os.path.expanduser("~"))
MS_ROOT = HOME / "riichiskill" / "ms"
RUN = MS_ROOT / "runs" / "ms4"
CATALOG = MS_ROOT / "catalog"
A_REPLAY = MS_ROOT / "replay"                   # <房间>/<年份>/，A 通道
A_FEATS = MS_ROOT / "feats" / "A"               # <房间>/<年份>/
TENHOU_RUN = HOME / "riichiskill" / "runs" / "luck_big"
TENHOU_NETS = TENHOU_RUN / "nets"
TENHOU_BASE = HOME / "riichiskill" / "runs" / "luck_baseline"
RESULTS = PROJECT / "results" / "ms4"
PROGRESS = PROJECT / "progress" / "MS-4.txt"

# A 通道的房间-年份（对局数：王座之间 7,603 / 20,916 / 40,805 / 158,644 / 243,752 / 288,341，玉之间 12,464 / 29,133）
ROOM_YEARS = [("throne", y) for y in range(2019, 2025)] + [("jade", 2019), ("jade", 2020)]

CATS = ("start", "deal", "ind", "draw", "ura")
NODE_CATS = ("deal", "ind", "draw", "ura")

# 三种计分在名次 1..4 上的权重。mean_rank：平均顺位；throne_rank：王座之间规则里只取决于名次的部分
# （段位分 +120/+60/0/−225 加马点 +15/+5/−5/−15，雀圣二）；soultian：魂天规则。
METRICS = {
    "mean_rank": np.array([1.0, 2.0, 3.0, 4.0]),
    "throne_rank": np.array([135.0, 65.0, -5.0, -240.0]),
    "soultian": np.array([0.5, 0.2, -0.2, -0.5]),
}
METRIC_ZH = {"mean_rank": "平均顺位", "throne_rank": "王座之间规则只取名次的部分", "soultian": "魂天规则"}

NFOLD = 2


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/MS-4.txt（不含任何账号层面的数值）。"""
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


def run_dir(*parts) -> Path:
    p = RUN.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ry_name(room: str, year: int) -> str:
    return f"{room}-{int(year)}"


def _h32(prefix: str, gid: str) -> int:
    return int.from_bytes(hashlib.md5((prefix + gid).encode()).digest()[:4], "little")


def fold_of(game_id: str) -> int:
    """两折交叉拟合的折号（0 或 1）：对局编号的散列，同一个对局的四个座位自然在同一折。"""
    return _h32("ms4-fold:", game_id) % NFOLD


def is_val(game_id: str) -> bool:
    """验证用对局（训练折里另留 5%，只用来选模型与提前停止；折号相同的对局里 1/20）。"""
    return _h32("ms4-val:", game_id) % 20 == 0


def folds_of(ids) -> np.ndarray:
    return np.array([fold_of(g) for g in ids], np.int8)


def vals_of(ids) -> np.ndarray:
    return np.array([is_val(g) for g in ids], bool)
