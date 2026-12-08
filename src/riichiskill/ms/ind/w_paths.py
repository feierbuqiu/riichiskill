"""IND-3 的路径、常数与进度记录。

读写分区（任务单“规矩”）
  可写  ~/riichiskill/ms/runs/ind3/（运行目录，不超过 5 GB；个别账号的数只放这里）、~/riichiskill/ms/private/ind3_subjects.txt、results/ind3/、progress/IND-3.txt、
        src/riichiskill/ms/ind/w_*.py、scripts/ms/ind/v6_*、tests/ms/ind/test_ind_v6.py
  只读  其余一切（IND-1、IND-2 的代码与参数、目录库、MS-4 与 MS-5 的修正项导出表、DEC-2 与 DEC-3 的技术分表）
2025、2026 年封存，任何情况下不碰；不打开 accounts.parquet；不联网；不用显卡。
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
RUN2 = MS / "runs" / "ind2"                  # IND-2 的运行目录（只读）
RUN = MS / "runs" / "ind3"
PRIVATE = MS / "private"
RESULTS = PROJECT / "results" / "ind3"
PROGRESS = PROJECT / "progress" / "IND-3.txt"

FOLD_SALT = 20261205                          # 与 IND-1、IND-2 相同的折（账号编号经 splitmix64 取模 2）

ROOM_NAME = {"jade": "玉之间", "throne": "王座之间"}

# 抽样比例 p（IND-2 第零步 六）：主值、低值、高值
P_SETS = {"main": 0.13, "low": 0.115, "high": 0.165}

# 玉之间每个半庄的账号内方差（原始、旧格式修正、完整信息修正）：IND-FINAL（2026-12-07）起是终局成绩口径，三档在重建终局成绩的新表上重估，
# 由 scripts/ms/ind/final_20_s2.py 写进 ~/riichiskill/ms/runs/ind1/s2_jade_final.json，这里与 w_tests.s2_params("jade") 都从那个文件读，不再写死。
# 原来写死的截断成绩口径常数（原始 16,837、旧格式修正 10,536、完整信息修正 7,458）与终局↔截断换算（α = 0.369、β = 1.119）已去掉：
# 玉之间的结果量本身就是终局成绩，终局与截断之间不再换算（旧值只在 s2_jade_final.json 的 legacy_truncated_scale 里留作对照）。
S2_JADE_FILE = RUN1 / "s2_jade_final.json"


def load_s2_jade() -> dict:
    """s2_jade_final.json 的全部内容（缺文件就报错，不退回截断口径的旧常数）。"""
    import json
    if not S2_JADE_FILE.exists():
        raise FileNotFoundError(f"找不到 {S2_JADE_FILE}：先跑 scripts/ms/ind/final_20_s2.py（玉之间 s² 在终局成绩的新表上重估）")
    return json.loads(S2_JADE_FILE.read_text(encoding="utf-8"))


def __getattr__(name: str):
    """S2_JADE 按需读文件（模块级 __getattr__）：{"raw": 原始, "old": 旧格式修正（全体）, "full": 完整信息修正}，终局成绩口径。"""
    if name == "S2_JADE":
        d = load_s2_jade()
        return {"raw": float(d["raw"]), "old": float(d["old"]["all"]), "full": float(d["full"])}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _progress_on(progress: bool) -> bool:
    """环境变量 IND3_NOPROGRESS=1 时只打屏幕、不写 progress/IND-3.txt（试算用）。"""
    return progress and os.environ.get("IND3_NOPROGRESS") != "1"


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/IND-3.txt（只放人群层面的数）。"""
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
    """一段带时间的标题加若干缩进的行（表格用），追加到 progress/IND-3.txt；同标题的旧段先去掉。只放人群层面的汇总数，每格不少于 20 个账号。"""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S ")
    text = stamp + title + "\n" + "\n".join("    " + ln for ln in lines) + "\n"
    if echo:
        print(text, flush=True)
    if _progress_on(progress):
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            _drop_block(title)
            with open(PROGRESS, "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass


def _drop_block(title: str) -> None:
    """删掉 progress/IND-3.txt 里标题相同的旧段（标题行 = 时间戳 + 标题；其后缩进 4 格的行属于这一段）。"""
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
