"""IND-4 的路径、常数与进度记录。

读写分区（任务单“规矩”）
  可写  ~/riichiskill/ms/runs/ind4/（运行目录，不超过 5 GB；个别账号的数只放这里）、~/riichiskill/ms/private/ind4_subjects.txt、results/ind4/、progress/IND-4.txt、
        src/riichiskill/ms/ind/p_*.py、scripts/ms/ind/v7_*、scripts/ms/ind/evaluate_account3.py、tests/ms/ind/test_ind_v7.py
  只读  其余一切（IND-1、IND-2、IND-3、DEC-5 的代码、参数与表；DEC-4、DEC-5 的运行目录与进程；目录库；MS-4、MS-5 的修正项导出表）
2025、2026 年封存，任何情况下不碰；不打开 accounts.parquet；不联网；不用显卡。
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import w_paths as WP

PROJECT = WP.PROJECT
HOME = WP.HOME
MS = WP.MS
RUN1 = WP.RUN1                                   # IND-1 运行目录（只读）：账号半庄表、params_v4.json
RUN3 = WP.RUN                                    # IND-3 运行目录（只读）：人群表、params_windows.json
DEC5_WORK = MS / "runs" / "dec5" / "work"        # DEC-5 的表（只读）：style_throne.npz、style_jade.npz、consts_global.npz、old_tech.npz
DEC2_WORK = MS / "runs" / "dec2" / "work"        # DEC-2 的表（只读）：gametab.npz、eval_accounts.npz
RUN = MS / "runs" / "ind4"
PRIVATE = WP.PRIVATE
RESULTS = PROJECT / "results" / "ind4"
PROGRESS = PROJECT / "progress" / "IND-4.txt"
PRIVATE_REPORT = PRIVATE / "ind4_subjects.txt"
PARAMS_FILE = RUN / "params_product.json"

ROOM_NAME = WP.ROOM_NAME
P_SETS = WP.P_SETS
FOLD_SALT = WP.FOLD_SALT
write_csv = WP.write_csv


def __getattr__(name: str):
    """S2_JADE 按需取（终局成绩口径的三档 s²，见 w_paths）；ALPHA、BETA（终局↔截断换算）已去掉。"""
    if name == "S2_JADE":
        return WP.S2_JADE
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# 技术分覆盖：原表（DEC-2、DEC-3）王座之间前 1,000 个半庄、玉之间前 195 个抽到的半庄；
# 扩展整表（DEC-5，总控 2026-12-05 17:35 补充）覆盖到全部半庄，人群表的最长档 = 王座之间 3,000、玉之间抽到 650 个
TECH_MAX_ORIG = {"throne": 1000, "jade": 195}
TECH_EXT_MAX = {"throne": 3000, "jade": 650}
# 成品里保留的窗口（“最近 200 个”不再作为单独的评价档）
LABELS = ("whole", "w1000", "w500")


def ext_status() -> dict:
    """v7_11_ext_tech.py 写的核对结果（每个房间：ready = 核对通过且已接到 IND-1 行）。没有文件 = 都没就绪。"""
    import json
    f = RUN / "ext" / "status.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def tech_mode() -> str:
    """'ext'（默认）= 技术分取扩展整表；环境变量 IND4_TECH=orig 取原表（复现扩展之前的结果）。"""
    return "orig" if os.environ.get("IND4_TECH") == "orig" else "ext"


def tech_ext_active(room: str) -> bool:
    return tech_mode() == "ext" and bool(ext_status().get(room, {}).get("ready"))


def tech_max(room: str) -> int:
    return TECH_EXT_MAX[room] if tech_ext_active(room) else TECH_MAX_ORIG[room]


TECH_MAX = {r: tech_max(r) for r in ("throne", "jade")}


def cover_of(room: str, N) -> str:
    """记录长度档 N 属于原覆盖（orig：N ≤ 原表的覆盖长度）还是新档（ext）。"""
    return "orig" if N <= TECH_MAX_ORIG[room] else "ext"


def use_S(room: str) -> bool:
    """成品在技术分齐全的窗口用 S（True）还是只用技术分（False）：第一步的取舍（规则事先写定：主检验各窗口合并行里均方误差差（技术分 − S）的 95% 区间下端都 > 0 才用 S）。
    扩展覆盖就绪的房间读 step1/decision_ext.json（原覆盖档与新档的合并行都要通过），否则读 step1/decision.json（原覆盖）。"""
    import json
    d = RUN / "step1"
    if tech_ext_active(room) and (d / "decision_ext.json").exists():
        v = json.loads((d / "decision_ext.json").read_text(encoding="utf-8")).get(room)
        if v is not None:
            vals = [x for x in v.values() if x is not None]
            return bool(vals) and all(vals)
    f = d / "decision.json"
    return bool(json.loads(f.read_text(encoding="utf-8")).get(room, True)) if f.exists() else True


def ext_tag(room: str) -> str:
    """扩展技术分就绪（且没设 IND4_TECH=orig）的房间：检验的输出文件名加 _ext 后缀，原覆盖的旧输出保持原样。"""
    return "_ext" if tech_ext_active(room) else ""


def ext_title(room: str) -> str:
    """同上：进度段标题的后缀，原覆盖的旧段不被同名新段替换。"""
    return "（扩展覆盖）" if tech_ext_active(room) else ""


def syn_dir(room: str | None = None) -> Path:
    """合成分的系数与人群表所在目录：该房间扩展技术分就绪（且没设 IND4_TECH=orig）→ syn_ext，否则 syn（原覆盖的表）。"""
    return run_dir("syn_ext") if (room is not None and tech_ext_active(room)) else run_dir("syn")


def _progress_on(progress: bool) -> bool:
    """环境变量 IND4_NOPROGRESS=1 时只打屏幕、不写 progress/IND-4.txt（试算用）。"""
    return progress and os.environ.get("IND4_NOPROGRESS") != "1"


def note(msg: str, progress: bool = True, echo: bool = True) -> None:
    """带时间的一行：打到屏幕，并追加到 progress/IND-4.txt（只放人群层面的数）。"""
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    if echo:
        print(line, flush=True)
    if _progress_on(progress):
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            with open(PROGRESS, "a", encoding="utf-8", newline="\n") as f:
                f.write(line + "\n")
        except OSError:
            pass


def block(title: str, lines: list[str], progress: bool = True, echo: bool = True) -> None:
    """一段带时间的标题加若干缩进的行（表格用），追加到 progress/IND-4.txt；同标题的旧段先去掉。只放人群层面的汇总数，每格不少于 20 个账号。"""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S ")
    text = stamp + title + "\n" + "\n".join("    " + ln for ln in lines) + "\n"
    if echo:
        print(text, flush=True)
    if _progress_on(progress):
        try:
            PROGRESS.parent.mkdir(parents=True, exist_ok=True)
            _drop_block(title)
            with open(PROGRESS, "a", encoding="utf-8", newline="\n") as f:
                f.write(text)
        except OSError:
            pass


def _drop_block(title: str) -> None:
    """删掉 progress/IND-4.txt 里标题相同的旧段（标题行 = 时间戳 + 标题；其后缩进 4 格的行属于这一段）。"""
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
    PROGRESS.write_text("\n".join(out), encoding="utf-8", newline="\n")


def rss_mb() -> str:
    """本进程现在的内存与峰值（读 /proc/self/status；读不到给空串）。日志行尾用。"""
    try:
        d = {}
        with open("/proc/self/status", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith(("VmRSS", "VmHWM")):
                    k, v = ln.split(":")
                    d[k] = int(v.split()[0]) // 1024
        return f"〔内存 {d['VmRSS']:,} MB，峰值 {d['VmHWM']:,} MB〕"
    except (OSError, KeyError, ValueError):
        return ""


def run_dir(*parts) -> Path:
    p = RUN.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir(*parts) -> Path:
    p = RESULTS.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
