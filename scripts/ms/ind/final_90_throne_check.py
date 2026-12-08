# -*- coding: utf-8 -*-
"""IND-FINAL 收尾核对：王座之间的产物逐字节不变（任务单约束“王座之间不动；若某一步同时写两个房间，交回前用校验和证明王座之间的输出逐字节不变”）。

基线 = final_00_backup.sh 在改写任何文件之前算好的 backup_pre_final_<时间>/MANIFEST_SHA256_before.txt（WSL 一侧 ind1、ind3、ind4 全部 212 个文件）与
项目一侧的备份 results/ind_backup_trunc/results/{ind1..ind4}（改写前的原件）。
分三类：
  A. 文件名（路径）里有 throne 的：必须逐字节相同（SHA-256）。
  B. 既无 jade 也无 throne 的共享文件（日志、IND-1 的参数文件、两个房间合写的 json / csv）：先逐字节比；不同时，json 去掉所有名字里含 jade 的键、room = jade 的行、最顶层的时间戳与说明字段后逐项比较，
     csv 去掉 room = jade 的行后逐行比较；全部相同 = 王座之间的部分未变（该文件整体已被改写，但改的只是玉之间的部分）。
  C. 文件名里有 jade 的：预期会变，只统计个数（不变的也列出）。
输出：results/ind_final/throne_check.csv（逐文件）与屏幕上的汇总；有任何 A、B 类不一致时退出码 1。
用法：python final_90_throne_check.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[3]
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
META_TOP = {"created", "version", "note", "generated_at", "elapsed_seconds"}
# 玉之间专用的最顶层键（名字里没有 jade）：alpha、beta = 终局↔截断换算常数（旧版写进 params_windows.json / params_product.json，新版不再有）；scale_note = 新版的口径说明
JADE_TOP_ONLY = {"alpha", "beta", "scale_note"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def strip(o, top=False):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if "jade" in str(k).lower():
                continue
            if top and (k in META_TOP or k in JADE_TOP_ONLY):
                continue
            out[k] = strip(v)
        return out
    if isinstance(o, list):
        return [strip(x) for x in o if not (isinstance(x, dict) and str(x.get("room", "")).lower() == "jade")]
    return o


def first_diff(a, b, path="$"):
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if a == b or (a != a and b != b):
                return None
            return f"{path}: {a!r} != {b!r}"
        return f"{path}: 类型 {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: 键不同 {sorted(set(a) ^ set(b))[:5]}"
        for k in a:
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: 长度 {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if a != b and not (isinstance(a, float) and a != a and b != b):
        return f"{path}: {a!r} != {b!r}"
    return None


def json_throne_equal(old: Path, new: Path) -> tuple[bool, str]:
    a = strip(json.loads(old.read_text(encoding="utf-8")), top=True)
    b = strip(json.loads(new.read_text(encoding="utf-8")), top=True)
    d = first_diff(a, b)
    return d is None, d or ""


def csv_throne_equal(old: Path, new: Path) -> tuple[bool, str]:
    def rows(p):
        with open(p, encoding="utf-8-sig", newline="") as f:
            r = list(csv.DictReader(f))
        return [x for x in r if str(x.get("room", "")).lower() != "jade" and not str(x.get("case", "")).startswith("玉之间")]
    a, b = rows(old), rows(new)
    if a == b:
        return True, ""
    if len(a) != len(b):
        return False, f"非玉之间的行数 {len(a)} != {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return False, f"第 {i} 行不同：{x} != {y}"
    return False, "?"


def classify(rel: str) -> str:
    low = rel.lower()
    j, t = "jade" in low, "throne" in low
    if t and not j:
        return "A_throne"
    if j and not t:
        return "C_jade"
    return "B_shared"


def check(rel: str, old: Path, new: Path, expect_sha: str | None) -> tuple[str, str, str]:
    cls = classify(rel)
    if not new.exists():
        return cls, "MISSING", "现行文件不存在" if cls != "C_jade" else "（玉之间产物，已删除）"
    same = (sha(new) == expect_sha) if expect_sha else (sha(new) == sha(old))
    if cls == "C_jade":
        return cls, "unchanged" if same else "changed", ""
    if same:
        return cls, "PASS_byte_identical", ""
    if cls == "A_throne":
        return cls, "FAIL", "王座之间文件的校验和变了"
    suf = new.suffix.lower()
    if suf == ".json":
        ok, msg = json_throne_equal(old, new)
        return cls, "PASS_throne_part_equal" if ok else "FAIL", msg
    if suf == ".csv":
        ok, msg = csv_throne_equal(old, new)
        return cls, "PASS_throne_part_equal" if ok else "FAIL", msg
    return cls, "FAIL", "共享文件被改写且不是 json / csv"


def main() -> int:
    bks = sorted(RUNS.glob("backup_pre_final_*/DONE.txt"))
    assert bks, "没有备份"
    bk = bks[0].parent
    man = {}
    for line in (bk / "MANIFEST_SHA256_before.txt").read_text(encoding="utf-8").splitlines():
        h, p = line.split("  ", 1)
        man[p.strip()] = h
    rows = []
    for rel, h in sorted(man.items()):
        cls, st, msg = check(rel, bk / rel, RUNS / rel, h)
        rows.append(dict(side="WSL runs", path=rel, cls=cls, status=st, detail=msg))
    new_wsl = []
    for d in ("ind1", "ind3", "ind4"):
        for p in sorted((RUNS / d).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                rel = str(p.relative_to(RUNS)).replace("\\", "/")
                if rel not in man:
                    new_wsl.append(rel)
    pb = PROJ / "results" / "ind_backup_trunc" / "results"
    for d in ("ind1", "ind2", "ind3", "ind4"):
        for p in sorted((pb / d).rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(pb)).replace("\\", "/")
            cls, st, msg = check(rel, p, PROJ / "results" / rel, None)
            rows.append(dict(side="project results", path="results/" + rel, cls=cls, status=st, detail=msg))
    out = PROJ / "results" / "ind_final" / "throne_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["side", "path", "cls", "status", "detail"])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    cnt = Counter((r["side"], r["cls"], r["status"]) for r in rows)
    print("汇总（侧 / 类 / 状态：个数）")
    for k in sorted(cnt):
        print(f"  {k[0]:16s} {k[1]:10s} {k[2]:24s} {cnt[k]:5d}")
    bad = [r for r in rows if r["cls"] != "C_jade" and not r["status"].startswith("PASS")]
    print(f"\nA/B 类不一致或缺失：{len(bad)} 个")
    for r in bad[:40]:
        print("  ", r["side"], r["path"], r["status"], r["detail"])
    print(f"WSL 一侧新增（基线里没有）的文件 {len(new_wsl)} 个：")
    for r in new_wsl[:40]:
        print("  ", r)
    print(f"逐文件结果：{out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
