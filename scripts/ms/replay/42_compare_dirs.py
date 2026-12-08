#!/usr/bin/env python
"""MS-2 复核用：把两个结果目录里同名的 .json / .npz 文件逐项比较，写出 results/ms2/<--out>。

比较规则：
  .json  解析后逐键比较；以 t_ 开头的键是计时（秒），不同次运行必然不同，忽略
  .npz   每个数组名都要两边都有，形状、类型与每个元素相等
只比两个目录里都有的文件名；只在一边有的文件名也记一行（identical = 0）。结果里没有昵称，只有布尔值与计数。

用法（WSL）：bash py.sh 42_compare_dirs.py --a <目录甲> --b <目录乙> --out inventory_rerun_check.csv [--only-common]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from riichiskill.ms.replay import common as CM


def cmp_json(pa: str, pb: str):
    with open(pa, encoding="utf-8") as f:
        ja = json.load(f)
    with open(pb, encoding="utf-8") as f:
        jb = json.load(f)
    keys = sorted(set(ja) | set(jb))
    skip = [k for k in keys if k.startswith("t_")]
    diff = [k for k in keys if k not in skip and ja.get(k) != jb.get(k)]
    return len(keys) - len(skip), diff


def cmp_npz(pa: str, pb: str):
    za, zb = np.load(pa, allow_pickle=False), np.load(pb, allow_pickle=False)
    keys = sorted(set(za.files) | set(zb.files))
    diff = []
    for k in keys:
        if k not in za.files or k not in zb.files:
            diff.append(k)
            continue
        x, y = za[k], zb[k]
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            diff.append(k)
    return len(keys), diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-common", action="store_true", help="只比较两个目录里都有的文件名（默认也记录只在一边有的文件）")
    a = ap.parse_args()
    da, db = os.path.expanduser(a.a), os.path.expanduser(a.b)
    names = sorted({f for f in os.listdir(da) if f.endswith((".json", ".npz"))} |
                   {f for f in os.listdir(db) if f.endswith((".json", ".npz"))})
    if a.only_common:
        names = [f for f in names if os.path.exists(os.path.join(da, f)) and os.path.exists(os.path.join(db, f))]
    rows = []
    for fn in names:
        pa, pb = os.path.join(da, fn), os.path.join(db, fn)
        kind = fn.rsplit(".", 1)[1]
        if not (os.path.exists(pa) and os.path.exists(pb)):
            rows.append([fn, kind, 0, 0, "only_in_" + ("a" if os.path.exists(pa) else "b")])
            continue
        n, diff = cmp_json(pa, pb) if kind == "json" else cmp_npz(pa, pb)
        rows.append([fn, kind, int(not diff), n, ";".join(diff)])
    os.makedirs(CM.RESULTS, exist_ok=True)
    with open(os.path.join(CM.RESULTS, a.out), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "kind", "identical", "n_items_compared", "differing_items"])
        w.writerows(rows)
    n_same = sum(r[2] for r in rows)
    print(f"写出 {a.out}：比较 {len(rows)} 个文件，完全相同 {n_same} 个，不同 {len(rows) - n_same} 个")
    for r in rows:
        if not r[2]:
            print("  不同：", r[0], r[4])


if __name__ == "__main__":
    sys.exit(main())
