"""IND-1 的表格输出：CSV 与文本表（竖线分隔）。只放人群层面的汇总数。"""
from __future__ import annotations

import csv
from pathlib import Path


def write_csv(path: Path, rows: list[dict], cols: list[str] | None = None) -> None:
    if not rows:
        return
    cols = cols or list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt_csv(r.get(c)) for c in cols])


def _fmt_csv(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def fmt(v, spec: str) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v != v:
        return "—"
    if spec == "pct":
        return f"{100 * v:.1f}%"
    if spec == "pct2":
        return f"{100 * v:.2f}%"
    if spec == "int":
        return f"{int(round(v)):,}"
    if spec == "s":
        return str(v)
    return format(v, spec)


def text_table(rows: list[dict], spec: list[tuple[str, str, str]]) -> list[str]:
    """spec = [(键, 列标题, 格式)]；格式：'.2f'、'+.3f'、'int'、'pct'、's'。返回文本行（竖线分隔，首行是标题，次行是分隔线）。"""
    head = "| " + " | ".join(t for _, t, _ in spec) + " |"
    sep = "|" + "|".join("---" for _ in spec) + "|"
    body = ["| " + " | ".join(fmt(r.get(k), f) for k, _, f in spec) + " |" for r in rows]
    return [head, sep] + body
