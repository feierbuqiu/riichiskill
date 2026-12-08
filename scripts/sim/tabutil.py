"""SIM-1 脚本共用的小表格工具（环境里没有 pandas，只用 csv 与 numpy）。"""
import csv

import numpy as np


def _fmt(v, float_fmt):
    if isinstance(v, (float, np.floating)):
        if np.isfinite(v) and float(v).is_integer() and abs(v) < 1e12:
            return str(int(v))
        return float_fmt % v
    return v


class Table:
    """按列存放的表：cols 是 {列名: numpy 数组}；能转成数的列存浮点数，其余存字符串。"""

    def __init__(self, cols):
        self.cols = cols

    @staticmethod
    def read(path):
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cols = {}
        for k in rows[0].keys():
            vals = [r[k] for r in rows]
            try:
                cols[k] = np.array([float(v) if v != "" else np.nan for v in vals])
            except ValueError:
                cols[k] = np.array(vals, dtype=object)
        return Table(cols)

    @staticmethod
    def concat(tabs):
        keys = list(tabs[0].cols.keys())
        return Table({k: np.concatenate([t.cols[k] for t in tabs]) for k in keys})

    def __getitem__(self, k):
        return self.cols[k]

    def __len__(self):
        return len(next(iter(self.cols.values())))

    def where(self, mask):
        return Table({k: v[mask] for k, v in self.cols.items()})

    def groups(self, *keys):
        """按若干列分组，按键升序依次给出 (键元组, 子表)。"""
        n = len(self)
        buckets = {}
        for i in range(n):
            buckets.setdefault(tuple(self.cols[k][i] for k in keys), []).append(i)
        for key in sorted(buckets.keys()):
            yield key, self.where(np.array(buckets[key]))

    def write(self, path, float_fmt="%.5g"):
        keys = list(self.cols.keys())
        with open(path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(keys)
            for i in range(len(self)):
                wr.writerow([_fmt(v, float_fmt) for v in (self.cols[k][i] for k in keys)])


def table_from_rows(header, rows):
    return Table({h: np.array([r[j] for r in rows], dtype=object if any(isinstance(r[j], str) for r in rows) else float)
                  for j, h in enumerate(header)})
