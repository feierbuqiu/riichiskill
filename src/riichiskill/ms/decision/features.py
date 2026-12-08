"""MS-3：从“窗口内各列求和”得到打法比率特征。

特征清单与定义就是天凤 DEC-1 的 riichiskill.decision.features.FEATS（132 个，名字、分子、分母、最小分母、分组都相同），只改四个“平均点数”类特征的分母：
    agari_val  = agari_val_sum / agari_val_n            （DEC-1：/ agari）
    houju_val  = houju_val_sum / houju_val_n            （DEC-1：/ houju_hora）
    riichi_val = agari_riichi_val_sum / agari_riichi_val_n   （DEC-1：/ agari_riichi）
    open_val   = agari_open_val_sum / agari_open_val_n       （DEC-1：/ agari_open）
分母换成“点数合计实际累计的次数”。天凤与雀魂 A 通道上两者相等，所以这四个特征在这两种数据上与 DEC-1 完全相同；
雀魂 B 通道（旧格式）上去掉了点数推不出来的和了（每个对局最后一个小局的和了）。
"""
from __future__ import annotations

import re

import numpy as np

from riichiskill.decision import features as TF

from . import schema as S

_TERM = re.compile(r"([+-]?)\s*([a-z0-9_]+)")
_OVERRIDE = {"agari_val": "agari_val_n", "houju_val": "houju_val_n", "riichi_val": "agari_riichi_val_n",
             "open_val": "agari_open_val_n"}


def _parse(expr: str) -> list[tuple[int, int]]:
    out = []
    pos = 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TERM.match(expr, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"表达式无法解析：{expr!r}")
        sign = -1 if m.group(1) == "-" else 1
        name = m.group(2)
        if name not in S.INDEX:
            raise KeyError(f"表达式 {expr!r} 里的列 {name} 不在 schema 里")
        out.append((sign, S.INDEX[name]))
        pos = m.end()
        while pos < len(expr) and expr[pos] == " ":
            pos += 1
    return out


class Feat:
    __slots__ = ("name", "group", "num", "den", "desc", "min_den", "num_expr", "den_expr", "scale")

    def __init__(self, name, group, num, den, desc, min_den=10, scale=1.0):
        self.name, self.group, self.num_expr, self.den_expr = name, group, num, den
        self.num, self.den = _parse(num), _parse(den)
        self.desc, self.min_den, self.scale = desc, min_den, scale


FEATS: list[Feat] = []
for _f in TF.FEATS:
    FEATS.append(Feat(_f.name, _f.group, _f.num_expr, _OVERRIDE.get(_f.name, _f.den_expr), _f.desc, _f.min_den, _f.scale))

NAMES = [f.name for f in FEATS]
GROUP = np.array([f.group for f in FEATS], np.int8)
NF = len(FEATS)
INDEX = {f.name: i for i, f in enumerate(FEATS)}
assert NAMES == TF.NAMES and NF == TF.NF


def _sum_expr(sums: np.ndarray, terms) -> np.ndarray:
    out = np.zeros(sums.shape[:-1], np.float64)
    for sign, ci in terms:
        out += sign * sums[..., ci].astype(np.float64)
    return out


def compute(sums: np.ndarray) -> np.ndarray:
    """sums: (..., S.NCOL) 窗口内各计数列的合计。返回 (..., NF) 的比率；分母不足时为 NaN。（与 DEC-1 的 compute 同式）"""
    sums = np.asarray(sums)
    out = np.full(sums.shape[:-1] + (NF,), np.nan, np.float64)
    for j, f in enumerate(FEATS):
        num = _sum_expr(sums, f.num)
        den = _sum_expr(sums, f.den)
        ok = den >= f.min_den
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(ok, num / np.where(den == 0, 1.0, den), np.nan)
        out[..., j] = v * f.scale
    return out


def describe_rows() -> list[dict]:
    return [dict(name=f.name, group=int(f.group), numerator=f.num_expr, denominator=f.den_expr, min_den=f.min_den,
                 definition=f.desc, changed_vs_dec1=f.name in _OVERRIDE) for f in FEATS]
