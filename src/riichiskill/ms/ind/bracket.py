"""IND-1d 任务 2：人群平均路径按“至少打满同一档半庄数的账号”取。

问题：王座之间的留出块检验里 z 的均值是正的（+0.16 到 +0.30），集中在账号开头 100 个半庄的块：实际比预测高 3 到 7 分。
总控的判断：人群平均路径 μ 在开头几块被“打不久就离开的账号”拉低，而被评价的长记录账号开头并不低。
最简单的改法：评价一个打了 N 个半庄的账号时，路径里 T 个半庄以内的部分取“至少打满 T 个半庄的账号”的平均路径，T = 不超过 N 的最大一档（50、100、200、500、1000、2000）；
T 以后的部分沿用参数文件里的 μ。交叉拟合：折 f 的账号用折 1−f 的账号算这条路径（与参数本身的估法一致）。
这里的路径是原始平均（每个账号每 100 个半庄一段，前 50 个半庄一档时只取前 50 个半庄一段），不是广义最小二乘；其余参数一律不动。
"""
from __future__ import annotations

import dataclasses

import numpy as np

BRACKETS = (50, 100, 200, 500, 1000, 2000)
NEED = 0.95                  # 一段里有修正项的半庄不少于 0.95 倍段长的账号才算


def bracket_of(N: int) -> int | None:
    """不超过 N 的最大一档；N 不到 50 返回 None（不改路径）。"""
    ok = [T for T in BRACKETS if T <= N]
    return ok[-1] if ok else None


def survivor_path(G, cum, T: int, fold_train: int) -> tuple[np.ndarray, int]:
    """折 fold_train 里至少打满 T 个半庄的账号：前 T 个半庄每 100 个半庄一段的平均修正后成绩（T = 50 时只有前 50 个半庄这一段，放在路径的第 0 项）。
    返回 (各段平均, 账号数)。"""
    idx = np.flatnonzero((G.G >= T) & (G.fold == fold_train))
    segs = [(0, 50)] if T < 100 else [(100 * k, 100) for k in range(T // 100)]
    vals = []
    for s, n in segs:
        c, o = cum.block(idx, s, n)
        ok = (c >= NEED * n) & ~np.isnan(o)
        vals.append(float(o[ok].mean()))
    return np.array(vals), int(len(idx))


def with_path(st: dict, vals: np.ndarray) -> dict:
    """参数集 st（evaluate2.get_set 的结果）里路径的前 len(vals) 项换成 vals，其余不动。"""
    mu = np.array(st["par"].mu, np.float64).copy()
    mu = np.r_[mu, np.full(max(len(vals) - len(mu), 0), mu[-1])]
    mu[:len(vals)] = vals
    return dict(st, par=dataclasses.replace(st["par"], mu=mu))


class Paths:
    """按（档, 训练折）缓存的路径；get(st, f, N) = 折 f 的账号在窗口 N 用的参数集（路径换成折 1−f 里打满 T 个半庄的账号的）。"""

    def __init__(self, G, cum):
        self.G, self.cum = G, cum
        self.cache: dict[tuple[int, int], tuple[np.ndarray, int]] = {}

    def path(self, T: int, fold_train: int):
        key = (T, fold_train)
        if key not in self.cache:
            self.cache[key] = survivor_path(self.G, self.cum, T, fold_train)
        return self.cache[key]

    def get(self, st: dict, f: int, N: int) -> dict:
        T = bracket_of(N)
        if T is None:
            return st
        return with_path(st, self.path(T, 1 - f)[0])
