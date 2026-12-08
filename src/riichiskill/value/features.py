"""G 的输入特征：numpy 与 torch 两种后端共用同一份定义（同一份代码，按输入类型自动选后端）。

状态数组：形状 (n, 8)，列依次为（STATE_COLS）
  round_idx  局序 0..15 = 场风 × 4 + 局数 − 1（东一 0 … 东四 3，南一 4 … 南四 7，西一 8 … 西四 11，北一 12 … 北四 15）
  honba      本场数
  kyotaku    场上的供托数（立直棒根数，每根 1000 点）
  oya        亲家座位（绝对编号，0 号是起家）。天凤规则下局数每进一局亲家换一位，所以 oya = round_idx mod 4
  pts0..3    四家点数（绝对座位）

特征分组（FEATURE_GROUPS；消融时整组打开或关闭）
  round   局序的独热（0..round_clip，更大的局序并入 round_clip；训练数据里没有北场，所以默认 round_clip = 11）
  oya     亲家座位的独热
  stick   本场、供托（截断后缩放）
  pts     四家点数缩放：(点数 − 25000) / 10000
  rank    当前名次的独热（每个座位 4 维，同分座位号小者靠前）和按名次排好的点数（缩放同上）
  diff    点数差：六对座位两两之差 / 10000，相邻名次之间的差 / 10000
  thr     离 30,000 和离 0 的距离：relu((30000−点数)/10000)、relu((点数−30000)/10000)、relu((10000−点数)/10000)，
          以及一位点数离 30,000 的两个方向
  remain  离对局结束还有几局：东南局里剩的局数 / 8（西场起为 0）、是否南四局、是否西场以后、西场剩的局数 / 4
  dealer  亲家的当前名次（独热）、亲家点数缩放、亲家比一位少多少 / 10000

输出为 float32 的 (n, D)。numpy 与 torch 版本逐元素运算完全相同（比较、加减乘除），结果应当逐位一致。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STATE_COLS = ("round_idx", "honba", "kyotaku", "oya", "pts0", "pts1", "pts2", "pts3")
N_STATE = len(STATE_COLS)

FEATURE_GROUPS = ("round", "oya", "stick", "pts", "rank", "diff", "thr", "remain", "dealer")
_SCALE = 10000.0
_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


@dataclass(frozen=True)
class FeatureSpec:
    groups: tuple = FEATURE_GROUPS
    round_clip: int = 11

    def __post_init__(self):
        bad = [g for g in self.groups if g not in FEATURE_GROUPS]
        if bad:
            raise ValueError(f"未知特征组：{bad}")

    def dims(self) -> dict:
        full = {"round": self.round_clip + 1, "oya": 4, "stick": 2, "pts": 4, "rank": 20, "diff": 9, "thr": 14,
                "remain": 4, "dealer": 6}
        return {g: full[g] for g in FEATURE_GROUPS if g in self.groups}

    @property
    def dim(self) -> int:
        return int(sum(self.dims().values()))

    def to_json(self) -> dict:
        return {"groups": list(self.groups), "round_clip": int(self.round_clip)}

    @staticmethod
    def from_json(d: dict) -> "FeatureSpec":
        return FeatureSpec(tuple(d["groups"]), int(d["round_clip"]))


DEFAULT_SPEC = FeatureSpec()


# ---------------------------------------------------------------- 两种后端的少数几个基本操作
class _NP:
    @staticmethod
    def cat(xs):
        return np.concatenate(xs, axis=-1)

    @staticmethod
    def stack(xs):
        return np.stack(xs, axis=-1)

    @staticmethod
    def relu(x):
        return np.maximum(x, np.float32(0.0))

    @staticmethod
    def clip(x, lo, hi):
        return np.clip(x, np.float32(lo), np.float32(hi))

    @staticmethod
    def f(b):
        return b.astype(np.float32)


def _torch_ops():
    import torch

    class _TH:
        @staticmethod
        def cat(xs):
            return torch.cat(xs, dim=-1)

        @staticmethod
        def stack(xs):
            return torch.stack(xs, dim=-1)

        @staticmethod
        def relu(x):
            return torch.relu(x)

        @staticmethod
        def clip(x, lo, hi):
            return torch.clamp(x, min=float(lo), max=float(hi))

        @staticmethod
        def f(b):
            return b.to(torch.float32)

    return _TH


def _ops_for(x):
    if isinstance(x, np.ndarray):
        return _NP
    return _torch_ops()


def build_features(states, spec: FeatureSpec = DEFAULT_SPEC):
    """states：(n, 8) float32 的 numpy 数组或 torch 张量 → (n, spec.dim) float32。"""
    ops = _ops_for(states)
    ridx, honba, kyo, oya = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
    p = [states[:, 4 + i] for i in range(4)]
    f = ops.f
    z = [ops.clip((pi - 25000.0) / _SCALE, -15.0, 15.0) for pi in p]

    # 当前名次：点数高者靠前，同分座位号小者靠前
    rk = []
    for i in range(4):
        r = 0.0
        for j in range(4):
            if j == i:
                continue
            r = r + f(p[j] > p[i]) if j > i else r + f(p[j] >= p[i])
        rk.append(r)
    rk_oh = [[f(rk[i] == float(k)) for k in range(4)] for i in range(4)]              # [座位][名次]
    srt = []                                                                           # 按名次排好的点数（一位在前）
    for k in range(4):
        s = 0.0
        for i in range(4):
            s = s + p[i] * rk_oh[i][k]
        srt.append(s)
    o_oh = [f(oya == float(k)) for k in range(4)]

    parts = []
    g = spec.groups
    if "round" in g:
        rc = ops.clip(ridx, 0, spec.round_clip)
        parts.append(ops.stack([f(rc == float(k)) for k in range(spec.round_clip + 1)]))
    if "oya" in g:
        parts.append(ops.stack(o_oh))
    if "stick" in g:
        parts.append(ops.stack([ops.clip(honba, 0, 16) / 4.0, ops.clip(kyo, 0, 8) / 2.0]))
    if "pts" in g:
        parts.append(ops.stack(z))
    if "rank" in g:
        parts.append(ops.stack([rk_oh[i][k] for i in range(4) for k in range(4)]
                               + [ops.clip((srt[k] - 25000.0) / _SCALE, -15.0, 15.0) for k in range(4)]))
    if "diff" in g:
        parts.append(ops.stack([ops.clip((p[i] - p[j]) / _SCALE, -20.0, 20.0) for i, j in _PAIRS]
                               + [(srt[k] - srt[k + 1]) / _SCALE for k in range(3)]))
    if "thr" in g:
        parts.append(ops.stack([ops.relu((30000.0 - p[i]) / _SCALE) for i in range(4)]
                               + [ops.relu((p[i] - 30000.0) / _SCALE) for i in range(4)]
                               + [ops.relu((10000.0 - p[i]) / _SCALE) for i in range(4)]
                               + [ops.relu((30000.0 - srt[0]) / _SCALE), ops.relu((srt[0] - 30000.0) / _SCALE)]))
    if "remain" in g:
        is_west = f(ridx >= 8.0)
        parts.append(ops.stack([ops.relu(8.0 - ridx) / 8.0, f(ridx == 7.0), is_west,
                                is_west * ops.clip(12.0 - ridx, 0, 4) / 4.0]))
    if "dealer" in g:
        oya_rank = [sum(o_oh[i] * rk_oh[i][k] for i in range(4)) for k in range(4)]
        oya_pts = sum(o_oh[i] * p[i] for i in range(4))
        oya_z = sum(o_oh[i] * z[i] for i in range(4))
        parts.append(ops.stack(oya_rank + [oya_z, ops.clip((srt[0] - oya_pts) / _SCALE, -20.0, 20.0)]))
    if not parts:
        raise ValueError("至少要有一组特征")
    return ops.cat(parts)


def make_states(bakaze, kyoku, honba, kyotaku, oya, pts) -> np.ndarray:
    """把天凤小局表里的各列拼成状态数组。bakaze：0 东 1 南 2 西 3 北；kyoku：局数 1..4；pts：(n, 4)。→ (n, 8) float32。"""
    bakaze = np.asarray(bakaze, dtype=np.int64)
    kyoku = np.asarray(kyoku, dtype=np.int64)
    n = bakaze.shape[0]
    out = np.empty((n, N_STATE), np.float32)
    out[:, 0] = bakaze * 4 + kyoku - 1
    out[:, 1] = np.asarray(honba)
    out[:, 2] = np.asarray(kyotaku)
    out[:, 3] = np.asarray(oya)
    out[:, 4:8] = np.asarray(pts)
    return out


def as_state_array(states) -> np.ndarray:
    """接受 (n, 8) 或 (8,) 的任意数值数组，返回 (n, 8) float32；形状不对时报错。"""
    s = np.asarray(states)
    if s.ndim == 1:
        s = s[None, :]
    if s.ndim != 2 or s.shape[1] != N_STATE:
        raise ValueError(f"状态数组的形状应为 (n, {N_STATE})，列为 {STATE_COLS}；收到 {s.shape}")
    return np.ascontiguousarray(s, dtype=np.float32)
