"""IND-2 第三步：IND-1 的参数（抽样记录，时间轴 = 抽到的半庄序号）→ 完整记录的参数（时间轴 = 完整记录里的半庄序号）。

换算规则（第一步定下的时间轴：半庄序号；第二步抽稀再还原检验过，f 的规则用“不变”）：
  半庄序号轴上的长度（短期漂移的相关长度 ℓ1、ℓ2，开头偏离的衰减长度 ℓ0，技术分自己的短期部分的相关长度 ℓv）  ÷ p
  各项方差（τ²、ω²、ξ²、技术分各项）、载荷 λ、f、账号内方差与协方差                                           不变
  人群平均路径 μ 与技术分的块偏移 ν（原来按抽到的半庄每 100 个一块）                                          完整记录里第 k 个 100 个半庄的块取原路径的第 ⌊p·k⌋ 块
牌运修正的水平：旧格式 = IND-1 的账号内方差与水平关系；完整信息 = 同一套乘以比例 ratio（全信息修正后账号内方差 ÷ β² 对旧格式修正后账号内方差，见 v5_40）。
输出的参数集与 params_v4.json 同形状，所以 evaluate2 里的 evaluate / forecast80 / conf_pair 不改就能用。
"""
from __future__ import annotations

import copy
import math

import numpy as np


def expand_path(arr, p: float) -> np.ndarray:
    """抽样序号每 100 个一块的路径 → 完整序号每 100 个一块的路径：完整记录的第 k 块（第 100k 到 100k+99 个半庄）对应抽样序号 p·100k，即原路径的第 ⌊p·k⌋ 块；最后一个值沿用。"""
    arr = np.asarray(arr, np.float64)
    J = len(arr)
    K = int(math.ceil(J / p)) + 1
    idx = np.minimum(np.floor(p * np.arange(K) + 1e-9).astype(np.int64), J - 1)
    return arr[idx]


def convert_set(d: dict, p: float, ratio: float = 1.0) -> dict:
    """一个参数集（par、s2、sl、tp、…）→ 完整记录的参数集（p = 抽样比例；ratio = 账号内方差的比例，旧格式 1）。不改原来的。"""
    d = copy.deepcopy(d)
    par = d["par"]
    for k in ("l1", "l2", "l0"):
        par[k] = float(par[k]) / p
    par["mu"] = [float(x) for x in expand_path(par["mu"], p)]
    tp = d["tp"]
    tp["lv"] = float(tp["lv"]) / p
    tp["nu"] = [[float(x) for x in expand_path(r, p)] for r in tp["nu"]]
    if ratio != 1.0:
        d["s2"] = float(d["s2"]) * ratio
        sl = d["sl"]
        for k in ("a0", "b", "se_a0", "se_b", "s2_pooled"):
            if k in sl:
                sl[k] = float(sl[k]) * ratio
    d["se"] = None          # 抽样记录上的标准误对完整记录的参数没有直接意义
    return d


def convert_room(R: dict, p: float, ratio: float = 1.0) -> dict:
    R = copy.deepcopy(R)
    R["sets"] = {k: convert_set(v, p, ratio) for k, v in R["sets"].items()}
    R["tech_cap"] = 10 ** 6                  # 完整记录自己的技术分没有研究用的账号上限
    R["calibration"] = {}                    # 向前看检验的格子是抽样记录上的，不写进完整记录的参数里（换算的检验见 validation）
    return R


def convert_params(P: dict, p: float, ratio: float = 1.0, room: str = "jade") -> dict:
    """params_v4.json 形状的参数 → 完整记录。玉之间的两版（blend.early = 第二版，rooms 里的 = 第三版）都换算，窗口过渡的两个端点 ÷ p；其余部分原样。"""
    P = copy.deepcopy(P)
    P["rooms"][room] = convert_room(P["rooms"][room], p, ratio)
    bl = P["blend"]
    bl["early"] = convert_room(bl["early"], p, ratio)
    bl["lo"] = float(bl["lo"]) / p
    bl["hi"] = float(bl["hi"]) / p
    P["complete"] = dict(p=float(p), ratio=float(ratio), room=room)
    return P


def day_component_set(fit: dict, p: float, ratio: float = 1.0) -> dict:
    """第一步里 Z1dg（日历天数轴上的短期起伏 + 半庄序号轴上衰减的开头偏离）的一折拟合 → 完整记录的参数集（c_axis 的 par 形状）。
    日历轴上的长度不变；半庄序号轴上的 ℓ0 ÷ p；μ 的路径用 scale = p（完整记录的第 t 个半庄对应抽样序号 p·t）。"""
    par = dict(fit["par"])
    par["ld0"] = float(par["ld0"]) / p
    return dict(par=par, s2=float(fit["s2"]) * ratio, sl={k: (float(v) * ratio if k in ("a0", "b", "se_a0", "se_b", "s2_pooled") else v) for k, v in fit["sl"].items()}, scale=float(p))
