"""IND-2：抽样记录上估的参数 → 更完整的记录的换算。

抽到的半庄序号 g 与完整的半庄序号 t 的关系：一个完整记录里每个半庄以概率 p 独立被抽到，所以完整记录的 t 个半庄里平均抽到 p·t 个，g ≈ p·t。
设目标记录的抽样比例是原记录的 r 倍（抽样记录 → 完整记录：r = 1/p；把玉之间抽样记录再抽稀一半后换回去：r = 2）：
  半庄序号轴上的长度（OU 的相关长度 ℓ、开头的偏离的衰减长度 ℓ0）  目标 = 原 × r
  日历天数轴上的长度                                              不变
  各项的方差（τ²、ω²、ξ²）                                         不变（过程在每个时刻的边际方差与抽不抽样无关）
  人群平均路径 μ（按原记录的半庄序号每 100 个一块）                目标记录的第 t 个半庄用 μ 在序号 t ÷ r 处的值（scale = 1 ÷ r）
  块平均噪声的放大比例 f                                          规则（要检验）：f 目标 = f 原 × r（同一天打的半庄共享一部分噪声；记录越完整，同一天里的半庄越多，放大越大）
  账号内方差 s²、s²(水平) 的关系                                  不变（每个半庄的成绩方差与抽样无关）
"""
from __future__ import annotations

from . import c_axis as CA


def convert_by_ratio(st: dict, r: float, f_rule: str = "mul") -> dict:
    """st = dict(form, par（含 'mu'）, s2, sl, scale)。返回换算后的参数集（不改原来的）。f_rule：'mul' = f × r（规则）；'keep' = f 不变（对照）。"""
    st2 = dict(st)
    form: CA.Form = st["form"]
    par = dict(st["par"])
    for i, ax in enumerate(form.ou):
        if ax == "g":
            par[f"lu{i}"] = par[f"lu{i}"] * r
    for e, ax in enumerate(form.dec):
        if ax == "g":
            par[f"ld{e}"] = par[f"ld{e}"] * r
    if f_rule == "mul":
        par["f"] = par["f"] * r
    elif f_rule != "keep":
        raise ValueError(f_rule)
    st2["par"] = par
    st2["scale"] = float(st.get("scale", 1.0)) / r
    return st2


def convert_to_complete(st: dict, p: float, f_rule: str = "mul") -> dict:
    """抽样比例 p 的记录上估的参数 → 完整记录。"""
    return convert_by_ratio(st, 1.0 / p, f_rule)
