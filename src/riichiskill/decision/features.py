"""DEC-1 第二步：从“窗口内各列求和”得到打法比率特征（唯一的定义来源）。

输入：窗口内座位级计数列的合计向量（长度 = schema.NCOL，来自 schema.py 的列；窗口 = 该账号一段连续的半庄）。
输出：一个比率向量。每个特征 = 分子列之和 / 分母列之和（表达式只有加减），分母小于 min_den 时记为缺失（NaN）。
只用第 1 到 6 组的列；第 7 组（名次、赛前段位、R 值）不在这里，由 windows.py 单独给出。
“全视野”口径的特征（有效进张枚数 eff、听牌枚数 rch_wait_sum）用到了他家的手牌，名字里带 full，按任务单只作描述性特征。
"""
from __future__ import annotations

import re

import numpy as np

from . import schema as S

_TERM = re.compile(r"([+-]?)\s*([a-z0-9_]+)")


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
        self.name = name
        self.group = group
        self.num_expr = num
        self.den_expr = den
        self.num = _parse(num)
        self.den = _parse(den)
        self.desc = desc
        self.min_den = min_den
        self.scale = scale


FEATS: list[Feat] = []


def F(name, group, num, den, desc, min_den=10, scale=1.0):
    if any(f.name == name for f in FEATS):
        raise ValueError(f"重复的特征名 {name}")
    FEATS.append(Feat(name, group, num, den, desc, min_den, scale))


# ====================================================================================== 第 1 组：基本结果
F("agari_rate", 1, "agari", "n_kyoku", "和了率：和了次数 / 局数", 1)
F("tsumo_share", 1, "agari_tsumo", "agari", "自摸占和了的比例")
F("houju_rate", 1, "houju", "n_kyoku", "放铳率：放铳局数 / 局数", 1)
F("tsumoed_rate", 1, "tsumoed", "n_kyoku", "被自摸率：被自摸局数 / 局数", 1)
F("riichi_rate", 1, "riichi_decl", "n_kyoku", "立直率：宣言立直次数 / 局数", 1)
F("riichi_success", 1, "riichi_ok", "riichi_decl", "立直成立率：成立 / 宣言（宣言牌被荣和的立直不成立）")
F("fuuro_rate", 1, "fuuro_kyoku", "n_kyoku", "副露率：副露局数 / 局数", 1)
F("ry_tenpai_rate", 1, "ry_tenpai", "ry_n", "荒牌平局时的听牌率")
F("agari_val", 1, "agari_val_sum", "agari", "平均和了点数（牌型点数，不含本场供托）")
F("houju_val", 1, "houju_val_sum", "houju_hora", "平均放铳点数（被荣和的牌型点数）")
F("agari_turn", 1, "agari_turn_sum", "agari", "平均和了巡目")
F("agari_riichi_rate", 1, "agari_riichi", "n_kyoku", "立直和了率：立直和了次数 / 局数", 1)
F("agari_open_rate", 1, "agari_open", "n_kyoku", "副露和了率：副露和了次数 / 局数", 1)
F("agari_dama_rate", 1, "agari_dama", "n_kyoku", "默听和了率：默听和了次数 / 局数", 1)
F("riichi_val", 1, "agari_riichi_val_sum", "agari_riichi", "立直和了的平均点数")
F("open_val", 1, "agari_open_val_sum", "agari_open", "副露和了的平均点数")
F("riichi_win", 1, "agari_riichi", "riichi_ok", "立直成立后的和了率")
F("riichi_houju", 1, "houju_in_riichi", "riichi_ok", "立直成立后的放铳率")
F("riichi_tsumo_share", 1, "agari_riichi_tsumo", "agari_riichi", "立直和了中自摸的比例")
F("houju_to_riichi_share", 1, "houju_to_riichi", "houju_hora", "被荣和中和了者已立直的比例")
F("houju_to_open_share", 1, "houju_to_open", "houju_hora", "被荣和中和了者有副露的比例")
F("fuuro_houju_rate", 1, "fuuro_houju", "fuuro_kyoku", "有副露的局里放铳的比例")

# ====================================================================================== 第 2 组：速度与效率
# 决策格（无他家立直）：门清 + 副露合并，按 sh14 桶
for _b, _t in ((0, "sh14=0"), (1, "sh14=1"), (2, "sh14>=2")):
    _n = "+".join(f"dg_c0_{st}_s{_b}_n" for st in "mo")
    for _f, _ft in (("b1", "退一向听"), ("b2", "退两向听及以上")):
        _x = "+".join(f"dg_c0_{st}_s{_b}_{_f}" for st in "mo")
        F(f"back_{_f}_c0_s{_b}", 2, _x, _n, f"无他家立直、{_t} 时的{_ft}率（打牌后向听数变大的比例）", 20)
for _st, _tt in (("m", "门清"), ("o", "有副露")):
    _n = "+".join(f"dg_c0_{_st}_s{_b}_n" for _b in range(3))
    _x = "+".join(f"dg_c0_{_st}_s{_b}_keep" for _b in range(3))
    F(f"keep_c0_{_st}", 2, _x, _n, f"无他家立直、{_tt}时保持最小向听数的打牌比例", 20)
for _T in S.SH_TURNS:
    F(f"sh{_T}_mean", 2, f"sh{_T}_sum", f"sh{_T}_n", f"第 {_T} 巡状态的平均向听数", 20)
    F(f"sh{_T}_le0", 2, f"sh{_T}_le0", f"sh{_T}_n", f"第 {_T} 巡状态已听牌的比例", 20)
    F(f"sh{_T}_le1", 2, f"sh{_T}_le1", f"sh{_T}_n", f"第 {_T} 巡状态向听数 ≤ 1 的比例", 20)
    F(f"sh{_T}_eff_full", 2, f"sh{_T}_eff", f"sh{_T}_n", f"第 {_T} 巡状态的平均有效进张枚数（全视野）", 20)
    F(f"sh{_T}_open", 2, f"sh{_T}_open", f"sh{_T}_n", f"第 {_T} 巡状态有副露的比例", 20)
for _k in (3, 2, 1, 0):
    F(f"t{_k}_mean", 2, f"t{_k}_sum", f"t{_k}_n", f"首次达到向听数 ≤ {_k} 的平均巡目（达到的小局里）", 20)
F("dur_3to2", 2, "t2_sum-t3_sumnx", "t2_n", "从向听数 ≤ 3 到 ≤ 2 平均用的巡数", 20)
F("dur_2to1", 2, "t1_sum-t2_sumnx", "t1_n", "从向听数 ≤ 2 到 ≤ 1 平均用的巡数", 20)
F("dur_1to0", 2, "t0_sum-t1_sumnx", "t0_n", "从向听数 ≤ 1 到听牌平均用的巡数", 20)
F("conv_3to2", 2, "t2_n", "t3_n", "达到向听数 ≤ 3 的小局里继续达到 ≤ 2 的比例", 20)
F("conv_2to1", 2, "t1_n", "t2_n", "达到向听数 ≤ 2 的小局里继续达到 ≤ 1 的比例", 20)
F("conv_1to0", 2, "t0_n", "t1_n", "达到向听数 ≤ 1 的小局里继续达到听牌的比例（一向听到听牌的转化）", 20)
F("tenpai_reach", 2, "t0_n", "n_kyoku", "有听牌状态的小局比例（含开局即听）", 1)

# ====================================================================================== 第 3 组：立直判断
F("rdec_rate", 3, "rdec_do", "rdec_n", "门清听牌时的立直率（每个决策点）", 20)
F("rdec1_rate", 3, "rdec1_do", "rdec1_n", "每局第一个立直机会上的立直率", 20)
F("rdec_c0_rate", 3, "rdec_c0_do", "rdec_c0_n", "无他家立直时听牌的立直率（先制）", 20)
F("rdec_c1_rate", 3, "rdec_c1_do", "rdec_c1_n", "已有他家立直时听牌的立直率（追立直）", 20)
F("rdec_freq", 3, "rdec1_n", "n_kyoku", "有门清听牌决策点的小局比例", 1)
F("rch_first_share", 3, "rch_first", "riichi_decl", "立直宣言中先制的比例")
F("rch_turn", 3, "rch_turn_sum", "riichi_decl", "平均立直宣言巡目")
F("rch_wait_full", 3, "rch_wait_sum", "rch_wait_n", "宣言后平均听牌枚数（全视野）")
F("rch_wait_self", 3, "rch_wait_self_sum", "rch_wait_n", "宣言后平均听牌枚数（本家视角）")
F("rch_dora", 3, "rch_dora_sum", "riichi_decl", "宣言时手牌与副露里平均宝牌枚数（不含里宝）")
F("rch_furiten", 3, "rch_furiten", "riichi_decl", "振听立直占宣言的比例")

# ====================================================================================== 第 4 组：副露判断
F("call_per_kyoku", 4, "call_n", "n_kyoku", "每局副露次数（吃碰大明杠）", 1)
F("call_chi_share", 4, "call_chi", "call_n", "副露中吃的比例")
F("call_pon_share", 4, "call_pon", "call_n", "副露中碰的比例")
F("call_dkan_share", 4, "call_dkan", "call_n", "副露中大明杠的比例")
F("ankan_per_kyoku", 4, "ankan_n", "n_kyoku", "每局暗杠次数", 1)
F("kakan_per_kyoku", 4, "kakan_n", "n_kyoku", "每局加杠次数", 1)
F("call_first_turn", 4, "call_first_turn_sum", "fuuro_kyoku", "第一次副露的平均巡目")
F("call_adv", 4, "callcp_adv", "callcp_n", "吃碰使向听数前进的比例")
F("call_back", 4, "callcp_back", "callcp_n", "吃碰使向听数变大的比例")
F("call_sh0", 4, "call_sh0", "call_n", "副露前已听牌的比例")
F("call_sh1", 4, "call_sh1", "call_n", "副露前一向听的比例")
F("call_sh2", 4, "call_sh2", "call_n", "副露前两向听的比例")
F("call_sh3p", 4, "call_sh3p", "call_n", "副露前三向听及以上的比例")
F("call_vsr", 4, "call_vsr", "call_n", "副露发生在他家立直之后的比例")
F("call_dora", 4, "call_dora_sum", "call_n", "副露后手牌与副露里平均宝牌枚数")

# ====================================================================================== 第 5 组：攻防（有他家立直）
for _b, _t in ((0, "sh14=0"), (1, "sh14=1"), (2, "sh14>=2")):
    _n = "+".join(f"dg_c1_{st}_s{_b}_n" for st in "mo")
    F(f"ns_c1_s{_b}", 5, "+".join(f"dg_c1_{st}_s{_b}_ns" for st in "mo"), _n, f"他家立直中、{_t} 时打出非现物的比例", 20)
    F(f"nse_c1_s{_b}", 5, "+".join(f"dg_c1_{st}_s{_b}_nse" for st in "mo"), _n, f"他家立直中、{_t} 时打出非扩展安全牌的比例", 20)
    F(f"dealin_c1_s{_b}", 5, "+".join(f"dg_c1_{st}_s{_b}_dealin" for st in "mo"), _n, f"他家立直中、{_t} 时每次打牌被荣和的比例", 20)
    F(f"back_c1_s{_b}", 5, "+".join(f"dg_c1_{st}_s{_b}_{f}" for st in "mo" for f in ("b1", "b2")), _n,
      f"他家立直中、{_t} 时打牌后向听数变大的比例（降向听弃攻）", 20)
_nall = "+".join(f"dg_c1_{st}_s{_b}_n" for st in "mo" for _b in range(3))
F("ns_c1_all", 5, "+".join(f"dg_c1_{st}_s{_b}_ns" for st in "mo" for _b in range(3)), _nall, "他家立直中打出非现物的总比例", 20)
F("nse_c1_all", 5, "+".join(f"dg_c1_{st}_s{_b}_nse" for st in "mo" for _b in range(3)), _nall, "他家立直中打出非扩展安全牌的总比例", 20)
F("dealin_c1_all", 5, "+".join(f"dg_c1_{st}_s{_b}_dealin" for st in "mo" for _b in range(3)), _nall, "他家立直中每次打牌被荣和的总比例", 20)
F("houju_vsr_rate", 5, "houju_vsr", "vsr_kyoku", "有他家立直成立的局里放铳的比例")
F("houju_vsr_nr_rate", 5, "houju_vsr_nr", "vsr_kyoku_nr", "有他家立直成立且本家自己没立直的局里放铳的比例")
F("vsr_decl_share", 5, "vsr_kyoku-vsr_kyoku_nr", "vsr_kyoku", "有他家立直成立的局里本家自己也宣言过立直的比例")

# ====================================================================================== 第 6 组：局况
for _it, _tx, _nm in (("agari", "agari", "和了率"), ("houju", "houju", "放铳率"), ("riichi_ok", "riichi_ok", "立直成立率"),
                      ("fuuro", "fuuro_kyoku", "副露率")):
    _oya = S.NAMES[S.ITEM_OYA[S.ITEMS.index(_tx)]]
    _s = S.NAMES[S.ITEM_S[S.ITEMS.index(_tx)]]
    F(f"{_it}_oya", 6, _oya, "n_kyoku_oya", f"亲家时的{_nm}", 20)
    F(f"{_it}_ko", 6, f"{_tx}-{_oya}", "n_kyoku-n_kyoku_oya", f"子家时的{_nm}", 20)
    F(f"{_it}_east", 6, f"{_tx}-{_s}", "n_kyoku-n_kyoku_s", f"东场时的{_nm}", 20)
    F(f"{_it}_south", 6, _s, "n_kyoku_s", f"南场时的{_nm}", 20)
    _r1 = S.NAMES[S.ITEM_R1[S.ITEMS.index(_tx)]]
    for _r in range(1, 5):
        F(f"{_it}_r{_r}", 6, f"{_tx}_r{_r}" if _tx != "fuuro_kyoku" else f"fuuro_r{_r}", f"n_kyoku_r{_r}",
          f"该局开始时名次为 {_r} 时的{_nm}", 20)

NAMES = [f.name for f in FEATS]
GROUP = np.array([f.group for f in FEATS], np.int8)
NF = len(FEATS)
INDEX = {f.name: i for i, f in enumerate(FEATS)}


def _sum_expr(sums: np.ndarray, terms) -> np.ndarray:
    out = np.zeros(sums.shape[:-1], np.float64)
    for sign, ci in terms:
        out += sign * sums[..., ci].astype(np.float64)
    return out


def compute(sums: np.ndarray) -> np.ndarray:
    """sums: (..., NCOL) 窗口内各计数列的合计。返回 (..., NF) 的比率；分母不足时为 NaN。"""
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
                 definition=f.desc) for f in FEATS]
