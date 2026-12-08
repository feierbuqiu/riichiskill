"""DEC-1 第一步：座位级打法计数表的列定义（唯一的定义来源）。

一行 = 一个半庄里的一个座位（键：game_id、seat；不含账号）。每一列是“次数”或“机会数”，比率到聚合时再算。
本文件里的每个 `_add(...)` 都带有这一列的准确定义；内核（kernel.py）按这里的列号写数，features.py 按这里的列名取数。

通用约定
--------
* 小局 = 一局（东一局、东二局……含本场）。“数据可用”的小局：重放缓存里 err 列为 0，且四家开局特征字都有效；
  不可用的小局整局跳过，不计入任何列（跳过的小局数在 n_skip 列）。
* 巡目：某个座位在该小局里“已打出的牌数”。第 T 次打牌之后的状态叫“第 T 巡的状态”（13−3m 枚）。
  吃、碰之后到打牌之前（14−3m 枚）不是任何一巡的状态。开局配牌状态记为第 0 巡。
  杠（暗杠、加杠、大明杠）之后、摸岭上牌之前的状态也是 13−3m 枚：它的向听数计入“首达时刻”（巡目 = 此时已打出的牌数）
  和“副露前最近一个 13−3m 枚状态”，但不算第 6、9、12 巡的取样（那三项只取第 T 次打牌之后的状态）。
* 向听数：feats 里的向听数（有副露只算一般形；门清取一般形、七对子、国士的最小值）。−1 表示和了形。
  “14 枚向听数”（sh14）：摸牌或吃碰之后、打牌之前的 14−3m 枚手牌的向听数；它等于“打出任意一张牌之后向听数的最小值”
  （hand.discard_shanten 取最小），tests/decision 里逐手核对。
* 他家立直中：其他某个座位的 reach_accepted 事件已经发生（立直成立）。本家自己的立直只看本家的 reach 事件。
* 现物：该牌种（赤五与五同种）出现在某家立直者自己的牌河里（含已被他家鸣走的）。
  “扩展安全牌”：现物，或者立直者立直成立之后被任何一家打出而立直者没有荣和的牌种（立直见逃永久振听，所以也不会被他荣和）。
* 门清：本家没有吃、碰、大明杠（暗杠不破门清）。“副露”只指吃、碰、大明杠。
* 局况：亲家 = 本家是该局的亲；南场 = 场风不是东（含西入）；当时名次 = 该局开始时四家点数的名次（点数相同按座位号小者在前）。
* 只用本家自己的行动和当时的公开信息来定义“机会”；他家的暗手只通过全视野的有效进张枚数（feats 的 eff）出现，并且明确标为“全视野”。

分组（对应任务单的第 1 到 6 组；第 7 组是名次、赛前段位、R 值，由目录库接上，不在内核里）
  1 基本结果  2 速度与效率  3 立直判断  4 副露判断  5 攻防  6 局况
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------------------------------------
_COLS: list[tuple[str, int, str, str]] = []     # (名字, 组, 类型, 定义)
_INDEX: dict[str, int] = {}


def _add(name: str, group: int, desc: str, dtype: str = "i2") -> None:
    if name in _INDEX:
        raise ValueError(f"重复的列名 {name}")
    _INDEX[name] = len(_COLS)
    _COLS.append((name, group, dtype, desc))


# ================================================================================ 第 1 组：基本结果（每局一次机会）
_add("n_kyoku", 1, "局数：本座位参加的、数据可用的小局数。多数比率的分母（每局一次机会）")
_add("agari", 1, "和了次数：hora 事件里本家是和了者（双响时两个和了者各算一次）")
_add("agari_tsumo", 1, "自摸和了次数")
_add("agari_ron", 1, "荣和次数")
_add("houju", 1, "放铳局数：该局有荣和且本家是放铳者（双响放铳同一局只算一次；抢杠也算）")
_add("houju_hora", 1, "被荣和的次数：按 hora 事件计，双响放铳算两次")
_add("riichi_decl", 1, "宣言立直次数：reach 事件（含宣言牌被荣和、立直没有成立的）")
_add("riichi_ok", 1, "立直成立次数：reach_accepted 事件；另加四家立直等中途流局里宣言牌引发流局、但下一小局起始点数显示已付 1000 点的立直（目录库按 REACH step=2 计，与之一致）")
_add("fuuro_kyoku", 1, "副露局数：该局至少有一次吃、碰、大明杠（暗杠、加杠不算）")
_add("ry_n", 1, "荒牌平局局数：小局结果是荒牌平局（目录库 ryuukyoku.kind = exhaust；不含流局满贯和各种中途流局）。"
     "重放缓存把牌山摸完时发生的三家和（ron3）、四开杠（kan4）中途流局记成荒牌，这里按目录库的 kind 改回")
_add("ry_tenpai", 1, "荒牌平局时本家听牌的局数：流局事件之后本家 13−3m 枚状态的向听数为 0")
_add("tsumoed", 1, "被自摸局数：该局有他家自摸和了")
_add("agari_val_sum", 1, "和了点数合计：每次和了的牌型点数（不含本场、供托），由小局头里各家点数变动推出："
     "所有非和了者付出之和 − 300×本场（荣和与自摸同式；双响只有第一个和了者带本场；包牌时放铳者与包牌者各付一半，所以对所有非和了者求和）", "i4")
_add("houju_val_sum", 1, "放铳点数合计：每次被荣和时的牌型点数（口径同 agari_val_sum，不含本场；双响两次都加）", "i4")
_add("agari_turn_sum", 1, "和了巡目合计：每次和了的巡目 = 本家此时已打出的牌数 + 1（自摸与荣和同一口径）")
_add("agari_riichi", 1, "立直和了次数：和了时本家已立直")
_add("agari_open", 1, "副露和了次数：和了时本家有副露（此时必未立直）")
_add("agari_dama", 1, "默听和了次数：和了时门清且未立直。agari_riichi + agari_open + agari_dama = agari")
_add("agari_riichi_tsumo", 1, "立直后自摸和了次数")
_add("agari_riichi_val_sum", 1, "立直和了的点数合计（口径同 agari_val_sum）", "i4")
_add("agari_open_val_sum", 1, "副露和了的点数合计（口径同 agari_val_sum）", "i4")
_add("houju_to_riichi", 1, "被荣和次数中和了者已立直的次数（按 hora 事件计）")
_add("houju_to_open", 1, "被荣和次数中和了者有副露的次数")
_add("houju_to_dama", 1, "被荣和次数中和了者门清且未立直的次数。三者之和 = houju_hora")
_add("houju_in_riichi", 1, "本家已立直（成立后）时放铳的局数")
_add("fuuro_houju", 1, "本家有副露时放铳的局数（放铳时本家已有至少一次吃、碰、大明杠）")
_add("n_skip", 1, "被跳过（数据不可用）的小局数；不计入任何其他列", "i2")

# ================================================================================ 第 2 组：速度与效率 / 第 5 组：攻防
# 决策格：本家每一次“非立直中的打牌”是一个观测。条件：本家此前没有宣言立直（立直宣言牌本身和之后的打牌都不算），
# 且打牌前的 14 枚向听数 sh14 ≥ 0。格子由三个维度决定：
#   ctx   0 = 无他家立直中，1 = 有他家立直中（见上方“他家立直中”）
#   st    0 = 门清，1 = 有副露
#   shb   sh14 的桶：0 = sh14 为 0（打一张就听牌），1 = sh14 为 1，2 = sh14 ≥ 2
# 每个格子 7 列（顺序固定，内核按 格子号×7+偏移 取列）：
#   n        观测数
#   keep     保持：打牌之后的向听数 == sh14（即达到了当时可达到的最小向听数）
#   b1       退一向听：打牌之后的向听数 == sh14 + 1
#   b2       退两向听及以上
#   ns       打非现物：ctx=1 时，本家打出的牌种不是“每一位立直中的他家”的现物（ctx=0 时恒为 0）
#   nse      打非扩展安全牌：ctx=1 时，不是“每一位立直中的他家”的扩展安全牌
#   dealin   该次打牌被荣和（放铳）。抢杠的加杠、暗杠不是打牌，不进这里
DG_FIELDS = ("n", "keep", "b1", "b2", "ns", "nse", "dealin")
_CTX_TXT = ("无他家立直", "有他家立直")
_ST_TXT = ("门清", "有副露")
_SHB_TXT = ("sh14=0", "sh14=1", "sh14>=2")
_DG_DESC = {
    "n": "非立直中的打牌数", "keep": "打牌后向听数 == sh14 的次数", "b1": "打牌后向听数 == sh14+1 的次数",
    "b2": "打牌后向听数 >= sh14+2 的次数", "ns": "打出的牌不是每一位立直家的现物的次数（仅有他家立直时）",
    "nse": "打出的牌不是每一位立直家的扩展安全牌的次数（仅有他家立直时）", "dealin": "该次打牌被荣和的次数",
}
for _ctx in range(2):
    for _st in range(2):
        for _b in range(3):
            for _f in DG_FIELDS:
                _add(f"dg_c{_ctx}_{'mo'[_st]}_s{_b}_{_f}", 2 if _ctx == 0 else 5,
                     f"决策格[{_CTX_TXT[_ctx]}，{_ST_TXT[_st]}，{_SHB_TXT[_b]}]：{_DG_DESC[_f]}")
_add("dg_neg", 2, "诊断：打牌后向听数小于 sh14 的次数（按定义应恒为 0）")

# 第 6、9、12 巡的状态（第 T 次打牌之后的 13−3m 枚状态；该小局里本家没有打到第 T 张牌就没有观测）
SH_TURNS = (6, 9, 12)
for _T in SH_TURNS:
    _add(f"sh{_T}_n", 2, f"第 {_T} 巡有观测的小局数（本家在该小局至少打出 {_T} 张牌）")
    _add(f"sh{_T}_sum", 2, f"第 {_T} 巡状态的向听数合计")
    _add(f"sh{_T}_le0", 2, f"第 {_T} 巡状态为听牌（向听数 ≤ 0）的小局数")
    _add(f"sh{_T}_le1", 2, f"第 {_T} 巡状态向听数 ≤ 1 的小局数")
    _add(f"sh{_T}_eff", 2, f"第 {_T} 巡状态的有效进张枚数（全视野口径，听牌时就是听牌枚数）合计", "i4")
    _add(f"sh{_T}_open", 2, f"第 {_T} 巡状态本家有副露的小局数")

# 首达时刻：t_k = 本家在该小局里第一次出现向听数 ≤ k 的 13−3m 枚状态时的巡目（开局状态记 0）。k = 3, 2, 1, 0
#   t{k}_n      有 t_k 的小局数
#   t{k}_sum    t_k 的合计
#   t{k}_sumnx  只在“同一小局里 t_{k−1} 也存在”的小局上合计 t_k（用来算 k → k−1 的平均耗时 =
#               (t{k−1}_sum − t{k}_sumnx) / t{k−1}_n），k = 1, 2, 3 才有；t0 没有
for _k in (3, 2, 1, 0):
    _add(f"t{_k}_n", 2, f"首达向听数 ≤ {_k} 的小局数（含开局状态）")
    _add(f"t{_k}_sum", 2, f"首达向听数 ≤ {_k} 的巡目合计")
    if _k >= 1:
        _add(f"t{_k}_sumnx", 2, f"首达向听数 ≤ {_k} 的巡目合计，只算同一小局里也达到向听数 ≤ {_k - 1} 的小局")

# 第 5 组：他家立直下的局
_add("vsr_kyoku", 5, "有他家立直成立的局数：该局任何时刻出现了他家的 reach_accepted")
_add("vsr_kyoku_nr", 5, "vsr_kyoku 中本家自己整局没有宣言过立直的局数")
_add("houju_vsr", 5, "放铳局数中放铳时有他家（除本家外的任一座位）已立直成立的局数")
_add("houju_vsr_nr", 5, "houju_vsr 中放铳时本家自己没有宣言过立直的局数")

# ================================================================================ 第 3 组：立直判断
# 立直机会（决策点）：摸牌（含岭上牌）之后，同时满足：门清、本家未宣言立直、sh14 == 0（打一张牌就听牌）、
# 本家小局开始时点数 ≥ 1000、活牌山剩余 ≥ 4 枚（本数据里宣言立直时剩余牌山最少为 4，与规则一致）。
# 这个机会在本家随后的打牌事件上结算：该次打牌之前有 reach 事件 = 立直了，否则 = 没立直（默听或拆掉听牌）。
_add("rdec_n", 3, "立直机会数（决策点个数；同一小局可以有多个）")
_add("rdec_do", 3, "立直机会中宣言了立直的次数")
_add("rdec1_n", 3, "第一个立直机会数（每个小局本家的第一个决策点；每局至多一个）")
_add("rdec1_do", 3, "第一个立直机会中宣言了立直的次数")
_add("rdec_c0_n", 3, "立直机会数，其中机会出现时无他家宣言过立直")
_add("rdec_c0_do", 3, "上一项中宣言立直的次数（先制立直的机会）")
_add("rdec_c1_n", 3, "立直机会数，其中机会出现时已有他家宣言立直（追立直的机会）")
_add("rdec_c1_do", 3, "上一项中宣言立直的次数（追立直）")
_add("rch_first", 3, "宣言立直时没有他家宣言过立直的次数（先制立直）")
_add("rch_chase", 3, "宣言立直时已有他家宣言过立直的次数（追立直）。rch_first + rch_chase = riichi_decl")
_add("rch_turn_sum", 3, "立直宣言巡目合计：巡目 = 宣言牌是本家第几张牌")
_add("rch_wait_sum", 3, "宣言牌打出之后的听牌枚数合计（全视野口径：只算活牌山与王牌里的剩余枚数，不含他家手里的牌）", "i4")
_add("rch_wait_self_sum", 3, "宣言牌打出之后的听牌枚数合计（本家视角口径：4 − 自己手里 − 全场已公开的牌，他家手牌当作未知）", "i4")
_add("rch_dora_sum", 3, "宣言牌打出之后手牌与副露里的宝牌枚数（含赤五，不含里宝）合计")
_add("rch_furiten", 3, "宣言立直时已处于振听（河振听或放过和了机会）的次数")
_add("rch_wait_n", 3, "有听牌枚数观测的宣言次数（宣言牌之后向听数为 0 的宣言）")
_add("rdec_miss", 3, "诊断：宣言了立直、但打牌前没有登记立直机会的次数（例如 14 枚手牌已是和了形）；应当很少")

# ================================================================================ 第 4 组：副露判断
_add("call_n", 4, "副露次数：吃、碰、大明杠的总次数")
_add("call_chi", 4, "吃的次数")
_add("call_pon", 4, "碰的次数")
_add("call_dkan", 4, "大明杠的次数")
_add("ankan_n", 4, "暗杠次数")
_add("kakan_n", 4, "加杠次数")
_add("call_first_turn_sum", 4, "每个副露局第一次副露的巡目合计：巡目 = 副露时本家已打出的牌数 + 1")
_add("callcp_n", 4, "吃与碰的次数（向听数变化的分母）")
_add("callcp_adv", 4, "吃碰使向听数前进一步的次数：副露之后（14−3m 枚）向听数 = 副露之前 13−3m 枚状态的向听数 − 1")
_add("callcp_flat", 4, "吃碰之后向听数不变的次数")
_add("callcp_back", 4, "吃碰之后向听数变大的次数")
_add("call_sh0", 4, "副露（含大明杠）之前最近一个 13−3m 枚状态的向听数为 0 的次数")
_add("call_sh1", 4, "同上，向听数为 1 的次数")
_add("call_sh2", 4, "同上，向听数为 2 的次数")
_add("call_sh3p", 4, "同上，向听数 ≥ 3 的次数")
_add("call_vsr", 4, "副露时已有他家立直成立的次数")
_add("call_dora_sum", 4, "副露之后本家手牌与副露里的宝牌枚数合计")

# ================================================================================ 第 6 组：局况
# 五个主要项目：局数、和了、放铳局、立直成立、副露局。每项按 亲家（oya）、南场（s）、当时名次 1..4（r1..r4）分开计。
# 子家 = 总数 − 亲家；东场 = 总数 − 南场。
ITEMS = ("n_kyoku", "agari", "houju", "riichi_ok", "fuuro_kyoku")
_ITEM_TXT = {"n_kyoku": "局数", "agari": "和了次数", "houju": "放铳局数", "riichi_ok": "立直成立次数", "fuuro_kyoku": "副露局数"}
_SUFFIX_OYA = {"n_kyoku": "n_kyoku_oya", "agari": "agari_oya", "houju": "houju_oya", "riichi_ok": "riichi_ok_oya",
               "fuuro_kyoku": "fuuro_oya"}
for _it in ITEMS:
    _add(_SUFFIX_OYA[_it], 6, f"{_ITEM_TXT[_it]}，本家是亲家的小局里")
for _it in ITEMS:
    _add(f"{_it}_s" if _it != "fuuro_kyoku" else "fuuro_s", 6, f"{_ITEM_TXT[_it]}，南场（场风不是东，含西入）的小局里")
for _it in ITEMS:
    for _r in range(1, 5):
        _add(f"{_it}_r{_r}" if _it != "fuuro_kyoku" else f"fuuro_r{_r}", 6,
             f"{_ITEM_TXT[_it]}，该局开始时本家点数名次为 {_r} 的小局里")

# ---------------------------------------------------------------------------------------------------------
NAMES: list[str] = [c[0] for c in _COLS]
GROUP: np.ndarray = np.array([c[1] for c in _COLS], np.int8)
DTYPE: list[str] = [c[2] for c in _COLS]
DESC: list[str] = [c[3] for c in _COLS]
NCOL = len(_COLS)
INDEX = dict(_INDEX)


def col(name: str) -> int:
    return _INDEX[name]


# ---------------------------------------------------------------------------------------------------------
# 给 Numba 用的整数常量：X_<大写列名> = 列号；块的首列另给 X_DG0 等
for _i, _n in enumerate(NAMES):
    globals()["X_" + _n.upper()] = _i
X_DG0 = _INDEX["dg_c0_m_s0_n"]
assert _INDEX["dg_c1_o_s2_dealin"] == X_DG0 + 12 * 7 - 1
X_SH6_N = _INDEX["sh6_n"]
assert _INDEX["sh12_open"] == X_SH6_N + 3 * 6 - 1
X_T3_N = _INDEX["t3_n"]            # 首达块：t3 (3 列)，t2 (3 列)，t1 (3 列)，t0 (2 列)

# 六个主要项目的分列表（供内核 _bump 用）：第 j 个项目 → 亲家列、南场列、名次 1 的列（r1..r4 连续）
ITEM_TOTAL = np.array([_INDEX[i] for i in ITEMS], np.int64)
ITEM_OYA = np.array([_INDEX[_SUFFIX_OYA[i]] for i in ITEMS], np.int64)
ITEM_S = np.array([_INDEX[f"{i}_s" if i != "fuuro_kyoku" else "fuuro_s"] for i in ITEMS], np.int64)
ITEM_R1 = np.array([_INDEX[f"{i}_r1" if i != "fuuro_kyoku" else "fuuro_r1"] for i in ITEMS], np.int64)
for _j in range(len(ITEMS)):
    for _r in range(4):
        assert NAMES[ITEM_R1[_j] + _r].endswith(f"_r{_r + 1}")
X_T_BLOCK = np.array([_INDEX["t3_n"], _INDEX["t2_n"], _INDEX["t1_n"], _INDEX["t0_n"]], np.int64)

COL_DTYPE_NP = {"i2": np.int16, "i4": np.int32}


def describe_rows() -> list[dict]:
    return [dict(col=i, name=NAMES[i], group=int(GROUP[i]), dtype=DTYPE[i], definition=DESC[i]) for i in range(NCOL)]
