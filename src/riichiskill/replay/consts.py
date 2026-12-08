"""重放引擎共用的常数：事件编码、错误码、状态数组下标、小局表列号。

所有下标都是模块级整数，Numba 编译时当作常量。
牌的编码一律用 riichiskill.tiles（type37）；没有牌用 NO_TILE。
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- 可处理的年份
# 2025、2026 年的对局是封存的最终盲测数据，本模块在文件名层面就拒绝它们。
MIN_YEAR = 2009
MAX_YEAR = 2024

# ---------------------------------------------------------------- 事件类型（缓存里的 type 列）
EV_TSUMO = 1
EV_DAHAI = 2
EV_CHI = 3
EV_PON = 4
EV_DAIMINKAN = 5
EV_ANKAN = 6
EV_KAKAN = 7
EV_REACH = 8
EV_REACH_ACCEPTED = 9
EV_DORA = 10
EV_HORA = 11
EV_RYUKYOKU = 12

EVENT_NAMES = {
    EV_TSUMO: "tsumo", EV_DAHAI: "dahai", EV_CHI: "chi", EV_PON: "pon",
    EV_DAIMINKAN: "daiminkan", EV_ANKAN: "ankan", EV_KAKAN: "kakan",
    EV_REACH: "reach", EV_REACH_ACCEPTED: "reach_accepted", EV_DORA: "dora",
    EV_HORA: "hora", EV_RYUKYOKU: "ryukyoku",
}

NO_TILE = 255
NO_SEAT = 255

# 事件数组：每个事件 4 字节。
#   type  事件类型
#   seat  行动座位（dora 事件里放开杠者的座位；ryukyoku 为 255）
#   tile  牌（type37）；ankan 放 consumed 的第一枚；hora/ryukyoku 为 255
#   extra dahai: 摸切标志；chi/pon/daiminkan: 被鸣者（target）座位；hora: 放铳者座位（自摸等于自己）；
#         dora: 原 mjai 流里这个 dora 事件与开杠事件之间隔了几个事件（挪位前的距离，上限 255）
EV_DTYPE = np.dtype([("type", "u1"), ("seat", "u1"), ("tile", "u1"), ("extra", "u1")])

# 副露明细数组：每个副露事件（chi/pon/daiminkan/ankan/kakan）一行，行序与事件序一致。
#   kind=事件类型；actor；target（暗杠、加杠取自己）；pai=被鸣的牌（加杠为加上去的牌，暗杠为 255）；
#   c0..c3=手里拿出的牌（chi/pon 两枚，大明杠三枚，暗杠四枚，加杠为原碰的三枚；没有用 255）
MELD_DTYPE = np.dtype([("kind", "u1"), ("actor", "u1"), ("target", "u1"), ("pai", "u1"),
                       ("c0", "u1"), ("c1", "u1"), ("c2", "u1"), ("c3", "u1")])

# ---------------------------------------------------------------- 小局头（int32 一行）列号
KH_BAKAZE = 0      # 0 东 1 南 2 西 3 北
KH_KYOKU = 1       # 局数 1..4
KH_HONBA = 2
KH_KYOTAKU = 3
KH_OYA = 4
KH_SCORE0 = 5      # 5..8 起始点数
KH_DORA = 9        # 开局宝牌指示牌 type37
KH_TEHAI0 = 10     # 10..61 四家配牌，每家 13 枚（type37），先座位 0
KH_EV_LO = 62      # 事件区间 [lo, hi)，在同一批输出数组里的下标；缓存里换成全年下标
KH_EV_HI = 63
KH_MELD_LO = 64
KH_MELD_HI = 65
KH_NHORA = 66
KH_H1 = 67         # 第一个 hora：12 列
KH_H2 = 79         # 第二个 hora：12 列
H_ACTOR = 0
H_TARGET = 1
H_DELTA = 2        # 2..5
H_NURA = 6
H_URA = 7          # 7..11
KH_RY_DELTA0 = 91  # 91..94 ryukyoku 的点数变动
KH_NRYUKYOKU = 95
KH_RESULT = 96     # 结果种类（引擎写）
KH_DSUM0 = 97      # 97..100 小局内点数变动合计（hora/ryukyoku 记录之和，不含立直成立时扣的 1000）
KH_SEND0 = 101     # 101..104 小局结束点数（起始 − 1000×立直成立 + 点数变动合计）
KH_NKAN = 105
KH_NREACH = 106    # 立直成立人数
KH_KYOTAKU_END = 107
KH_FLAGS = 108     # 位：1 枪杠 2 岭上开花 4 海底 8 地和等预留 16 解析有误
KH_NEV = 109       # 该小局事件数
KH_ERR = 110       # 该小局的第一个错误码（0 无）
KH_ERR_EV = 111    # 错误发生的事件下标（相对该小局第一个事件）
KH_PARSE_FLAGS = 112  # 解析时发现的异常位：1 杠宝牌指示牌挪位 2 有未配对的杠
KH_ABORT_PEND = 113   # 中途流局时“已宣言立直但没有 reach_accepted”的座位：位 0–3 这些座位；
                      # 位 4–7 其中下一小局起始点数显示已付 1000 点的座位；位 8 表示下一小局存在（结果已知）
NKH = 114

# 结果种类
RES_NONE = 0
RES_RON = 1
RES_TSUMO = 2
RES_DOUBLE_RON = 3
RES_EXHAUSTIVE = 4     # 荒牌平局
RES_KYUUSHU = 5        # 九种九牌
RES_SUUFON = 6         # 四风连打
RES_SUUCHA = 7         # 四家立直
RES_SUUKAIKAN = 8      # 四杠散了
RES_SANCHAHOU = 9      # 三家和（无 hora 事件的中途流局，且不属于以上各类）
RES_NAGASHI = 10       # 流局满贯
RES_NAMES = ["none", "ron", "tsumo", "double_ron", "exhaustive", "kyuushu", "suufon", "suucha",
             "suukaikan", "sanchahou_or_other", "nagashi"]

# ---------------------------------------------------------------- 随机节点类别
NK_OPEN_DORA = 0       # 开局宝牌指示牌
NK_DRAW = 1            # 普通摸牌
NK_RINSHAN = 2         # 岭上牌
NK_KAN_DORA = 3        # 杠宝牌指示牌
NK_URA = 4             # 里宝牌指示牌（一枚一个节点，按顺序不放回）
N_NK = 5
NK_NAMES = ["open_dora", "draw", "rinshan", "kan_dora", "ura_dora"]

# 节点表（sink）的列：前 10 列是元数据，之后 37 列是 n[c]
ND_KIND = 0
ND_SEAT = 1
ND_TILE = 2
ND_TOTAL = 3
ND_TURN = 4
ND_PSTATE = 5
ND_NREACH = 6
ND_EV = 7          # 事件下标（该小局内；开局指示牌记 -1）
ND_SUB = 8         # 里宝的第几枚（其余为 0）
ND_KYOKU = 9       # 小局在对局里的序号
ND_N0 = 10
ND_COLS = ND_N0 + 37

# 校准格子：类别 5 × 巡目段 5 × 摸牌者状态 3 × 他家立直数 3
N_SEG = 5
N_PST = 3
N_NRC = 3
N_CELL = N_NK * N_SEG * N_PST * N_NRC
PST_NAMES = ["closed", "riichi", "open"]

# ---------------------------------------------------------------- 错误码
ERR_NONE = 0
# 解析层
ERR_PARSE_SYNTAX = 1
ERR_PARSE_OVERFLOW = 2
ERR_PARSE_STRUCT = 3
ERR_DORA_EXTRA = 4
ERR_URA_MISMATCH = 5
ERR_NO_RESULT = 6
ERR_TOO_MANY_HORA = 7
ERR_NO_END_GAME = 8
# 引擎层
ERR_CONSERVE_TILE = 10
ERR_CONSERVE_WALL = 11
ERR_DISCARD_NOT_IN_HAND = 12
ERR_DRAW_UNSEEN_ZERO = 13
ERR_DRAW_WALL_EMPTY = 14
ERR_HAND_SIZE = 15
ERR_CALL_TARGET = 16
ERR_CALL_CONSUMED = 17
ERR_CALL_SHAPE = 18
ERR_KAKAN_NO_PON = 19
ERR_ANKAN_SHAPE = 20
ERR_ORDER = 21
ERR_REACH_STATE = 22
ERR_TSUMOGIRI = 23
ERR_DORA_UNSEEN = 24
ERR_NDORA_OVER = 25
ERR_HORA_STATE = 26
ERR_URA_COUNT = 27
ERR_SCORE_CHAIN = 28
ERR_KYOTAKU_CHAIN = 29
ERR_KYOKU_HEADER = 30
ERR_RIVER_OVERFLOW = 31
ERR_RESULT_CONTEXT = 32
ERR_MELD_ROW = 33
ERR_BAD_TILE = 34
ERR_AFTER_RESULT = 35
ERR_DORA_ORDER = 36
N_ERR = 40
ERR_NAMES = {
    0: "ok", 1: "parse_syntax", 2: "parse_overflow", 3: "parse_struct", 4: "dora_extra",
    5: "ura_mismatch", 6: "no_result", 7: "too_many_hora", 8: "no_end_game",
    10: "conserve_tile", 11: "conserve_wall", 12: "discard_not_in_hand", 13: "draw_unseen_zero",
    14: "draw_wall_empty", 15: "hand_size", 16: "call_target", 17: "call_consumed", 18: "call_shape",
    19: "kakan_no_pon", 20: "ankan_shape", 21: "order", 22: "reach_state", 23: "tsumogiri",
    24: "dora_unseen", 25: "ndora_over", 26: "hora_state", 27: "ura_count", 28: "score_chain",
    29: "kyotaku_chain", 30: "kyoku_header", 31: "river_overflow", 32: "result_context",
    33: "meld_row", 34: "bad_tile", 35: "after_result", 36: "dora_order",
}

# ---------------------------------------------------------------- 引擎状态数组
# Z[行, 37]：逐牌种的枚数
Z_HAND = 0       # 0..3 四家手牌
Z_MELD = 4       # 4..7 四家副露里的牌
Z_RIVER = 8      # 8..11 四家牌河里没有被鸣走的牌
Z_IND = 12       # 已翻开的宝牌指示牌
Z_N = 13         # 未见牌计数 n[37]
Z_TOT = 14       # 每种牌的总枚数
Z_ROWS = 15

# S[...]：标量
S_WALL = 0               # 活牌山剩余摸牌数（起始 70；每次普通摸牌减 1；每次杠再减 1）
S_NDORA = 1              # 已翻宝牌指示牌数
S_NKAN = 2
S_PENDING = 3            # 1 表示刚开杠、岭上牌还没摸
S_KANSEAT = 4            # 最近一次开杠的座位
S_PHASE = 5              # 见 PH_*
S_CUR = 6                # 轮到打牌的座位（PH_ACT 时）
S_EXPECT = 7             # PH_DRAW 时应当摸牌的座位
S_LASTD_SEAT = 8         # 最近一张可被鸣的舍牌：座位（-1 表示已无）
S_LASTD_TILE = 9
S_LASTD_IDX = 10         # 牌河里的位置
S_NREACHACC = 11         # 本局已成立的立直数
S_ANYCALL = 12           # 本局是否出现过任何鸣牌（含暗杠）
S_TOTDISC = 13           # 本局总舍牌数
S_KYOTAKU = 14
S_NHORA = 15             # 已处理的 hora 事件数
S_URA_DONE = 16
S_RESULT = 17
S_LASTKAN_TYPE = 18      # 最近一次杠的事件类型
S_LASTEV_TYPE = 19       # 上一个事件类型
S_FLAGS = 20
S_RINDRAW = 21           # 最近一次摸牌是否岭上牌
S_URA_REF = 22           # 保留
S_RIICHIWIN = 23         # 本局有立直成立的和了者
S_SCORE = 24             # 24..27
S_REACH = 28             # 28..31  0 未立直 1 已宣言 2 已成立
S_IPPATSU = 32           # 32..35
S_DOUBLE = 36            # 36..39
S_NDISC = 40             # 40..43
S_NMELD = 44             # 44..47 副露数（杠算一个）
S_NOPEN = 48             # 48..51 非暗杠的副露数
S_DRAWN = 52             # 52..55 最近摸到的牌（-1 无）
S_RLEN = 56              # 56..59 牌河长度
S_REACHACC = 60          # 60..63 本局是否成立立直
S_LEN = 64

PH_DRAW = 0              # 等待某人摸牌（或被鸣）
PH_ACT = 1               # 摸牌者（或鸣牌者）该打牌
PH_RINSHAN = 2           # 刚开杠，等待岭上牌
PH_END = 3               # 已经出了结果

RIV_MAX = 48             # 单家牌河容量
RIV_COLS = 3             # 牌、摸切、被鸣
MEL_MAX = 4
MEL_COLS = 6             # kind, from, t0..t3

# 快照（测试用）：Z 前 14 行 + S + 牌河压缩 + 副露
SNAP_RIV = RIV_MAX
SNAP_LEN = (Z_ROWS - 1) * 37 + S_LEN + 4 * SNAP_RIV + 4 * MEL_MAX * MEL_COLS

# 配置数组 cfg 的下标
CFG_CHECK = 0      # 0 无 1 标量等式 2 逐牌种全核对
CFG_ACC = 1        # 1 累计校准量
CFG_SINK = 2       # 1 收集节点表
CFG_STOP = 3       # >=0：处理到该事件（不含）为止
CFG_PEEK = 4       # 1：在 stop 处的事件若是随机节点，输出节点记录（牌值被屏蔽）
CFG_TRACE = 5      # 1：每个事件后写快照
CFG_SINK_N = 6     # 当前已收集的节点数
CFG_SINK_CAP = 7
CFG_KYOKU = 8     # 当前小局在对局里的序号（replay_game 写入）
CFG_LEN = 9

assert Z_ROWS == 15
