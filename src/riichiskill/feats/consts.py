"""派生特征（ETL-4 / DATA-4）的编码常数。

存储布局（~/riichiskill/feats/<年份>/）
----------------------------------------
dense.bin        (n_events, 4) uint16，与重放缓存的 events.bin 按事件下标逐行对齐；第 j 行第 s 列是
                 “处理完第 j 个事件之后”座位 s 的一个 16 位字（位布局见下）。
start.bin        (n_kyoku, 4) uint16，每个小局的“开局状态”（配牌入手、开局宝牌指示牌已翻开、第一个事件之前）。
side.bin         (n_side,) uint64，旁表：牌种标记（34 位）和宝牌枚数只在变化处存一条记录。
                 每个小局先有 4 条开局记录（rel = 0，座位 0..3），之后按事件顺序、座位升序排列。
side_index.bin   (n_kyoku + 1,) int64，小局 k 的旁表记录在 side.bin 里的区间 [side_index[k], side_index[k+1])。
kyoku_ev.bin     (n_kyoku + 1,) int64，小局 k 的事件区间 [kyoku_ev[k], kyoku_ev[k+1])（整年下标，与
                 重放缓存 kyoku.parquet 的 ev_lo/ev_hi 相同）。
meta.json        版本、数量、大小、用时、编码说明。

一个 16 位字（dense.bin 与 start.bin 的每个元素）
--------------------------------------------------
位 0–3    SH1     向听数 + 1（0..9 对应 −1..8）；15 表示该小局被跳过（见下）。
位 4–10   EFF     有效进张枚数 = Σ_t 牌种标记[t] × 全视野未见枚数[t]（0..127）。
位 11     ST14    1 表示手牌多一枚（14−3m 枚：摸牌后或鸣牌后、打牌之前）；0 表示 13−3m 枚。
位 12     FUR_RV  听牌（13 枚状态、向听数 0）且自己的舍牌里有听牌面的牌种（河振听，含被鸣走的舍牌）。
位 13     FUR_PS  听牌（13 枚状态、向听数 0）且已放过一次和了机会：同巡振听（到自己下一次舍牌为止），
                  或立直后见逃（到小局结束）。不判役：没有役的形式听牌放过和了牌也记。
位 14     NOWAIT  听牌（13 枚状态、向听数 0）但牌种标记为空。向听数库把“每种牌至多 4 枚”当硬约束（只能靠第 5 枚才和的手牌
                  是一向听，不是听牌），所以向听数 0 的手牌标记不会为空，这一位在当前定义下恒为 0；保留它是让格式
                  不依赖库的这条定义。
位 15     保留，恒为 0。
0xFFFF 表示“该小局数据自相矛盾（缓存的 err 列非零），整小局跳过”。

旁表的一条记录（uint64）
------------------------
位 0–33   MASK    牌种标记：第 t 位是 1 表示 type34 的牌种 t 在标记里。13 枚状态下是有效进张的牌种集合
                  （向听数 0 时就是听牌面）；14 枚状态下沿用最近一次 13 枚状态的标记。
位 34–35  SEAT    座位 0..3（绝对座位，0 是起家）。
位 36–47  REL     0 表示开局状态；j+1 表示“处理完小局内第 j 个事件之后”（j 从 0 数）。
位 48–53  DORA    该座位手牌与副露里的宝牌枚数（含赤五，按当时已翻开的指示牌；不含里宝）。
位 54–63  保留，恒为 0。
"""
from __future__ import annotations

FORMAT_VERSION = 1

# ---------------------------------------------------------------- 16 位字
SH1_SHIFT = 0
SH1_MASK = 0xF
EFF_SHIFT = 4
EFF_MASK = 0x7F
ST14_BIT = 11
FUR_RV_BIT = 12
FUR_PS_BIT = 13
NOWAIT_BIT = 14
INVALID_WORD = 0xFFFF

# ---------------------------------------------------------------- 旁表记录
REC_MASK_BITS = 34
REC_SEAT_SHIFT = 34
REC_REL_SHIFT = 36
REC_REL_BITS = 12
REC_DORA_SHIFT = 48
REC_DORA_BITS = 6
REC_MASK34 = (1 << 34) - 1
REC_REL_MAX = (1 << REC_REL_BITS) - 1
REC_DORA_MAX = (1 << REC_DORA_BITS) - 1

# ---------------------------------------------------------------- 内核状态码
ST_OK = 0
ST_BAD_EVENT = 1        # 事件里的座位或牌越界
ST_BAD_MELD = 2         # 副露行与事件不符，或副露行用完
ST_HAND_COUNT = 3       # 手牌枚数与副露数不符，或某种牌的枚数为负
ST_UNSEEN_NEG = 4       # 未见枚数为负
ST_TOO_LONG = 5         # 小局事件数超过 REC_REL_MAX
ST_DORA_RANGE = 6       # 宝牌枚数超出 6 位
ST_SKIPPED_ERR = 7      # 缓存的 err 列非零，按约定跳过
ST_EFF_RANGE = 8        # 有效进张枚数超出 7 位（0..127）
ST_NAMES = {0: "ok", 1: "bad_event", 2: "bad_meld", 3: "hand_count", 4: "unseen_negative",
            5: "kyoku_too_long", 6: "dora_range", 7: "skipped_cache_err", 8: "eff_range"}

# 统计向量 stats 的下标（内核累计）
SX_MASK_CALC = 0        # 做了多少次有效进张（牌种标记）计算
SX_MASK_REUSE = 1       # 因为手牌与上一次 13 枚状态相同而沿用的次数
SX_SHANTEN_CALC = 2     # 14 枚状态下单独算向听数的次数
SX_RECORDS = 3          # 旁表记录数
SX_KYOKU_OK = 4
SX_KYOKU_BAD = 5        # 因内核校验失败而作废的小局数（不含 err 跳过）
SX_KYOKU_ERRSKIP = 6    # 因缓存 err 列非零而跳过的小局数
SX_EVENTS = 7
SX_PASS_TEMP = 8        # 登记的同巡振听次数
SX_PASS_RIICHI = 9      # 登记的立直后见逃次数
SX_LASTERR = 15         # 最近一次内核校验失败的状态码
SX_LEN = 16
