"""玩具牌局的规则与状态键（任务 CORE-4）。

牌：一副 12 枚，3 个牌种（0、1、2）各 4 枚。全部洗牌结果 = 12!/(4!4!4!) = 34,650 种牌种序列，等概率。

流程（n = 2 或 3 名玩家；座位 0 先摸牌）
  1. 配牌：座位 s 拿洗牌序列的第 2s、2s+1 枚，各 2 枚手牌。
  2. 可选（dora=True）：翻指示牌 = 洗牌序列的第 2n 枚，公开；宝牌种 = 指示牌种 + 1（模 3）。
  3. 轮流摸一枚、打一枚，共 K 次摸牌（第 k 次由座位 k mod n 摸，摸的是洗牌序列里的下一枚）。
     摸牌后手里 3 枚：三枚相同（刻子）或三种各一枚（顺子）即自摸和了；
     否则必是「一对加一张单牌」（X X Y），打牌者二选一：
         动作 0：打出单牌 Y（留下对子，等 X）；动作 1：打出对子中的一枚 X（留下 X Y，等第三种）。
  4. 打牌后，其余玩家从下家起依次决定是否荣和（手里 2 枚加这枚牌构成刻子或顺子才可荣和；
     动作 0：不和，动作 1：荣和）。第一个选择荣和的玩家和了，后面的人不再决定。
  5. K 次摸牌后无人和了：流局，每人 0 分。

点数 W：刻子 4 / 6 / 8（牌种 0 / 1 / 2），顺子 2；dora=True 时和牌里每枚宝牌种再加 2。
  荣和：和了者 +W，放铳者 −W，其余 0。自摸：和了者 +W，其余每人 −W/(n−1)。流局全 0。
  （全局零和。）

信息结构：玩家看得到自己的手牌、全部牌河（含顺序）、指示牌；看不到别人的手牌和牌山顺序。
信息集 = 做决定的座位 + 自己的手牌（摸牌后 3 枚；荣和决定时 2 枚）+ 牌河序列 + 指示牌。
策略 = 信息集 → 动作分布的映射（这里每个信息集恰有 2 个动作，策略即「动作 1」的概率）。

随机节点：配牌（既定的几副手牌分给各座位的方式，各种分法等概率）、翻指示牌、每一次摸牌。
决策节点：摸牌后打哪一枚（2 个动作）、是否荣和（2 个动作）。

状态键（64 位整数）：
  位 0–17   各座位的手牌，每座位 6 位 = 三个牌种各 2 位计数（座位 s 在位 6s 起）
  位 18–33  牌河，第 i 枚的牌种占位 18+2i（i < 8）
  位 34–36  指示牌：0 = 无，1+牌种
  位 37–40  已打出的枚数 nd
  位 41–42  做决定（或摸牌）的座位
  位 43–45  标签：TAG_*
配牌节点的键里，位 0–17 是把各座位手牌字段从小到大排序后的结果（只剩「一组手牌」的信息，不含座位）。
"""
from __future__ import annotations

import itertools

import numpy as np

N_KINDS = 3
TOTAL_SHUFFLES = 34650                       # 12! / (4!)^3
BASE_TRIPLET = (4.0, 6.0, 8.0)               # 刻子点数，按牌种
BASE_STRAIGHT = 2.0                          # 顺子点数
DORA_BONUS = 2.0                             # 和牌里每枚宝牌种加的点数

TAG_DRAW, TAG_DISC, TAG_RON, TAG_IND, TAG_DEAL = 1, 2, 3, 4, 5
HAND_SHIFT, HAND_BITS = 0, 6
DISC_SHIFT = 18
IND_SHIFT = 34
ND_SHIFT = 37
ACTOR_SHIFT = 41
TAG_SHIFT = 43

PERMS = {n: list(itertools.permutations(range(n))) for n in (2, 3)}


def default_draws(n: int, dora: bool) -> int:
    """摸牌次数 K：不翻指示牌时 6；翻指示牌时 2 人 6、3 人 5（12 枚牌刚好用完）。"""
    return 5 if (dora and n == 3) else 6


def hand_field(counts) -> int:
    return int(counts[0]) | (int(counts[1]) << 2) | (int(counts[2]) << 4)


def hand_value(counts, ind: int = -1) -> float | None:
    """3 枚牌（用牌种计数表示）的和了点数；不是和牌形返回 None。ind = 指示牌种（−1：没有）。"""
    c = list(counts)
    if sum(c) != 3:
        raise ValueError("需要 3 枚牌")
    if max(c) == 3:
        w = BASE_TRIPLET[c.index(3)]
    elif c == [1, 1, 1]:
        w = BASE_STRAIGHT
    else:
        return None
    if ind >= 0:
        w += DORA_BONUS * c[(ind + 1) % 3]
    return w


def state_key(tag: int, hands, disc, ind: int, actor: int) -> int:
    """状态键（Python 版，与 engine.py 里的 Numba 版逐位一致）。
    hands：每座位的 3 个牌种计数；disc：牌河（牌种序列）；ind：指示牌种或 −1。"""
    k = 0
    for s, h in enumerate(hands):
        k |= hand_field(h) << (HAND_BITS * s)
    d = 0
    for i, t in enumerate(disc):
        d |= int(t) << (2 * i)
    k |= d << DISC_SHIFT
    k |= (int(ind) + 1) << IND_SHIFT
    k |= len(disc) << ND_SHIFT
    k |= int(actor) << ACTOR_SHIFT
    k |= int(tag) << TAG_SHIFT
    return k


def deal_key(hands) -> tuple[int, int]:
    """配牌节点的（前状态键，结果编码）：键里是排序后的手牌字段，结果是按座位排列的手牌字段。"""
    f = [hand_field(h) for h in hands]
    g = sorted(f)
    k = TAG_DEAL << TAG_SHIFT
    arr = 0
    for s in range(len(f)):
        k |= g[s] << (HAND_BITS * s)
        arr |= f[s] << (HAND_BITS * s)
    return k, arr


def decode_state(key: int) -> dict:
    key = int(key)
    hands = [(key >> (HAND_BITS * s)) & 63 for s in range(3)]
    nd = (key >> ND_SHIFT) & 15
    disc = [(key >> (DISC_SHIFT + 2 * i)) & 3 for i in range(nd)]
    return dict(
        tag=(key >> TAG_SHIFT) & 7, actor=(key >> ACTOR_SHIFT) & 3, nd=nd, disc=disc,
        ind=((key >> IND_SHIFT) & 7) - 1,
        hands=[[h & 3, (h >> 2) & 3, (h >> 4) & 3] for h in hands])


def all_shuffles() -> np.ndarray:
    """全部 34,650 种洗牌结果（牌种序列），形状 (34650, 12)。"""
    out = np.empty((TOTAL_SHUFFLES, 12), np.int8)
    idx = 0
    for pa in itertools.combinations(range(12), 4):
        rest = [i for i in range(12) if i not in pa]
        for pb in itertools.combinations(rest, 4):
            row = np.full(12, 2, np.int8)
            row[list(pa)] = 0
            row[list(pb)] = 1
            out[idx] = row
            idx += 1
    assert idx == TOTAL_SHUFFLES
    return out
