"""玩具牌局的策略。

策略 = 信息集 → 动作分布。这里每个信息集恰有 2 个动作，策略就是「动作 1」的概率 p1：
    摸牌后的打牌决定：动作 0 = 打单牌（留对子），动作 1 = 打对子里的一枚（留两张不同的牌）；
    荣和决定：动作 0 = 不和，动作 1 = 荣和。
策略只能看到 Feat 里的字段（自己的手牌、牌河、指示牌、座位、决定类型），看不到别人的手牌——
这一点由接口保证：特征全部是从状态键里「自己的手牌字段 + 牌河 + 指示牌」解出来的。
"""
from __future__ import annotations

import numpy as np

from . import rules as RU

_U = np.uint64


def _mix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x + _U(0x9E3779B97F4A7C15)
        x = (x ^ (x >> _U(30))) * _U(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> _U(27))) * _U(0x94D049BB133111EB)
        return x ^ (x >> _U(31))


def hash_uniform(keys, seed: int, salt: int = 0) -> np.ndarray:
    """键（整数数组）→ [0,1) 的确定性伪随机数（只由键、种子、盐决定）。"""
    k = np.ascontiguousarray(keys, dtype=np.int64).view(np.uint64)
    s = np.array([(int(seed) * 1_000_003 + int(salt) * 7_919 + 12_345) & 0x7FFFFFFFFFFFFFFF], np.int64).view(np.uint64)
    with np.errstate(over="ignore"):
        z = _mix(k ^ _mix(s))
        z = _mix(z)
    return (z >> _U(11)).astype(np.float64) * (1.0 / (1 << 53))


class Feat:
    """决策状态键 → 做决定的人看得到的特征（向量化）。"""

    def __init__(self, state_keys):
        k = np.ascontiguousarray(state_keys, dtype=np.int64)
        self.n = len(k)
        self.tag = (k >> RU.TAG_SHIFT) & 7
        self.actor = (k >> RU.ACTOR_SHIFT) & 3
        self.nd = (k >> RU.ND_SHIFT) & 15
        self.ind = ((k >> RU.IND_SHIFT) & 7) - 1
        hands = np.stack([(k >> (6 * s)) & 63 for s in range(3)], 1)
        own = hands[np.arange(self.n), self.actor]
        self.own = np.stack([(own >> (2 * c)) & 3 for c in range(3)], 1)
        self.disc = np.stack([np.where(self.nd > i, (k >> (RU.DISC_SHIFT + 2 * i)) & 3, -1) for i in range(8)], 1)
        self.is_ron = self.tag == RU.TAG_RON
        ar = np.arange(self.n)
        self.last = np.where(self.nd > 0, self.disc[ar, np.maximum(self.nd - 1, 0)], -1)
        has2 = (self.own == 2).any(1)
        has1 = (self.own == 1).any(1)
        self.pair = np.where(has2, (self.own == 2).argmax(1), -1)
        self.single = np.where(has1, (self.own == 1).argmax(1), -1)
        # 荣和决定：自己手牌 + 最后一枚牌河牌 的和了点数
        c = self.own.copy()
        ok = self.is_ron & (self.last >= 0)
        c[ok, self.last[ok]] += 1
        w = np.zeros(self.n)
        trip = (c == 3).any(1)
        w[trip] = np.array(RU.BASE_TRIPLET)[(c[trip] == 3).argmax(1)]
        strt = (c == 1).all(1)
        w[strt] = RU.BASE_STRAIGHT
        dk = (self.ind + 1) % 3
        bonus = np.where(self.ind >= 0, RU.DORA_BONUS * c[ar, dk], 0.0)
        self.win_value = np.where(self.is_ron & (trip | strt), w + bonus, 0.0)
        # 自己眼里每个牌种还没见到的枚数（自己的手牌、牌河、指示牌之外）
        seen = self.own.copy()
        for i in range(8):
            for kind in range(3):
                seen[:, kind] += (self.disc[:, i] == kind)
        for kind in range(3):
            seen[:, kind] += (self.ind == kind)
        self.unseen = 4 - seen
        # 信息集键：只含自己看得到的内容
        ownf = own
        d16 = np.zeros(self.n, np.int64)
        for i in range(8):
            d16 |= np.where(self.nd > i, self.disc[:, i], 0).astype(np.int64) << (2 * i)
        self.info = (ownf | (d16 << 6) | ((self.ind + 1) << 22) | (self.nd << 25)
                     | (self.actor << 29) | (self.is_ron.astype(np.int64) << 31)).astype(np.int64)

    def take(self, mask) -> "Feat":
        f = object.__new__(Feat)
        for name, val in self.__dict__.items():
            f.__dict__[name] = val[mask] if isinstance(val, np.ndarray) else val
        f.n = int(np.count_nonzero(mask))
        return f


class Policy:
    name = "policy"

    def p1(self, F: Feat) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class RandomPolicy(Policy):
    """每个信息集独立的随机动作概率：p1 = 0.02 + 0.96·U，U 是由（种子、信息集键）定的伪随机数。"""

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.name = f"随机({seed})"

    def p1(self, F):
        return 0.02 + 0.96 * hash_uniform(F.info, self.seed)


class ConstPolicy(Policy):
    def __init__(self, p_discard: float, p_ron: float, name: str = ""):
        self.pd, self.pr = float(p_discard), float(p_ron)
        self.name = name or f"常数({p_discard},{p_ron})"

    def p1(self, F):
        return np.where(F.is_ron, self.pr, self.pd)


class GreedyWait(Policy):
    """确定性：留下「自己眼里剩得多」的听牌面；荣和决定一律荣和。"""
    name = "贪等待"

    def p1(self, F):
        third = np.where((F.pair >= 0) & (F.single >= 0), 3 - F.pair - F.single, 0)
        ar = np.arange(F.n)
        keep_pair_wait = F.unseen[ar, np.maximum(F.pair, 0)]
        break_pair_wait = F.unseen[ar, third]
        disc = (break_pair_wait > keep_pair_wait).astype(float)
        return np.where(F.is_ron, 1.0, disc)


class Weird(Policy):
    """刻意怪的策略：依赖牌河长度的奇偶、最后一枚牌河牌、指示牌、和了点数等。"""

    KINDS = ("contrarian", "copycat", "dora_chaser", "dora_hater", "stubborn_decliner")

    def __init__(self, kind: str):
        if kind not in self.KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.name = f"怪({kind})"

    def p1(self, F):
        k = self.kind
        if k == "contrarian":      # 牌河枚数为偶数时拆对子，奇数时荣和
            d = (F.nd % 2 == 0).astype(float)
            r = (F.nd % 2 == 1).astype(float)
        elif k == "copycat":       # 想打出和上一枚牌河牌相同的牌
            d = np.where(F.last == F.single, 0.0, np.where(F.last == F.pair, 1.0, 0.5))
            r = np.full(F.n, 0.5)
        elif k in ("dora_chaser", "dora_hater"):
            dk = np.where(F.ind >= 0, (F.ind + 1) % 3, -9)
            sign = 1.0 if k == "dora_chaser" else -1.0
            # 追宝牌：单牌是宝牌种就拆对子留单牌，对子是宝牌种就留对子
            d = np.where(F.single == dk, 0.5 + 0.5 * sign, np.where(F.pair == dk, 0.5 - 0.5 * sign, 0.5))
            r = np.where(F.ind >= 0, 0.5 + 0.5 * sign, 0.5)
        else:                      # 点数 ≥ 6 的荣和一律不和；座位不同打牌倾向不同
            d = np.where(F.actor == 0, 0.3, 0.7)
            r = np.where(F.win_value >= 6.0, 0.0, 1.0)
        return np.where(F.is_ron, r, d)


class Profile:
    """每个座位一个策略。"""

    def __init__(self, policies):
        self.policies = list(policies)

    @property
    def name(self) -> str:
        return " | ".join(p.name for p in self.policies)

    def p1_states(self, en) -> np.ndarray:
        """每个唯一决策状态下「动作 1」的概率，末尾多一个哑状态（概率 1，补位用）。"""
        F = getattr(en, "_feat", None)
        if F is None:
            F = Feat(en.dstate_keys)
            en._feat = F
        out = np.ones(en.NS + 1)
        for s, pol in enumerate(self.policies):
            m = F.actor == s
            if m.any():
                out[:en.NS][m] = pol.p1(F.take(m))
        if np.any(out < 0) or np.any(out > 1):
            raise ValueError("策略概率越界")
        return out


def leaf_weights(en, profile: Profile, p1_states: np.ndarray | None = None) -> np.ndarray:
    """每个叶子的概率 = (1/34650) × Π 路径上各决策节点的动作概率。"""
    if p1_states is None:
        p1_states = profile.p1_states(en)
    p = p1_states[en.dstate_id]
    pa = np.where(en.dact == 1, p, 1.0 - p)
    return en.prior * pa.prod(axis=1)


def random_profile(n: int, seed: int) -> Profile:
    rng = np.random.default_rng(seed)
    return Profile([RandomPolicy(int(rng.integers(1, 2**31))) for _ in range(n)])


def named_profiles(n: int) -> list[Profile]:
    """确定性与刻意怪的策略组合（座位 0 与其余座位用不同的策略）。"""
    keep = ConstPolicy(0.0, 1.0, "留对子且必荣")
    brk = ConstPolicy(1.0, 0.0, "拆对子且不荣")
    never = ConstPolicy(0.0, 0.0, "留对子且不荣")
    gw = GreedyWait()
    ws = [Weird(k) for k in Weird.KINDS]
    combos = [(keep, brk), (gw, gw), (brk, keep), (gw, never), (ws[0], gw), (ws[1], ws[4]), (ws[2], ws[3]),
              (ws[3], ws[2]), (ws[4], keep)]
    out = []
    for a, b in combos:
        pols = [a] + [b if i % 2 == 0 else a for i in range(n - 1)]
        out.append(Profile(pols))
    return out
