"""牌山重建的 Python 接口。

    from riichiskill.wall import parse_seed_attr, rebuild_walls, rebuild_kyoku, LAYOUTS
    fmt, key = parse_seed_attr('mt19937ar-sha512-n288-base64,3xRE...')     # SHUFFLE 标签 seed 属性的原文
    walls, dice = rebuild_walls(fmt, key, n_kyoku)                         # (n,136) uint8 与 (n,2) uint8
    wall, dice = rebuild_kyoku(fmt, key, k)                                # 只要第 k 局（0 起）
    view = kyoku_view(wall, oya, fmt)                                      # 配牌、摸牌序、指示牌、岭上牌各取出来

局序 k 指这个对局里第 k 个 INIT 标签（0 起），连庄与流局后的重新发牌也各占一个序号。
"""
from __future__ import annotations

import base64
import binascii

import numpy as np

from . import kernels as K
from .layout import DEAL_POS, FMT_B64, FMT_HEX32, LAYOUTS, LIVE_FIRST

KIND_B64 = "mt19937ar-sha512-n288-base64"
KIND_HEX32 = "mt19937ar-sha512-n288"

_SCRATCH: K.Scratch | None = None


class SeedError(ValueError):
    pass


def parse_seed_attr(attr: str) -> tuple[int, np.ndarray]:
    """SHUFFLE 标签 seed 属性的原文 → (格式代码, MT19937 的 init_by_array 密钥，uint32 数组)。"""
    kind, sep, rest = attr.partition(",")
    if not sep:
        raise SeedError("seed 属性里没有逗号")
    if kind == KIND_B64:
        try:
            raw = base64.b64decode(rest, validate=True)
        except (binascii.Error, ValueError) as e:
            raise SeedError(f"base64 解码失败：{e}") from None
        if len(raw) != 624 * 4:
            raise SeedError(f"base64 种子长度 {len(raw)} 字节，应为 2496")
        return FMT_B64, np.frombuffer(raw, dtype="<u4").astype(np.uint32)
    if kind == KIND_HEX32:
        parts = rest.split(",")
        if len(parts) != 32:
            raise SeedError(f"十六进制种子有 {len(parts)} 个字，应为 32")
        try:
            words = [int(x, 16) for x in parts]
        except ValueError:
            raise SeedError("十六进制种子里有非十六进制字符") from None
        if any(w < 0 or w >= 1 << 32 for w in words):
            raise SeedError("十六进制种子的字超过 32 位")
        return FMT_HEX32, np.array(words, np.uint32)
    raise SeedError(f"未知的种子格式 {kind!r}")


def _scratch(sc: K.Scratch | None) -> K.Scratch:
    global _SCRATCH
    if sc is not None:
        return sc
    if _SCRATCH is None:
        _SCRATCH = K.Scratch()
    return _SCRATCH


def walls_from_key(key: np.ndarray, n_kyoku: int, scratch: K.Scratch | None = None) -> tuple[np.ndarray, np.ndarray]:
    """用密钥数组（624 或 32 个 uint32）重建前 n_kyoku 局。返回 walls (n,136) uint8、dice (n,2) uint8。"""
    sc = _scratch(scratch)
    key = np.ascontiguousarray(key, dtype=np.uint32)
    walls = np.zeros((n_kyoku, 136), np.uint8)
    dice = np.zeros((n_kyoku, 2), np.uint8)
    if n_kyoku > 0:
        K.rebuild_walls_kernel(key, key.shape[0], n_kyoku, walls, dice, sc.mt, sc.pos, sc.src, sc.rnd, sc.w80, sc.h8)
    return walls, dice


def rebuild_walls(fmt_or_attr, key=None, n_kyoku: int | None = None, scratch: K.Scratch | None = None):
    """两种调用方式：rebuild_walls(seed_attr_text, n_kyoku) 或 rebuild_walls(fmt, key, n_kyoku)。
    返回 (walls, dice)；格式代码只影响王牌位置的解释，不影响牌山本身。"""
    if isinstance(fmt_or_attr, str):
        n = key if n_kyoku is None else n_kyoku
        _fmt, k = parse_seed_attr(fmt_or_attr)
        return walls_from_key(k, int(n), scratch)
    return walls_from_key(key, int(n_kyoku), scratch)


def rebuild_kyoku(fmt_or_attr, key=None, k: int | None = None, scratch: K.Scratch | None = None):
    """只取第 k 局（0 起）。返回 (wall (136,) uint8, dice (2,) uint8)。需要从头生成 k+1 局的随机数。"""
    if isinstance(fmt_or_attr, str):
        kk = key if k is None else k
        _fmt, kv = parse_seed_attr(fmt_or_attr)
        w, d = walls_from_key(kv, int(kk) + 1, scratch)
    else:
        w, d = walls_from_key(key, int(k) + 1, scratch)
    return w[-1].copy(), d[-1].copy()


def kyoku_view(wall: np.ndarray, oya: int, fmt: int) -> dict:
    """把一副 136 枚的牌山按用途拆开。
    hands[座位] 是 13 枚配牌（顺序同牌谱 INIT 的 hai 属性）；draws 是第 0..69 次普通摸牌；
    rinshan 是 4 枚岭上牌（按被摸的先后）；dora / ura 是 5 枚宝牌 / 里宝指示牌（按翻开的先后）。"""
    lay = LAYOUTS[fmt]
    wall = np.asarray(wall)
    hands = np.stack([wall[DEAL_POS[(s - oya) % 4]] for s in range(4)])
    draws = wall[LIVE_FIRST - np.arange(70)]
    return dict(hands=hands, draws=draws, rinshan=wall[list(lay.rinshan)], dora=wall[list(lay.dora)],
                ura=wall[list(lay.ura)])
