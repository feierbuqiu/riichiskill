"""内核与纯 Python 参考实现逐位对照；MT19937 官方参考向量；SHA-512 常数。"""
from __future__ import annotations

import hashlib
import struct

import numpy as np
import pytest

from riichiskill.wall import kernels as K
from riichiskill.wall.api import parse_seed_attr, rebuild_kyoku, rebuild_walls, walls_from_key
from riichiskill.wall.api import SeedError
import wall_ref_impl as R


def test_sha512_constants_match_standard():
    assert int(K.SHA_H0[0]) == 0x6A09E667F3BCC908
    assert int(K.SHA_H0[7]) == 0x5BE0CD19137E2179
    assert int(K.SHA_K[0]) == 0x428A2F98D728AE22
    assert int(K.SHA_K[1]) == 0x7137449123EF65CD
    assert int(K.SHA_K[79]) == 0x6C44198C4A475817


def test_mt19937_reference_vector():
    # mt19937ar.c 自带的测试：init_by_array({0x123, 0x234, 0x345, 0x456}) 的前五个输出
    mt = np.zeros(624, np.uint64)
    pos = np.zeros(1, np.int64)
    key = np.array([0x123, 0x234, 0x345, 0x456], np.uint32)
    K.mt_init_by_array(mt, key, 4)
    pos[0] = 624
    out = np.zeros(1000, np.uint64)
    K.mt_fill(mt, pos, out, 1000)
    assert [int(x) for x in out[:5]] == [1067595299, 955945823, 477289528, 4107218783, 4228976476]


@pytest.mark.parametrize("nkey", [4, 32, 624, 700])
def test_mt_matches_reference(nkey):
    rng = np.random.default_rng(nkey)
    key = rng.integers(0, 2 ** 32, nkey, dtype=np.uint64).astype(np.uint32)
    mt = np.zeros(624, np.uint64)
    pos = np.zeros(1, np.int64)
    K.mt_init_by_array(mt, key, nkey)
    pos[0] = 624
    out = np.zeros(3000, np.uint64)
    K.mt_fill(mt, pos, out, 3000)
    ref = R.MT19937()
    ref.init_by_array([int(x) for x in key])
    assert [int(x) for x in out] == [ref.gen() for _ in range(3000)]


def test_mt_fill_is_streamable():
    key = np.arange(32, dtype=np.uint32)
    mt = np.zeros(624, np.uint64)
    pos = np.zeros(1, np.int64)
    K.mt_init_by_array(mt, key, 32)
    pos[0] = 624
    a = np.zeros(1500, np.uint64)
    K.mt_fill(mt, pos, a[:700], 700)
    tmp = np.zeros(800, np.uint64)
    K.mt_fill(mt, pos, tmp, 800)
    a[700:] = tmp
    mt2 = np.zeros(624, np.uint64)
    pos2 = np.zeros(1, np.int64)
    K.mt_init_by_array(mt2, key, 32)
    pos2[0] = 624
    b = np.zeros(1500, np.uint64)
    K.mt_fill(mt2, pos2, b, 1500)
    assert np.array_equal(a, b)


def test_rnd_from_src_matches_hashlib():
    rng = np.random.default_rng(1)
    sc = K.Scratch()
    for _ in range(20):
        src = rng.integers(0, 2 ** 32, 288, dtype=np.uint64)
        sc.src[:] = src
        K.rnd_from_src(sc.src, sc.rnd, sc.w80, sc.h8)
        exp = []
        for b in range(9):
            exp += struct.unpack("<16I", hashlib.sha512(struct.pack("<32I", *[int(x) for x in src[b * 32:(b + 1) * 32]])).digest())
        assert [int(x) for x in sc.rnd] == exp


def test_shuffle_matches_reference():
    rng = np.random.default_rng(2)
    for _ in range(20):
        rnd = rng.integers(0, 2 ** 32, 144, dtype=np.uint64)
        w = np.zeros(136, np.uint8)
        K.shuffle_wall(rnd, w)
        assert list(w) == R.shuffle([int(x) for x in rnd])
        assert sorted(w) == list(range(136))


@pytest.mark.parametrize("nkey", [32, 624])
def test_walls_match_reference_multi_round(nkey):
    rng = np.random.default_rng(10 + nkey)
    key = rng.integers(0, 2 ** 32, nkey, dtype=np.uint64).astype(np.uint32)
    walls, dice = walls_from_key(key, 7)
    rw, rd = R.walls_ref(key, 7)
    assert [list(map(int, w)) for w in walls] == rw
    assert [tuple(map(int, d)) for d in dice] == rd
    w3, d3 = rebuild_kyoku(0, key, 3)
    assert list(w3) == rw[3] and tuple(d3) == rd[3]


def test_parse_seed_attr_formats():
    import base64
    key = np.arange(624, dtype="<u4")
    attr = "mt19937ar-sha512-n288-base64," + base64.b64encode(key.tobytes()).decode()
    fmt, k = parse_seed_attr(attr)
    assert fmt == 0 and np.array_equal(k, key.astype(np.uint32))
    attr2 = "mt19937ar-sha512-n288," + ",".join("%08X" % x for x in range(32))
    fmt2, k2 = parse_seed_attr(attr2)
    assert fmt2 == 1 and list(k2) == list(range(32))
    for bad in ("", "x", "mt19937ar-sha512-n288,AA", "mt19937ar-sha512-n288-base64,AAAA", "other,AAAA"):
        with pytest.raises(SeedError):
            parse_seed_attr(bad)
    w1, d1 = rebuild_walls(attr2, 3)
    w2, d2 = rebuild_walls(fmt2, k2, 3)
    assert np.array_equal(w1, w2) and np.array_equal(d1, d2)
