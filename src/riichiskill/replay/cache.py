"""重放缓存（ETL-2）的写入与读取。

目录 ~/riichiskill/replay/<年份>/：
  events.bin       事件数组，每个事件 4 字节（type, seat, tile, extra，见 consts.EV_DTYPE），整年连续，可 memmap
  melds.bin        副露明细数组，每个副露 8 字节（consts.MELD_DTYPE），整年连续，可 memmap
  kyoku.parquet    小局表：一行一个小局，前两列是对局编号 game_id 与小局在对局内的序号 kyoku_idx，
                   其余列见 KYOKU_SPECS（无损保存引擎要用的全部小局头：场风、局数、本场、供托、亲、四家起始点数、
                   开局宝牌指示牌、四家配牌、事件与副露的整年行区间、和了详情与里宝指示牌、流局点数、结果种类、
                   各家点数变动合计与小局结束点数、杠数、立直成立数、标志位、错误码等）
  games.parquet    对局表：一行一个对局，含对局编号、所属小局行区间、事件与副露的整年行区间、赤宝牌标志
  meta.json        格式版本、数量、解析失败的对局编号、有引擎错误的对局编号、大小
年份目录先写成 <年份>.tmp，全部完成后改名；meta.json 存在就表示这个年份已完成（断点续做以年份为单位）。

行区间都是整年全局下标（事件区间指向 events.bin 的行，副露区间指向 melds.bin 的行，小局区间指向 kyoku.parquet 的行）。
读出一个对局时，事件与副露的下标换成对局内的（从 0 开始），得到 api.GameArrays，可以直接交给 api.replay_arrays。
玩家名字不进缓存（解析器跳过）。
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import consts as C
from .api import GameArrays
from .batch import GS_AKA, GS_E_HI, GS_E_LO, GS_K_HI, GS_K_LO, GS_KFIRST, GS_M_HI, GS_M_LO, GS_STATUS
from .consts import MAX_YEAR, MIN_YEAR

CACHE_ROOT = os.path.expanduser("~/riichiskill/replay")
FORMAT_VERSION = 1


class CacheError(RuntimeError):
    pass


def _check_year(year: int) -> None:
    if not (MIN_YEAR <= int(year) <= MAX_YEAR):
        raise CacheError(f"年份 {year} 不在 {MIN_YEAR}–{MAX_YEAR} 之内（2025 及以后是封存数据）")


# (列名, 小局头起始列, 个数, 存储类型)。类型 "bytes" 表示把 个数 个 0..255 的值打包成定长字节串。
def _make_specs():
    s = []

    def one(name, col, typ):
        s.append((name, col, 1, typ))

    one("bakaze", C.KH_BAKAZE, "i1")
    one("kyoku", C.KH_KYOKU, "i1")
    one("honba", C.KH_HONBA, "i2")
    one("kyotaku", C.KH_KYOTAKU, "i2")
    one("oya", C.KH_OYA, "i1")
    for p in range(4):
        one(f"score{p}", C.KH_SCORE0 + p, "i4")
    one("dora_indicator", C.KH_DORA, "u1")
    for p in range(4):
        s.append((f"hand{p}", C.KH_TEHAI0 + 13 * p, 13, "bytes"))
    one("ev_lo", C.KH_EV_LO, "i8")
    one("ev_hi", C.KH_EV_HI, "i8")
    one("meld_lo", C.KH_MELD_LO, "i8")
    one("meld_hi", C.KH_MELD_HI, "i8")
    one("nhora", C.KH_NHORA, "i1")
    for h, base in (("h1", C.KH_H1), ("h2", C.KH_H2)):
        one(f"{h}_actor", base + C.H_ACTOR, "i1")
        one(f"{h}_target", base + C.H_TARGET, "i1")
        for p in range(4):
            one(f"{h}_delta{p}", base + C.H_DELTA + p, "i4")
        one(f"{h}_nura", base + C.H_NURA, "i1")
        s.append((f"{h}_ura", base + C.H_URA, 5, "bytes"))
    for p in range(4):
        one(f"ry_delta{p}", C.KH_RY_DELTA0 + p, "i4")
    one("n_ryukyoku", C.KH_NRYUKYOKU, "i1")
    one("result", C.KH_RESULT, "i1")
    for p in range(4):
        one(f"dsum{p}", C.KH_DSUM0 + p, "i4")
    for p in range(4):
        one(f"send{p}", C.KH_SEND0 + p, "i4")
    one("nkan", C.KH_NKAN, "i1")
    one("nreach", C.KH_NREACH, "i1")
    one("kyotaku_end", C.KH_KYOTAKU_END, "i2")
    one("flags", C.KH_FLAGS, "i2")
    one("n_events", C.KH_NEV, "i4")
    one("err", C.KH_ERR, "i2")
    one("err_ev", C.KH_ERR_EV, "i4")
    one("parse_flags", C.KH_PARSE_FLAGS, "i1")
    one("abort_pend", C.KH_ABORT_PEND, "i2")
    return s


KYOKU_SPECS = _make_specs()
_COVER = np.zeros(C.NKH, np.int64)
for _n, _c, _k, _t in KYOKU_SPECS:
    _COVER[_c:_c + _k] += 1
assert (_COVER == 1).all(), "小局头的每一列必须恰好被缓存列覆盖一次"

_ARROW = {"i1": pa.int8(), "i2": pa.int16(), "i4": pa.int32(), "i8": pa.int64(), "u1": pa.uint8()}
KYOKU_SCHEMA_CORE = pa.schema([(n, pa.binary(k) if t == "bytes" else _ARROW[t]) for n, c, k, t in KYOKU_SPECS])
# 缓存里的小局表在前面再加对局编号和小局在对局内的序号（kh_to_table / table_to_kh 只处理 CORE 部分）
KYOKU_SCHEMA = pa.schema([("game_id", pa.string()), ("kyoku_idx", pa.int16())] + list(KYOKU_SCHEMA_CORE))
GAME_SCHEMA = pa.schema([
    ("game_id", pa.string()), ("kyoku_lo", pa.int64()), ("kyoku_hi", pa.int64()), ("ev_lo", pa.int64()),
    ("ev_hi", pa.int64()), ("meld_lo", pa.int64()), ("meld_hi", pa.int64()), ("aka", pa.int8()),
    ("kyoku_first", pa.int8()), ("status", pa.int16()),
])


def kh_to_table(kh: np.ndarray) -> pa.Table:
    """小局头矩阵（int32，n × NKH）转成 Parquet 表；转换不无损（值超出列类型）时报错。"""
    cols = []
    for name, c, k, t in KYOKU_SPECS:
        if t == "bytes":
            v = kh[:, c:c + k]
            if v.size and (v.min() < 0 or v.max() > 255):
                raise CacheError(f"{name} 的值超出 0..255")
            raw = np.ascontiguousarray(v.astype(np.uint8))
            cols.append(pa.FixedSizeBinaryArray.from_buffers(pa.binary(k), raw.shape[0], [None, pa.py_buffer(raw)]))
        else:
            v = kh[:, c]
            a = v.astype(np.dtype(t))
            if not np.array_equal(a.astype(np.int64), v.astype(np.int64)):
                raise CacheError(f"{name} 的值超出 {t} 的范围")
            cols.append(pa.array(a, _ARROW[t]))
    return pa.Table.from_arrays(cols, schema=KYOKU_SCHEMA_CORE)


def table_to_kh(tbl: pa.Table) -> np.ndarray:
    """kh_to_table 的逆。"""
    n = tbl.num_rows
    kh = np.zeros((n, C.NKH), np.int32)
    for name, c, k, t in KYOKU_SPECS:
        col = tbl.column(name).combine_chunks()
        if t == "bytes":
            buf = np.frombuffer(col.buffers()[1], np.uint8, count=n * k, offset=col.offset * k)
            kh[:, c:c + k] = buf.reshape(n, k)
        else:
            kh[:, c] = col.to_numpy(zero_copy_only=False)
    return kh


class CacheWriter:
    """给 runner.run_year 的 writer 参数用：add_batch 追加一批，close 收尾并改名。"""

    def __init__(self, year: int, root: str | None = None):
        _check_year(year)
        self.year = int(year)
        root = root or CACHE_ROOT
        self.final = os.path.join(root, str(self.year))
        self.tmp = self.final + ".tmp"
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.makedirs(self.tmp)
        self.f_ev = open(os.path.join(self.tmp, "events.bin"), "wb")
        self.f_meld = open(os.path.join(self.tmp, "melds.bin"), "wb")
        self.pw = pq.ParquetWriter(os.path.join(self.tmp, "kyoku.parquet"), KYOKU_SCHEMA, compression="zstd",
                                   compression_level=6)
        self.n_ev = self.n_meld = self.n_kyoku = 0
        self.g = {k: [] for k in ("game_id", "kyoku_lo", "kyoku_hi", "ev_lo", "ev_hi", "meld_lo", "meld_hi", "aka",
                                  "kyoku_first", "status")}
        self.parse_failed: list[str] = []
        self.engine_failed: list[str] = []
        self.n_games_seen = 0
        self.t0 = time.time()
        self.closed = False

    def add_batch(self, info: dict) -> None:
        ws, ids, gstat = info["ws"], info["ids"], info["gstat"]
        ne, nm, nk = int(info["ne"]), int(info["nm"]), int(info["nk"])
        ev_off, meld_off, k_off = self.n_ev, self.n_meld, self.n_kyoku
        self.f_ev.write(np.ascontiguousarray(ws.out_ev[:ne]).tobytes())
        self.f_meld.write(np.ascontiguousarray(ws.out_meld[:nm]).tobytes())
        kh = ws.out_kh[:nk].copy()
        kh64 = kh.astype(np.int64)
        for col, off in ((C.KH_EV_LO, ev_off), (C.KH_EV_HI, ev_off), (C.KH_MELD_LO, meld_off),
                         (C.KH_MELD_HI, meld_off)):
            kh64[:, col] += off
        if kh64[:, [C.KH_EV_LO, C.KH_EV_HI, C.KH_MELD_LO, C.KH_MELD_HI]].max(initial=0) >= 2**31:
            raise CacheError("整年下标超过 int32")
        kh = kh64.astype(np.int32)
        core = kh_to_table(kh)
        gid_list: list[str] = []
        kidx = np.zeros(nk, np.int16)
        for i, gid in enumerate(ids):
            k0, k1 = int(gstat[i, GS_K_LO]), int(gstat[i, GS_K_HI])
            if k1 > k0:
                gid_list.extend([gid] * (k1 - k0))
                kidx[k0:k1] = np.arange(k1 - k0)
        if len(gid_list) != nk:
            raise CacheError("批内小局数与对局的小局区间不符")
        full = pa.Table.from_arrays([pa.array(gid_list, pa.string()), pa.array(kidx, pa.int16())] + core.columns,
                                    schema=KYOKU_SCHEMA)
        self.pw.write_table(full)
        for i, gid in enumerate(ids):
            self.n_games_seen += 1
            st = int(gstat[i, GS_STATUS])
            if gstat[i, GS_K_LO] == gstat[i, GS_K_HI]:       # 解析失败，没有数据
                self.parse_failed.append(gid)
                continue
            if st != 0:
                self.engine_failed.append(gid)
            g = self.g
            g["game_id"].append(gid)
            g["kyoku_lo"].append(int(gstat[i, GS_K_LO]) + k_off)
            g["kyoku_hi"].append(int(gstat[i, GS_K_HI]) + k_off)
            g["ev_lo"].append(int(gstat[i, GS_E_LO]) + ev_off)
            g["ev_hi"].append(int(gstat[i, GS_E_HI]) + ev_off)
            g["meld_lo"].append(int(gstat[i, GS_M_LO]) + meld_off)
            g["meld_hi"].append(int(gstat[i, GS_M_HI]) + meld_off)
            g["aka"].append(int(gstat[i, GS_AKA]))
            g["kyoku_first"].append(int(gstat[i, GS_KFIRST]))
            g["status"].append(st)
        self.n_ev += ne
        self.n_meld += nm
        self.n_kyoku += nk

    def close(self) -> dict:
        if self.closed:
            return {}
        self.closed = True
        self.f_ev.close()
        self.f_meld.close()
        self.pw.close()
        g = self.g
        games = pa.table({
            "game_id": pa.array(g["game_id"], pa.string()),
            "kyoku_lo": pa.array(g["kyoku_lo"], pa.int64()), "kyoku_hi": pa.array(g["kyoku_hi"], pa.int64()),
            "ev_lo": pa.array(g["ev_lo"], pa.int64()), "ev_hi": pa.array(g["ev_hi"], pa.int64()),
            "meld_lo": pa.array(g["meld_lo"], pa.int64()), "meld_hi": pa.array(g["meld_hi"], pa.int64()),
            "aka": pa.array(g["aka"], pa.int8()), "kyoku_first": pa.array(g["kyoku_first"], pa.int8()),
            "status": pa.array(g["status"], pa.int16()),
        }, schema=GAME_SCHEMA)
        pq.write_table(games, os.path.join(self.tmp, "games.parquet"), compression="zstd", compression_level=6)
        sizes = {n: os.path.getsize(os.path.join(self.tmp, n))
                 for n in ("events.bin", "melds.bin", "kyoku.parquet", "games.parquet")}
        meta = dict(format_version=FORMAT_VERSION, year=self.year, games=len(g["game_id"]),
                    games_seen=self.n_games_seen, kyoku=self.n_kyoku, events=self.n_ev, melds=self.n_meld,
                    parse_failed=self.parse_failed, engine_failed=self.engine_failed, sizes=sizes,
                    bytes_total=sum(sizes.values()), build_seconds=round(time.time() - self.t0, 1),
                    event_dtype=[(n, str(C.EV_DTYPE[n])) for n in C.EV_DTYPE.names],
                    meld_dtype=[(n, str(C.MELD_DTYPE[n])) for n in C.MELD_DTYPE.names],
                    created=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(os.path.join(self.tmp, "meta.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        os.replace(os.path.join(self.tmp, "meta.json.tmp"), os.path.join(self.tmp, "meta.json"))
        shutil.rmtree(self.final, ignore_errors=True)
        os.replace(self.tmp, self.final)
        return meta


def year_done(year: int, root: str | None = None) -> bool:
    _check_year(year)
    return os.path.exists(os.path.join(root or CACHE_ROOT, str(year), "meta.json"))


class YearCache:
    """一个年份缓存的读取接口。events/melds 是 memmap；小局头按需从 Parquet 行组解码。
    多个线程可以同时调用 kyoku_headers / game / iter_games（行组缓存和 Parquet 文件句柄由同一把锁保护）。"""

    def __init__(self, year: int, root: str | None = None, rg_cache: int = 3):
        _check_year(year)
        self.year = int(year)
        self.dir = os.path.join(root or CACHE_ROOT, str(self.year))
        mp = os.path.join(self.dir, "meta.json")
        if not os.path.exists(mp):
            raise CacheError(f"{self.dir} 没有完成的缓存（缺 meta.json）")
        with open(mp, encoding="utf-8") as f:
            self.meta = json.load(f)
        if self.meta["format_version"] != FORMAT_VERSION:
            raise CacheError("缓存格式版本不符")
        ne, nm = self.meta["events"], self.meta["melds"]
        self.events = np.memmap(os.path.join(self.dir, "events.bin"), np.uint8, "r", shape=(ne, 4)) if ne else \
            np.zeros((0, 4), np.uint8)
        self.melds = np.memmap(os.path.join(self.dir, "melds.bin"), np.uint8, "r", shape=(nm, 8)) if nm else \
            np.zeros((0, 8), np.uint8)
        gt = pq.read_table(os.path.join(self.dir, "games.parquet"))
        self.game_ids: list[str] = gt.column("game_id").to_pylist()
        self.g = {n: gt.column(n).to_numpy() for n in GAME_SCHEMA.names if n != "game_id"}
        self._pf = pq.ParquetFile(os.path.join(self.dir, "kyoku.parquet"))
        md = self._pf.metadata
        self._rg_rows = np.array([md.row_group(i).num_rows for i in range(md.num_row_groups)], np.int64)
        self._rg_start = np.concatenate([[0], np.cumsum(self._rg_rows)])
        self._rg_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._rg_cache_n = rg_cache
        self._lock = threading.RLock()       # 保护行组缓存（OrderedDict 的读—挪—逐出）与 Parquet 文件句柄
        self._index = None

    @property
    def n_games(self) -> int:
        return len(self.game_ids)

    @property
    def n_kyoku(self) -> int:
        return int(self._rg_start[-1])

    def index_of(self, game_id: str) -> int:
        with self._lock:
            if self._index is None:
                self._index = {g: i for i, g in enumerate(self.game_ids)}
            return self._index[game_id]

    def _row_group(self, i: int) -> np.ndarray:
        with self._lock:
            kh = self._rg_cache.get(i)
            if kh is None:
                kh = table_to_kh(self._pf.read_row_group(i))
                self._rg_cache[i] = kh
                while len(self._rg_cache) > self._rg_cache_n:
                    self._rg_cache.popitem(last=False)
            else:
                self._rg_cache.move_to_end(i)
            return kh

    def kyoku_headers(self, k_lo: int, k_hi: int) -> np.ndarray:
        """整年行号 [k_lo, k_hi) 的小局头（int32，n × NKH，事件与副露区间仍是整年下标）。线程安全。"""
        out = np.zeros((k_hi - k_lo, C.NKH), np.int32)
        if k_hi <= k_lo:
            return out
        i0 = int(np.searchsorted(self._rg_start, k_lo, side="right") - 1)
        i1 = int(np.searchsorted(self._rg_start, k_hi - 1, side="right") - 1)
        with self._lock:
            for i in range(i0, i1 + 1):
                kh = self._row_group(i)
                a = max(k_lo, int(self._rg_start[i]))
                b = min(k_hi, int(self._rg_start[i + 1]))
                out[a - k_lo:b - k_lo] = kh[a - self._rg_start[i]:b - self._rg_start[i]]
        return out

    def game(self, gi: int) -> GameArrays:
        g = self.g
        e0, e1, m0, m1 = int(g["ev_lo"][gi]), int(g["ev_hi"][gi]), int(g["meld_lo"][gi]), int(g["meld_hi"][gi])
        kh = self.kyoku_headers(int(g["kyoku_lo"][gi]), int(g["kyoku_hi"][gi]))
        kh[:, C.KH_EV_LO] -= e0
        kh[:, C.KH_EV_HI] -= e0
        kh[:, C.KH_MELD_LO] -= m0
        kh[:, C.KH_MELD_HI] -= m0
        return GameArrays(np.array(self.events[e0:e1]), np.array(self.melds[m0:m1]), kh, int(g["aka"][gi]),
                          int(g["kyoku_first"][gi]), self.game_ids[gi])

    def iter_games(self, lo: int = 0, hi: int | None = None) -> Iterator[GameArrays]:
        hi = self.n_games if hi is None else hi
        for gi in range(lo, hi):
            yield self.game(gi)

    def kyoku_table(self, columns: list[str] | None = None) -> pa.Table:
        """整个年份的小局表（分析用；不含对局编号，用对局表的 kyoku_lo/kyoku_hi 关联）。"""
        return pq.read_table(os.path.join(self.dir, "kyoku.parquet"), columns=columns)

    def games_table(self) -> pa.Table:
        return pq.read_table(os.path.join(self.dir, "games.parquet"))
