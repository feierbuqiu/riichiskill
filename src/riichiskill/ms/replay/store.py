"""雀魂重放缓存的写入与读取。

写入：直接用 riichiskill.replay.cache.CacheWriter（它的 root 参数可换），根目录取 <缓存根>/<房间>，年份目录 = <缓存根>/<房间>/<年份>/，
格式与天凤缓存完全相同（events.bin、melds.bin、kyoku.parquet、games.parquet、meta.json），所以
    riichiskill.replay.cache.YearCache(年份, root=<缓存根>/<房间>)
可以直接读。本模块只在写完前往同一个年份目录里多放两个文件：
    pack_index.parquet  包内顺序 → 对局编号的索引（一行一个“名字合格的成员”，含 tar 头块位置、压缩大小、分类、错误码、缓存里的行号）
    ms_meta.json        房间、来源包、各类对局计数等雀魂特有的元数据
缓存里没有昵称。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from riichiskill.replay.batch import GS_K_HI, GS_K_LO
from riichiskill.replay.cache import CacheWriter, YearCache

from . import common as CM

# 分类（pack_index 的 cls 列）
CLS_REPLAYED = 0        # 四人局、解析成功，进了缓存（引擎有错的也在缓存里，status 列是第一个错误码）
CLS_NOT_4P = 1          # 解析失败，且 names 个数不是 4
CLS_UNKNOWN_EVENT = 2   # 解析失败，且含天凤解析器不认识的事件类型
CLS_PARSE_OTHER = 3     # 解析失败，其余原因
CLS_UNREADABLE = 4      # 解压失败
CLS_EMPTY = 5           # 解析成功但一个小局也没有
CLS_FORMAT_B = 6        # 格式 B（庄家 14 张等，见 parse_x）。格式 A 的缓存里只记索引（cache_row = -1），对局在格式 B 的缓存里
CLS_FORMAT_A = 7        # 格式 A（标准）。格式 B 的缓存里只记索引（cache_row = -1），对局在格式 A 的缓存里
CLS_NAMES = ["replayed", "not_4_players", "unknown_event_type", "parse_failed_other", "unreadable", "no_kyoku",
             "format_b_dealer14", "format_a_standard"]
N_CLS = len(CLS_NAMES)

FORMAT_NOTES = {
    "A": "标准格式（天凤转换器风格）：庄家 13 张配牌加第一个 tsumo，hora 带 deltas 与 ura_markers，有 dora 事件。"
         "2019 年 8 月到 2023 年 5 月 23 日的对局里庄家第一个 tsumo 是转换时指定的牌（庄家 14 张里排序最大的一张），不是真实摸牌。"
         "三家和了的小局：只保留两个 hora 事件（第三个和了家的 hora 事件不在缓存里，见 ms_meta 的 triple_ron_kyoku），"
         "保留第一、第二家；第一、第二家的立直都没有成立而第三家的立直成立时保留第一、第三家；没有保留的那家的点数变动并入第二个 hora 的点数变动。",
    "B": "第二种流格式（庄家 14 张等），经 parse_x 转成与格式 A 同样的数组：庄家 14 张里排序最大的一张当作庄家的第一个 tsumo（指定的牌，不是真实摸牌）；"
         "hora / ryukyoku 的点数变动由下一小局的起始点数反推（最后一个小局为 0）；立直家和了的小局放占位的里宝指示牌（假的）；"
         "kakan 的 consumed 取原碰的三枚；没有 dora 事件（杠宝牌指示牌不在缓存里）；三家和了的小局的处理同格式 A（保留立直成立的和了家）。",
}

INDEX_SCHEMA = pa.schema([
    ("pack_idx", pa.int32()), ("game_id", pa.string()), ("offset", pa.int64()), ("comp_size", pa.int32()),
    ("cls", pa.int8()), ("status", pa.int16()), ("cache_row", pa.int32()),
])


class MsCacheWriter(CacheWriter):
    """CacheWriter 加两个附带文件。close() 之前先调 set_extra(index_table, ms_meta)。"""

    def __init__(self, room: str, year: int, cache_root: str | None = None):
        self.room = room
        super().__init__(year, root=CM.room_root(room, cache_root))
        self._index: pa.Table | None = None
        self._ms_meta: dict = {}
        self.n_format_b = 0

    def add_batch(self, info: dict) -> None:
        """同 CacheWriter.add_batch。第二种流格式（庄家 14 张）的对局整局解析失败，原版会把它们的编号逐个记进 meta.json 的
        parse_failed 里（整年上百万个编号，几十 MB）；这里只记个数（编号在 pack_index.parquet 里）。"""
        n0 = len(self.parse_failed)
        super().add_batch(info)
        cls = info.get("cls")
        if cls is None or len(self.parse_failed) == n0:
            return
        gstat = info["gstat"]
        failed = [i for i in range(len(info["ids"])) if gstat[i, GS_K_LO] == gstat[i, GS_K_HI]]
        new = self.parse_failed[n0:]
        assert len(new) == len(failed)
        keep = [gid for gid, i in zip(new, failed) if int(cls[i]) != CLS_FORMAT_B]
        self.n_format_b += len(new) - len(keep)
        self.parse_failed[n0:] = keep

    def set_extra(self, index_table: pa.Table, ms_meta: dict) -> None:
        self._index = index_table
        self._ms_meta = ms_meta

    def close(self) -> dict:
        if self.closed:
            return {}
        if self._index is not None:
            pq.write_table(self._index, os.path.join(self.tmp, "pack_index.parquet"), compression="zstd",
                           compression_level=6)
        with open(os.path.join(self.tmp, "ms_meta.json"), "w", encoding="utf-8") as f:
            json.dump(self._ms_meta, f, ensure_ascii=False, indent=1)
        return super().close()


def open_year(room: str, year: int, cache_root: str | None = None) -> YearCache:
    """读一个房间-年份的缓存（等同 YearCache(year, root=<缓存根>/<房间>)）。"""
    return YearCache(year, root=CM.room_root(room, cache_root))


def cache_done(room: str, year: int, cache_root: str | None = None) -> bool:
    return os.path.exists(os.path.join(CM.room_root(room, cache_root), str(year), "meta.json"))


def read_index(room: str, year: int, cache_root: str | None = None) -> pa.Table:
    return pq.read_table(os.path.join(CM.room_root(room, cache_root), str(year), "pack_index.parquet"))


def read_ms_meta(room: str, year: int, cache_root: str | None = None) -> dict:
    with open(os.path.join(CM.room_root(room, cache_root), str(year), "ms_meta.json"), encoding="utf-8") as f:
        return json.load(f)


def index_table(pack_idx, ids, offsets, comp_size, cls, status, cache_row) -> pa.Table:
    return pa.table({
        "pack_idx": pa.array(np.asarray(pack_idx, np.int32)),
        "game_id": pa.array([x.decode("ascii") for x in np.asarray(ids)], pa.string()),
        "offset": pa.array(np.asarray(offsets, np.int64)),
        "comp_size": pa.array(np.asarray(comp_size, np.int32)),
        "cls": pa.array(np.asarray(cls, np.int8)),
        "status": pa.array(np.asarray(status, np.int16)),
        "cache_row": pa.array(np.asarray(cache_row, np.int32)),
    }, schema=INDEX_SCHEMA)
