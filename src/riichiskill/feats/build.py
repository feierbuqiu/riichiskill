"""派生特征的生成（ETL-4）：从重放缓存按分片计算，写到 ~/riichiskill/feats/<年份>/。

分片 = 一个年份里连续的一段半庄（默认 8192 个）。流程：
  1. init_year：在 <年份>.tmp/ 里按整年大小预建 dense.bin、start.bin（稀疏文件），写 plan.json；
  2. run_shard：一个分片分成每块 1024 个半庄，用 kernel.build_chunk 算出这一块的字、开局字和旁表记录；
     字直接写进 dense.bin / start.bin 的对应行（各分片互不重叠），旁表记录与每个小局的记录数写成分片自己的临时文件，
     最后写 shards/<分片>.json 作完成标记（先写数据，后写标记，改名原子）；
  3. finalize_year：全部分片完成后，把旁表拼成 side.bin，由每小局记录数累加得 side_index.bin，
     由小局表得 kyoku_ev.bin，写 meta.json，<年份>.tmp 改名为 <年份>（meta.json 存在就表示这个年份完成）。
断点续做以分片为单位；没有 meta.json 的 <年份>.tmp 在计划一致时接着用。
"""
from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np
import pyarrow.parquet as pq

from riichiskill.hand import get_tables
from riichiskill.replay.cache import CACHE_ROOT, YearCache

from . import consts as FC
from . import kernel as K
from .reader import FEATS_ROOT, _check_year, year_done

SHARD_GAMES = 8192
CHUNK_GAMES = 1024
KYOKU_COLS = ["ev_lo", "ev_hi", "meld_lo", "meld_hi", "hand0", "hand1", "hand2", "hand3", "dora_indicator", "err"]


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------
# 重放缓存里取特征所需的列
# ---------------------------------------------------------------------------------------------------------
def _fixed_u8(tbl, name: str, width: int, a: int, n: int) -> np.ndarray:
    col = tbl.column(name).combine_chunks().slice(a, n)
    buf = np.frombuffer(col.buffers()[1], np.uint8, count=n * width, offset=col.offset * width)
    return buf.reshape(n, width).copy()


class YearSource:
    """一个年份的重放缓存，只取特征需要的列。"""

    def __init__(self, year: int, replay_root: str | None = None):
        self.year = int(year)
        self.yc = YearCache(year, replay_root)
        self.pf = pq.ParquetFile(os.path.join(self.yc.dir, "kyoku.parquet"))
        md = self.pf.metadata
        rows = np.array([md.row_group(i).num_rows for i in range(md.num_row_groups)], np.int64)
        self.rg_start = np.concatenate([[0], np.cumsum(rows)])

    def kyoku_cols(self, k_lo: int, k_hi: int) -> dict:
        """整年小局行 [k_lo, k_hi) 的列：ev_lo、ev_hi、meld_lo、meld_hi（整年下标）、hand (n,4,13)、ind (n,)、err (n,)。"""
        n = k_hi - k_lo
        i0 = int(np.searchsorted(self.rg_start, k_lo, side="right") - 1)
        i1 = int(np.searchsorted(self.rg_start, k_hi - 1, side="right") - 1)
        tbl = self.pf.read_row_groups(list(range(i0, i1 + 1)), columns=KYOKU_COLS)
        a = k_lo - int(self.rg_start[i0])
        out = {}
        for name in ("ev_lo", "ev_hi", "meld_lo", "meld_hi"):
            out[name] = tbl.column(name).to_numpy()[a:a + n].astype(np.int64)
        out["ind"] = tbl.column("dora_indicator").to_numpy()[a:a + n].astype(np.uint8)
        out["err"] = tbl.column("err").to_numpy()[a:a + n].astype(np.int64)
        hand = np.zeros((n, 4, 13), np.uint8)
        for p in range(4):
            hand[:, p, :] = _fixed_u8(tbl, f"hand{p}", 13, a, n)
        out["hand"] = hand
        return out


# ---------------------------------------------------------------------------------------------------------
def shard_name(g0: int, g1: int) -> str:
    return f"shard_{g0:07d}_{g1:07d}"


def plan_shards(n_games: int, shard_games: int = SHARD_GAMES) -> list[tuple[int, int]]:
    return [(g, min(n_games, g + shard_games)) for g in range(0, n_games, shard_games)]


def _tmp_dir(year: int, out_root: str | None) -> str:
    return os.path.join(out_root or FEATS_ROOT, f"{year}.tmp")


def init_year(year: int, out_root: str | None = None, replay_root: str | None = None,
              shard_games: int = SHARD_GAMES) -> dict:
    """准备（或接着用）<年份>.tmp。返回计划字典。"""
    _check_year(year)
    out_root = out_root or FEATS_ROOT
    os.makedirs(out_root, exist_ok=True)
    yc = YearCache(year, replay_root)
    ne, nk, ng = int(yc.meta["events"]), int(yc.meta["kyoku"]), int(yc.n_games)
    plan = dict(format_version=FC.FORMAT_VERSION, year=int(year), events=ne, kyoku=nk, games=ng,
                shard_games=int(shard_games), chunk_games=CHUNK_GAMES,
                replay_created=yc.meta.get("created", ""))
    tmp = _tmp_dir(year, out_root)
    pp = os.path.join(tmp, "plan.json")
    if os.path.exists(pp):
        try:
            with open(pp, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = None
        if old == plan and os.path.getsize(os.path.join(tmp, "dense.bin")) == ne * 8:
            return plan
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "shards"))
    for name, size in (("dense.bin", ne * 8), ("start.bin", nk * 8)):
        with open(os.path.join(tmp, name), "wb") as f:
            f.truncate(size)
    with open(pp + ".part", "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=1)
    os.replace(pp + ".part", pp)
    return plan


def shard_done(year: int, g0: int, g1: int, out_root: str | None = None) -> bool:
    sd = os.path.join(_tmp_dir(year, out_root), "shards")
    return os.path.exists(os.path.join(sd, shard_name(g0, g1) + ".json"))


def pending_shards(year: int, plan: dict, out_root: str | None = None) -> list[tuple[int, int]]:
    return [(g0, g1) for g0, g1 in plan_shards(plan["games"], plan["shard_games"])
            if not shard_done(year, g0, g1, out_root)]


def process_games(src: YearSource, g0: int, g1: int, dense_mm, start_mm, side_f, cnt_f, tabs) -> dict:
    """算半庄 [g0, g1) 的特征：字写进 dense_mm / start_mm（整年数组），旁表记录与记录数追加到 side_f / cnt_f。"""
    suit_tab, hon_tab = tabs
    yc = src.yc
    g = yc.g
    tot = np.zeros(FC.SX_LEN, np.int64)
    n_ev = n_k = n_rec = 0
    for c0 in range(g0, g1, CHUNK_GAMES):
        c1 = min(g1, c0 + CHUNK_GAMES)
        e0, e1 = int(g["ev_lo"][c0]), int(g["ev_hi"][c1 - 1])
        m0, m1 = int(g["meld_lo"][c0]), int(g["meld_hi"][c1 - 1])
        k0, k1 = int(g["kyoku_lo"][c0]), int(g["kyoku_hi"][c1 - 1])
        nk = k1 - k0
        kc = src.kyoku_cols(k0, k1)
        if nk and not (kc["ev_lo"][0] == e0 and kc["ev_hi"][-1] == e1 and kc["meld_lo"][0] == m0 and
                       kc["meld_hi"][-1] == m1 and (kc["ev_lo"][1:] == kc["ev_hi"][:-1]).all() and
                       (kc["meld_lo"][1:] == kc["meld_hi"][:-1]).all()):
            raise BuildError(f"{src.year} 年半庄 {c0}–{c1} 的小局区间与事件区间不连续")
        ev = np.array(yc.events[e0:e1])
        meld = np.array(yc.melds[m0:m1]) if m1 > m0 else np.zeros((0, 8), np.uint8)
        dense = np.empty((e1 - e0, 4), np.uint16)
        start = np.empty((nk, 4), np.uint16)
        rec = np.empty(4 * (e1 - e0) + 4 * nk + 16, np.int64)
        cnt = np.empty(nk, np.int32)
        stats = np.zeros(FC.SX_LEN, np.int64)
        nrec = K.build_chunk(ev, meld, kc["ev_lo"] - e0, kc["ev_hi"] - e0, kc["meld_lo"] - m0, kc["meld_hi"] - m0,
                             kc["hand"], kc["ind"], kc["err"], suit_tab, hon_tab, dense, start, rec, cnt, stats)
        dense_mm[e0:e1] = dense
        start_mm[k0:k1] = start
        side_f.write(rec[:nrec].tobytes())
        cnt_f.write(cnt.tobytes())
        lasterr = max(int(tot[FC.SX_LASTERR]), int(stats[FC.SX_LASTERR]))
        tot += stats
        tot[FC.SX_LASTERR] = lasterr
        n_ev += e1 - e0
        n_k += nk
        n_rec += int(nrec)
    return dict(events=n_ev, kyoku=n_k, records=n_rec, stats=[int(x) for x in tot])


def run_shard(year: int, g0: int, g1: int, out_root: str | None = None, replay_root: str | None = None,
              src: YearSource | None = None) -> dict:
    """算一个分片并写完成标记。已经完成的分片不重做（返回它的标记内容）。"""
    out_root = out_root or FEATS_ROOT
    tmp = _tmp_dir(year, out_root)
    sd = os.path.join(tmp, "shards")
    base = os.path.join(sd, shard_name(g0, g1))
    if os.path.exists(base + ".json"):
        with open(base + ".json", encoding="utf-8") as f:
            return json.load(f)
    with open(os.path.join(tmp, "plan.json"), encoding="utf-8") as f:
        plan = json.load(f)
    src = src or YearSource(year, replay_root)
    tabs = get_tables()
    ne, nk = plan["events"], plan["kyoku"]
    dense_mm = np.memmap(os.path.join(tmp, "dense.bin"), np.uint16, "r+", shape=(ne, 4))
    start_mm = np.memmap(os.path.join(tmp, "start.bin"), np.uint16, "r+", shape=(nk, 4))
    t0 = time.time()
    with open(base + ".side.part", "wb") as sf, open(base + ".cnt.part", "wb") as cf:
        res = process_games(src, g0, g1, dense_mm, start_mm, sf, cf, tabs)
    dense_mm.flush()
    start_mm.flush()
    del dense_mm, start_mm
    os.replace(base + ".side.part", base + ".side")
    os.replace(base + ".cnt.part", base + ".cnt")
    res.update(g0=g0, g1=g1, seconds=round(time.time() - t0, 2))
    with open(base + ".json.part", "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(base + ".json.part", base + ".json")
    return res


def _copy_cat(paths: list[str], dst: str, bufsize: int = 64 << 20) -> int:
    n = 0
    with open(dst, "wb") as out:
        for p in paths:
            with open(p, "rb") as f:
                while True:
                    b = f.read(bufsize)
                    if not b:
                        break
                    out.write(b)
                    n += len(b)
    return n


def finalize_year(year: int, out_root: str | None = None, replay_root: str | None = None,
                  t_build: float | None = None) -> dict:
    """全部分片完成后：拼旁表、建索引、写 meta.json、改名。"""
    out_root = out_root or FEATS_ROOT
    tmp = _tmp_dir(year, out_root)
    with open(os.path.join(tmp, "plan.json"), encoding="utf-8") as f:
        plan = json.load(f)
    shards = plan_shards(plan["games"], plan["shard_games"])
    marks = []
    for g0, g1 in shards:
        mp = os.path.join(tmp, "shards", shard_name(g0, g1) + ".json")
        if not os.path.exists(mp):
            raise BuildError(f"{year} 年分片 {g0}–{g1} 尚未完成")
        with open(mp, encoding="utf-8") as f:
            marks.append(json.load(f))
    ne, nk = plan["events"], plan["kyoku"]
    if sum(m["events"] for m in marks) != ne or sum(m["kyoku"] for m in marks) != nk:
        raise BuildError(f"{year} 年各分片的事件数或小局数之和与计划不符")
    # 旁表与索引
    side_paths = [os.path.join(tmp, "shards", shard_name(g0, g1) + ".side") for g0, g1 in shards]
    n_side_bytes = _copy_cat(side_paths, os.path.join(tmp, "side.bin"))
    cnts = [np.fromfile(os.path.join(tmp, "shards", shard_name(g0, g1) + ".cnt"), np.int32) for g0, g1 in shards]
    cnt = np.concatenate(cnts) if cnts else np.zeros(0, np.int32)
    if len(cnt) != nk:
        raise BuildError(f"{year} 年每小局记录数的个数 {len(cnt)} 与小局数 {nk} 不符")
    side_index = np.zeros(nk + 1, np.int64)
    np.cumsum(cnt, out=side_index[1:])
    if int(side_index[-1]) * 8 != n_side_bytes:
        raise BuildError(f"{year} 年旁表大小与记录数不符")
    side_index.tofile(os.path.join(tmp, "side_index.bin"))
    # 小局的事件边界
    src = YearSource(year, replay_root)
    tbl = src.pf.read(columns=["ev_lo", "ev_hi"])
    ev_lo = tbl.column("ev_lo").to_numpy().astype(np.int64)
    ev_hi = tbl.column("ev_hi").to_numpy().astype(np.int64)
    if len(ev_lo) != nk or (nk and (ev_lo[0] != 0 or ev_hi[-1] != ne or not (ev_lo[1:] == ev_hi[:-1]).all())):
        raise BuildError(f"{year} 年小局的事件区间不连续或与总事件数不符")
    np.concatenate([ev_lo, ev_hi[-1:]]).tofile(os.path.join(tmp, "kyoku_ev.bin"))
    # 汇总
    tot = np.zeros(FC.SX_LEN, np.int64)
    for m in marks:
        s = np.array(m["stats"], np.int64)
        lasterr = max(int(tot[FC.SX_LASTERR]), int(s[FC.SX_LASTERR]))
        tot += s
        tot[FC.SX_LASTERR] = lasterr
    sizes = {n: os.path.getsize(os.path.join(tmp, n))
             for n in ("dense.bin", "start.bin", "side.bin", "side_index.bin", "kyoku_ev.bin")}
    meta = dict(format_version=FC.FORMAT_VERSION, year=int(year), events=ne, kyoku=nk, games=plan["games"],
                side_records=int(side_index[-1]), sizes=sizes, bytes_total=sum(sizes.values()),
                kyoku_ok=int(tot[FC.SX_KYOKU_OK]), kyoku_skipped_err=int(tot[FC.SX_KYOKU_ERRSKIP]),
                kyoku_kernel_failed=int(tot[FC.SX_KYOKU_BAD]), kernel_last_status=int(tot[FC.SX_LASTERR]),
                mask_calcs=int(tot[FC.SX_MASK_CALC]), mask_reuse=int(tot[FC.SX_MASK_REUSE]),
                shanten_only_calcs=int(tot[FC.SX_SHANTEN_CALC]), pass_temp=int(tot[FC.SX_PASS_TEMP]),
                pass_riichi=int(tot[FC.SX_PASS_RIICHI]), shards=len(shards),
                shard_seconds=round(sum(m["seconds"] for m in marks), 1),
                wall_seconds=None if t_build is None else round(t_build, 1),
                replay_created=plan.get("replay_created", ""), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                dense_word_bits=dict(sh1="0-3", eff="4-10", st14="11", furiten_river="12", furiten_pass="13",
                                     nowait="14", invalid_word=FC.INVALID_WORD),
                side_record_bits=dict(mask="0-33", seat="34-35", rel="36-47", dora="48-53"))
    with open(os.path.join(tmp, "meta.json.part"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    os.replace(os.path.join(tmp, "meta.json.part"), os.path.join(tmp, "meta.json"))
    shutil.rmtree(os.path.join(tmp, "shards"), ignore_errors=True)
    final = os.path.join(out_root, str(year))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return meta


def features_from_arrays(ga, tabs=None):
    """不经过文件：直接对一个 GameArrays（api.GameArrays，kh 已由 replay_arrays 写好）算特征。测试和小规模检查用。
    返回 dict(dense (n,4) uint16, start (nk,4) uint16, rec (nrec,) int64, cnt (nk,) int32, stats)。"""
    from riichiskill.replay import consts as RC
    suit_tab, hon_tab = tabs or get_tables()
    nk = ga.n_kyoku
    kh = ga.kh
    hand = np.zeros((nk, 4, 13), np.uint8)
    for p in range(4):
        hand[:, p, :] = kh[:, RC.KH_TEHAI0 + 13 * p: RC.KH_TEHAI0 + 13 * p + 13]
    ne = len(ga.ev)
    dense = np.empty((ne, 4), np.uint16)
    start = np.empty((nk, 4), np.uint16)
    rec = np.empty(4 * ne + 4 * nk + 16, np.int64)
    cnt = np.empty(nk, np.int32)
    stats = np.zeros(FC.SX_LEN, np.int64)
    meld = ga.meld if len(ga.meld) else np.zeros((0, 8), np.uint8)
    nrec = K.build_chunk(np.ascontiguousarray(ga.ev), np.ascontiguousarray(meld),
                         kh[:, RC.KH_EV_LO].astype(np.int64), kh[:, RC.KH_EV_HI].astype(np.int64),
                         kh[:, RC.KH_MELD_LO].astype(np.int64), kh[:, RC.KH_MELD_HI].astype(np.int64),
                         hand, kh[:, RC.KH_DORA].astype(np.uint8), kh[:, RC.KH_ERR].astype(np.int64),
                         suit_tab, hon_tab, dense, start, rec, cnt, stats)
    return dict(dense=dense, start=start, rec=rec[:nrec].copy(), cnt=cnt, stats=stats)


__all__ = ["BuildError", "YearSource", "SHARD_GAMES", "CHUNK_GAMES", "init_year", "run_shard", "finalize_year",
           "pending_shards", "plan_shards", "shard_done", "year_done", "process_games", "features_from_arrays",
           "CACHE_ROOT"]
