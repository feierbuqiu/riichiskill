"""按年份把一个 tar 里的全部对局读出、解析、重放、核对、统计（可同时写缓存）。

一个年份是一个断点单位：run_year 自己不写进度，调用者（scripts/replay/）按年份保存结果。
只放行 2009–2024 年。
"""
from __future__ import annotations

import re
import time

import numpy as np

from . import consts as C
from .api import Workspace
from .batch import GC_LEN, GS_LEN, process_batch
from .parse import PAT_SIZE

ERR_KEEP = 20000     # 每个年份最多保留这么多条错误明细

# 读取原始牌谱包的程序不在公开仓库里（见首页的 Not included）。下面三个由调用者换成自己的，例子见 scripts/riichilab/01_重放.py。
iter_tar_members = decompress = tar_path_for_year = None
_GAME_RE = re.compile(r"(?:.*/)?(\d{10}gm-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{8})\.mjai\.json\.zst")


def game_id_of(member_name: str) -> str | None:
    m = _GAME_RE.fullmatch(member_name)
    return m.group(1) if m else None


def make_batch_workspace(batch_bytes: int) -> Workspace:
    max_events = batch_bytes // 20 + 8192
    max_meld = batch_bytes // 24 + 4096
    max_kyoku = batch_bytes // 600 + 512
    return Workspace(max_events=max_events, max_meld=max_meld, max_kyoku=max_kyoku, errlog_cap=8192)


def new_result() -> dict:
    return dict(
        games=0, ok=0, parse_err=0, engine_err=0, events=0, kyoku=0, melds=0, bytes=0,
        acc=np.zeros((3, C.N_CELL, 37), np.float64), nc=np.zeros(8, np.int64),
        errcnt=np.zeros(C.N_ERR, np.int64), errors=[], bad_names=0,
        type_counts=np.zeros(16, np.int64), result_counts=np.zeros(16, np.int64),
        flag_counts=np.zeros(8, np.int64), parse_flag_counts=np.zeros(4, np.int64),
        pat=np.zeros(PAT_SIZE, np.int64), n_aka0=0, n_kyoku_first_nonzero=0,
        abort_counts=np.zeros((16, 3), np.int64),
        t_read=0.0, t_kernel=0.0, t_write=0.0, t_total=0.0,
    )


def run_year(year: int, check: int = 2, limit_games: int | None = None, writer=None,
             batch_bytes: int = 32 << 20, tar_root: str | None = None, ws: Workspace | None = None,
             acc: bool = True) -> dict:
    """处理一个年份的 tar。writer 若给出，每批调用 writer.add_batch(info)。"""
    path = tar_path_for_year(year, tar_root)
    res = new_result()
    res["year"] = year
    ws = ws or make_batch_workspace(batch_bytes)
    ws.cfg[:] = 0
    ws.cfg[C.CFG_CHECK] = check
    ws.cfg[C.CFG_ACC] = 1 if acc else 0
    ws.cfg[C.CFG_STOP] = -1
    ws.ACC[:] = 0
    ws.NC[:] = 0
    ws.pat[:] = 0
    ws.reset_errors()
    buf = bytearray(batch_bytes + (4 << 20))
    mv = memoryview(buf)
    bufarr = np.frombuffer(buf, np.uint8)
    max_games = 4096
    offs = np.zeros(max_games + 1, np.int64)
    gstat = np.zeros((max_games, GS_LEN), np.int32)
    GC = np.zeros(GC_LEN, np.int64)
    ids: list[str] = []
    state = dict(pos=0, ng=0, game_base=0)
    t_start = time.perf_counter()

    def flush():
        ng = state["ng"]
        if ng == 0:
            return
        offs[ng] = state["pos"]
        ws.cnt[:3] = 0
        GC[:] = 0
        t0 = time.perf_counter()
        process_batch(bufarr, offs, ng, ws.out_ev, ws.out_meld, ws.out_kh, ws.cnt, ws.raw_ev, ws.raw_meld,
                      ws.F, ws.pat, ws.Z, ws.S, ws.RIV, ws.MEL, ws.cfg, ws.ACC, ws.NC, ws.SINK, ws.TRACE,
                      ws.ERR, ws.ERRLOG, ws.ERRCNT, gstat, GC)
        res["t_kernel"] += time.perf_counter() - t0
        ne, nm, nk = int(ws.cnt[0]), int(ws.cnt[1]), int(ws.cnt[2])
        res["games"] += int(GC[0])
        res["ok"] += int(GC[1])
        res["parse_err"] += int(GC[2])
        res["engine_err"] += int(GC[3])
        res["events"] += int(GC[4])
        res["kyoku"] += int(GC[5])
        res["melds"] += int(GC[6])
        res["bytes"] += int(GC[7])
        res["type_counts"] += np.bincount(ws.out_ev[:ne, 0], minlength=16)
        kh = ws.out_kh[:nk]
        res["result_counts"] += np.bincount(kh[:, C.KH_RESULT], minlength=16)[:16]
        for b in range(3):
            res["flag_counts"][b] += int(np.count_nonzero(kh[:, C.KH_FLAGS] & (1 << b)))
        ap = kh[:, C.KH_ABORT_PEND]
        sel = np.nonzero(ap & 15)[0]
        for k in sel:
            v = int(ap[k])
            npend = bin(v & 15).count("1")
            r = int(kh[k, C.KH_RESULT])
            if v & 256:
                npaid = bin((v >> 4) & 15).count("1")
                res["abort_counts"][r, 0] += npaid
                res["abort_counts"][r, 1] += npend - npaid
            else:
                res["abort_counts"][r, 2] += npend
        for b in range(2):
            res["parse_flag_counts"][b] += int(np.count_nonzero(kh[:, C.KH_PARSE_FLAGS] & (1 << b)))
        res["n_aka0"] += int(np.count_nonzero(gstat[:ng, 7] == 0))
        res["n_kyoku_first_nonzero"] += int(np.count_nonzero(gstat[:ng, 8] != 0))
        # 错误汇总
        res["errcnt"] += ws.ERRCNT[:C.N_ERR]
        nlog = int(ws.ERRCNT[-1])
        for r in ws.ERRLOG[:nlog]:
            if len(res["errors"]) < ERR_KEEP:
                g = int(r[0])
                res["errors"].append((ids[g], int(r[1]), int(r[2]), int(r[3]), int(r[4])))
        ws.reset_errors()
        if writer is not None:
            t0 = time.perf_counter()
            writer.add_batch(dict(ws=ws, ids=list(ids[:ng]), gstat=gstat[:ng].copy(), ne=ne, nm=nm, nk=nk))
            res["t_write"] += time.perf_counter() - t0
        state["pos"] = 0
        state["ng"] = 0
        ids.clear()

    n_read = 0
    t_read0 = time.perf_counter()
    for name, raw in iter_tar_members(path):
        gid = game_id_of(name)
        if gid is None:
            res["bad_names"] += 1
            continue
        data = decompress(raw)
        L = len(data)
        if state["pos"] + L > batch_bytes or state["ng"] >= max_games:
            res["t_read"] += time.perf_counter() - t_read0
            flush()
            t_read0 = time.perf_counter()
        pos = state["pos"]
        mv[pos:pos + L] = data
        offs[state["ng"]] = pos
        state["pos"] = pos + L
        state["ng"] += 1
        ids.append(gid)
        n_read += 1
        if limit_games is not None and n_read >= limit_games:
            break
    res["t_read"] += time.perf_counter() - t_read0
    flush()
    if writer is not None:
        writer.close()
    res["acc"] = ws.ACC.copy()
    res["nc"] = ws.NC.copy()
    res["pat"] = ws.pat.copy()
    res["t_total"] = time.perf_counter() - t_start
    return res
