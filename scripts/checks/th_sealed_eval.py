# -*- coding: utf-8 -*-
"""ACC-4-TH：天凤凤凰桌 2025–2026 封存盲测端到端一次性评估流水线。

严格遵循 docs/验证方案_v1.md 第五节（DOC-4-TH）：
  - 全程先校验 results/freeze/tenhou_sha256_manifest.txt（SHA-256 零篡改）；
  - 所有中间产物完全隔离写入 ~/riichiskill/sealed_2025_2026/，绝不碰 2009–2024 缓存；
  - 绝不读取 accounts.parquet 玩家昵称，项目目录 results/sealed_th/ 仅输出每格 ≥ 20 账号汇总表；
  - 阶段 1：重放 [Redacted for the public release: source file names]，核对守恒、均匀性校准及 CORE-1 遗留三筒里宝；
  - 阶段 2：生成 2025 年派生特征（向听数、有效进张、听牌面、振听、宝牌数）；
  - 阶段 3：在 catalog_sealed/2025（规则 169 全量 XML 局）上运行冻结的 G3 + 精确里宝枚举 + L5/main GPU 牌运修正；
  - 阶段 4：执行全部三项预先登记检验（牌局层降噪/不可预测/定理六；2023–2024→2025 跨期赛马；区间覆盖、随时有效区间与两人把握校准）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path.home() / "riichiskill"
RAW_DIR = DATA_ROOT / "raw"  # [Redacted for the public release: source directory name]
SEALED_ROOT = DATA_ROOT / "sealed_2025_2026"
REPLAY_DIR = SEALED_ROOT / "replay"
FEATS_DIR = SEALED_ROOT / "feats"
LUCK_DIR = SEALED_ROOT / "luck"
RES_DIR = ROOT / "results" / "sealed_th"
MANIFEST = ROOT / "results" / "freeze" / "tenhou_sha256_manifest.txt"

CATS = ("start", "deal", "ind", "draw", "ura")
METRICS = {
    "7dan_pt": ("七段配分净PT", np.array([90.0, 45.0, 0.0, -135.0]), True),
    "10dan_pt": ("十段配分净PT", np.array([90.0, 45.0, 0.0, -180.0]), True),
    "avg_rank": ("平均顺位", np.array([1.0, 2.0, 3.0, 4.0]), False),
}
Z80 = float(stats.norm.ppf(0.90))
Z95 = float(stats.norm.ppf(0.975))


def _enable_sealed_years_in_process() -> None:
    """仅在本盲测进程内存中放行 2025/2026 年份检查，不改动任何源码文件或 2009–2024 目录。"""
    from riichiskill.feats import build as fb
    from riichiskill.feats import reader as fr
    from riichiskill.luck import common as lc
    from riichiskill.luck2 import common as l2c
    from riichiskill.replay import cache as rc

    def _ok_year(y: int) -> int:
        yi = int(y)
        if not (2009 <= yi <= 2026):
            raise ValueError(f"非法年份 {yi}")
        return yi

    rc._check_year = _ok_year
    fr._check_year = _ok_year
    fb._check_year = _ok_year
    lc.check_year = _ok_year
    l2c.check_year = _ok_year


def verify_manifest() -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"缺少冻结承诺清单：{MANIFEST}（必须先运行 freeze_tenhou.py --freeze）")
    lines = [l for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l and not l.startswith("#")]
    for l in lines:
        h_exp, _, tag, p = l.split("\t")
        fp = Path(p) if p.startswith("/") else ROOT / p
        h = hashlib.sha256()
        with fp.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        if h.hexdigest() != h_exp:
            raise RuntimeError(f"冻结清单 SHA-256 校验失败：{tag} ({p})")
    print(f"[冻结校验] {len(lines)}/{len(lines)} 文件 SHA-256 全部通过", flush=True)


def _iter_sealed_tar(path: Path, bufsize: int = 1 << 22):
    from riichiskill.replay.tario import _octal, _pax_path

    with path.open("rb", buffering=bufsize) as f:
        override: str | None = None
        while True:
            hdr = f.read(512)
            if len(hdr) < 512 or hdr.count(b"\0") == 512:
                break
            name = hdr[:100].split(b"\0", 1)[0].decode("utf-8", "replace")
            prefix = hdr[345:500].split(b"\0", 1)[0].decode("utf-8", "replace")
            if prefix and hdr[257:262] == b"ustar":
                name = prefix + "/" + name
            size = _octal(hdr[124:136])
            tf = hdr[156:157]
            data = f.read(size)
            rem = size & 511
            if rem:
                f.seek(512 - rem, os.SEEK_CUR)
            if tf == b"x":
                override = _pax_path(data)
            elif tf in (b"0", b"\0"):
                yield (override or name), data
                override = None
            else:
                override = None


# ==============================================================================
# Stage 1: Replay + Uniformity + CORE-1 3p-Ura Check (2025 & 2026)
# ==============================================================================
def stage1_replay(years: tuple[int, ...] = (2025, 2026)) -> None:
    _enable_sealed_years_in_process()
    from riichiskill.replay import consts as C
    from riichiskill.replay.batch import GC_LEN, GS_LEN, process_batch
    from riichiskill.replay.cache import CacheWriter
    from riichiskill.replay.runner import make_batch_workspace, new_result
    from riichiskill.replay.tario import decompress, game_id_of

    chk_dir = REPLAY_DIR / "checks"
    chk_dir.mkdir(parents=True, exist_ok=True)
    ws = make_batch_workspace(32 << 20)
    batch_bytes = 32 << 20
    buf = bytearray(batch_bytes + (4 << 20))
    mv = memoryview(buf)
    bufarr = np.frombuffer(buf, np.uint8)
    max_games = 4096
    offs = np.zeros(max_games + 1, np.int64)
    gstat = np.zeros((max_games, GS_LEN), np.int32)
    GC = np.zeros(GC_LEN, np.int64)

    for yr in years:
        meta_p = REPLAY_DIR / str(yr) / "meta.json"
        chk_p = chk_dir / f"{yr}.npz"
        if meta_p.exists() and chk_p.exists():
            print(f"[Stage 1] {yr} 重放与均匀性检查已存在，跳过", flush=True)
            continue
        tar_p = RAW_DIR / f"{yr}.tar"  # [Redacted for the public release: source file naming]
        print(f"[Stage 1] 开始重放封存包：{tar_p.name}...", flush=True)
        t0 = time.perf_counter()
        res = new_result()
        res["year"] = yr
        ws.cfg[:] = 0
        ws.cfg[C.CFG_CHECK] = 2
        ws.cfg[C.CFG_ACC] = 1
        ws.cfg[C.CFG_STOP] = -1
        ws.ACC[:] = 0
        ws.NC[:] = 0
        ws.pat[:] = 0
        ws.reset_errors()
        writer = CacheWriter(yr, root=str(REPLAY_DIR))
        ids: list[str] = []
        state = dict(pos=0, ng=0)

        def flush():
            ng = state["ng"]
            if ng == 0:
                return
            offs[ng] = state["pos"]
            ws.cnt[:3] = 0
            GC[:] = 0
            process_batch(
                bufarr, offs, ng, ws.out_ev, ws.out_meld, ws.out_kh, ws.cnt, ws.raw_ev, ws.raw_meld,
                ws.F, ws.pat, ws.Z, ws.S, ws.RIV, ws.MEL, ws.cfg, ws.ACC, ws.NC, ws.SINK, ws.TRACE,
                ws.ERR, ws.ERRLOG, ws.ERRCNT, gstat, GC,
            )
            ne, nm, nk = int(ws.cnt[0]), int(ws.cnt[1]), int(ws.cnt[2])
            res["games"] += int(GC[0])
            res["ok"] += int(GC[1])
            res["parse_err"] += int(GC[2])
            res["engine_err"] += int(GC[3])
            res["events"] += int(GC[4])
            res["kyoku"] += int(GC[5])
            res["melds"] += int(GC[6])
            res["errcnt"] += ws.ERRCNT[:C.N_ERR]
            ws.reset_errors()
            writer.add_batch(dict(ws=ws, ids=list(ids[:ng]), gstat=gstat[:ng].copy(), ne=ne, nm=nm, nk=nk))
            state["pos"] = 0
            state["ng"] = 0
            ids.clear()

        for name, raw in _iter_sealed_tar(tar_p):
            gid = game_id_of(name)
            if gid is None:
                res["bad_names"] += 1
                continue
            data = decompress(raw)
            L = len(data)
            if state["pos"] + L > batch_bytes or state["ng"] >= max_games:
                flush()
            pos = state["pos"]
            mv[pos:pos + L] = data
            offs[state["ng"]] = pos
            state["pos"] = pos + L
            state["ng"] += 1
            ids.append(gid)
        flush()
        writer.close()
        dt = time.perf_counter() - t0
        np.savez(
            chk_p,
            acc=ws.ACC.copy(),
            nc=ws.NC.copy(),
            errcnt=res["errcnt"],
            summary=json.dumps(dict(
                year=yr, games=res["games"], ok=res["ok"], parse_err=res["parse_err"],
                engine_err=res["engine_err"], events=res["events"], kyoku=res["kyoku"],
                seconds=round(dt, 1),
            )),
        )
        print(
            f"[Stage 1] {yr} 完成：{res['games']:,} 局，通过 {res['ok']:,}，"
            f"解析错 {res['parse_err']}，引擎错 {res['engine_err']}，用时 {dt:.1f}s",
            flush=True,
        )


# ==============================================================================
# Stage 2: Feats (2025)
# ==============================================================================
_F_SRC = {}


def _feats_worker(args):
    _enable_sealed_years_in_process()
    from riichiskill.feats import build as fb

    yr, g0, g1, out_root, rep_root = args
    if yr not in _F_SRC:
        _F_SRC[yr] = fb.YearSource(yr, rep_root)
    return fb.run_shard(yr, g0, g1, out_root, rep_root, src=_F_SRC[yr])


def stage2_feats(year: int = 2025, procs: int = 6) -> None:
    _enable_sealed_years_in_process()
    from riichiskill.feats import build as fb
    from riichiskill.hand import get_tables

    FEATS_DIR.mkdir(parents=True, exist_ok=True)
    if (FEATS_DIR / str(year) / "meta.json").exists():
        print(f"[Stage 2] {year} 派生特征已存在，跳过", flush=True)
        return
    t0 = time.time()
    get_tables()  # 预热查表
    fb.init_year(year, out_root=str(FEATS_DIR), replay_root=str(REPLAY_DIR), shard_games=fb.SHARD_GAMES)
    todo = fb.pending_shards(year, out_root=str(FEATS_DIR))
    print(f"[Stage 2] {year} 派生特征：共 {len(todo)} 个分片，{procs} 进程并行...", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(min(procs, max(1, len(todo)))) as pool:
        jobs = [(year, g0, g1, str(FEATS_DIR), str(REPLAY_DIR)) for g0, g1 in todo]
        for i, _ in enumerate(pool.imap_unordered(_feats_worker, jobs), 1):
            if i % 5 == 0 or i == len(todo):
                print(f"  分片进度 {i}/{len(todo)} ({time.time() - t0:.1f}s)", flush=True)
    meta = fb.finalize_year(year, out_root=str(FEATS_DIR), replay_root=str(REPLAY_DIR), t_build=time.time() - t0)
    print(f"[Stage 2] {year} 派生特征完成：{meta['events']:,} 事件，{meta['bytes_total'] / 2**30:.2f} GiB，用时 {time.time() - t0:.1f}s", flush=True)


# ==============================================================================
# Stage 3: G3 + Exact Ura + GPU L5 Luck Correction (2025)
# ==============================================================================
class _SealedYearData:
    """隔离版 YearData，直接指向 ~/riichiskill/sealed_2025_2026/{replay,feats}。"""

    def __init__(self, year: int, gt: dict, need_feats: bool = True):
        from riichiskill.feats.reader import YearFeats
        from riichiskill.replay.cache import YearCache

        self.year = year
        self.yc = YearCache(year, root=str(REPLAY_DIR))
        self.yf = YearFeats(year, root=str(FEATS_DIR), cache=self.yc) if need_feats else None
        self.gt = gt
        self.g = self.yc.g
        self.n_games = self.yc.n_games
        assert len(gt["keep"]) == self.n_games
        self.cnt = (self.g["kyoku_hi"] - self.g["kyoku_lo"]).astype(np.int64)

    def chunk_ranges(self, games_per_chunk: int = 1500, mask: np.ndarray | None = None):
        out = []
        for a in range(0, self.n_games, games_per_chunk):
            b = min(a + games_per_chunk, self.n_games)
            if mask is not None and not mask[a:b].any():
                continue
            out.append((a, b))
        return out


def stage3_luck_l5(year: int = 2025) -> None:
    _enable_sealed_years_in_process()
    from riichiskill.luck import common as lc
    from riichiskill.luck import ura as URA
    from riichiskill.luck2 import common as l2c
    from riichiskill.luck2 import net3 as N3
    from riichiskill.luck2 import nets as NT
    from riichiskill.luck2.apply3 import apply_year3
    from riichiskill.luck2.gtab import _states_from_cache, terminal_matrix
    from riichiskill.replay.cache import YearCache
    from riichiskill.value.grp import load_grp
    from riichiskill.value.perms import ranks_from_points

    LUCK_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = LUCK_DIR / f"L5_sealed_{year}.parquet"
    if out_pq.exists():
        print(f"[Stage 3] {out_pq.name} 已存在，跳过", flush=True)
        return

    t0 = time.time()
    yc = YearCache(year, root=str(REPLAY_DIR))
    gt_tbl = yc.games_table()
    ids = gt_tbl.column("game_id").to_pylist()
    klo = gt_tbl.column("kyoku_lo").to_numpy()
    khi = gt_tbl.column("kyoku_hi").to_numpy()
    status = gt_tbl.column("status").to_numpy()
    n = len(ids)
    err = yc.kyoku_table(["err"]).column("err").to_numpy()
    bad_err = np.add.reduceat((err != 0).astype(np.int64), klo) > 0 if n else np.zeros(0, bool)

    # 匹配 catalog_sealed/games/2025.parquet（规则类型 169 的完整 XML 对局）
    cg = pq.read_table(
        DATA_ROOT / "catalog_sealed" / "games" / f"{year}.parquet",
        columns=["game_id", "rule_type", "rank0", "rank1", "rank2", "rank3", "n_kyoku", "pts0", "pts1", "pts2", "pts3"],
    )
    cid = cg.column("game_id").to_pylist()
    pos = {g: i for i, g in enumerate(cid)}
    ci = np.array([pos.get(g, -1) for g in ids], np.int64)
    have = ci >= 0
    ci0 = np.where(have, ci, 0)
    rule = np.where(have, cg.column("rule_type").to_numpy()[ci0], -1)
    ranks = np.stack([cg.column(f"rank{i}").to_numpy()[ci0] for i in range(4)], axis=1).astype(np.int64) - 1
    cnk = np.where(have, cg.column("n_kyoku").to_numpy()[ci0], -1)
    pts = np.stack([cg.column(f"pts{i}").to_numpy()[ci0] for i in range(4)], axis=1)
    valid_perm = (np.sort(ranks, axis=1) == np.arange(4)).all(axis=1) & have
    keep = (rule == 169) & (status == 0) & (~bad_err) & valid_perm & (cnk == (khi - klo))
    recomputed = ranks_from_points(pts).astype(np.int64)
    rank_mm = int((keep & (recomputed != ranks).any(axis=1)).sum())
    keep &= ~(recomputed != ranks).any(axis=1)
    gt = dict(keep=keep, ranks=np.where(keep[:, None], ranks, 0).astype(np.int8), klo=klo, khi=khi)
    print(
        f"[Stage 3] {year} 对局对齐：tar={n:,}，catalog_sealed={len(cid):,}，规则169且守恒通过 keep={int(keep.sum()):,}（rank_mismatch={rank_mm}）",
        flush=True,
    )

    # 1) G3 小局起止矩阵（GPU）
    g3_npz = LUCK_DIR / f"G3_{year}.npz"
    if g3_npz.exists():
        z = np.load(g3_npz)
        m_start = z["m_start"]
    else:
        print("[Stage 3.1] 计算 G3 开局/终局名次概率矩阵...", flush=True)
        X = _states_from_cache(yc)
        grp = load_grp("G3", cache=True)
        nk_all = X.shape[0]
        m_start = np.empty((nk_all, 4, 4), np.float32)
        for a in range(0, nk_all, 1 << 20):
            m_start[a:a + (1 << 20)] = grp.seat_rank_probs(X[a:a + (1 << 20)], backend="torch", device="cuda").astype(np.float32)
        m_end = np.empty_like(m_start)
        m_end[:-1] = m_start[1:]
        m_end[khi - 1] = terminal_matrix(gt["ranks"])
        np.savez(g3_npz, m_start=m_start, m_end=m_end)
        del m_end, X
        print(f"  G3 完成 ({time.time() - t0:.1f}s)", flush=True)

    # 2) 精确里宝枚举（catalog_sealed/hora/2025.parquet + G3）
    ura_npz = LUCK_DIR / f"ura_G3_{year}.npz"
    if ura_npz.exists():
        zu = np.load(ura_npz)
        ura_rows, ura_L = zu["rows"], zu["L"]
    else:
        print("[Stage 3.2] 精确枚举 2025 封存局里宝修正项...", flush=True)
        lc.CATALOG = DATA_ROOT / "catalog_sealed"
        yd_u = _SealedYearData(year, gt, need_feats=False)
        res_u = URA.ura_year(yd_u, np.ones(yd_u.n_games, bool), gname="G3", procs=6, device="cuda")
        ura_rows, ura_L = res_u["rows"], res_u["L"]
        np.savez(ura_npz, rows=ura_rows, L=ura_L, stats=json.dumps(res_u["stats"]))
        print(f"  ura 完成：{res_u['stats']}", flush=True)

    # 3) GPU L5/main 牌运修正（deal=L4 deal_new=True, draw=L5cb draw_state=L2, ind=L1 ind_new=False）
    apply_npz = LUCK_DIR / f"L5_apply_{year}.npz"
    if apply_npz.exists():
        za = np.load(apply_npz)
        rows_a, deal_L, ind_L, draw_L = za["rows"], za["deal"], za["ind"], za["draw"]
    else:
        print("[Stage 3.3] GPU 推理冻结 L5/main 网络（deal / ind / draw）...", flush=True)
        ndir = DATA_ROOT / "runs" / "luck_big" / "nets" / "L5" / "main"
        draw_net = N3.load_net3(str(ndir / "draw.pt"), "cuda")
        deal_net = N3.load_net3(str(ndir / "deal.pt"), "cuda")
        ind_net = NT.load_net(str(ndir / "ind.pt"), "cuda")
        old_vf = NT.ValueFunction(None, ind_net, None, "cuda", half=True)
        vf = N3.ValueFunction3(draw_net, ind_net, deal_net, level="L2", ind_new=False, deal_new=True, leak=False, device="cuda", old=old_vf)
        yd = _SealedYearData(year, gt, need_feats=True)
        res_a = apply_year3(yd, vf, np.ones(yd.n_games, bool), workers=4, chunk_games=1500, cats=("deal", "ind", "draw"), device="cuda", node_batch=8192)
        st_a = res_a.pop("stats")
        np.savez(apply_npz, stats=json.dumps(st_a), **res_a)
        rows_a, deal_L, ind_L, draw_L = res_a["rows"], res_a["deal"], res_a["ind"], res_a["draw"]
        print(f"  L5 GPU 推理完成：{st_a}", flush=True)

    # 4) 汇总为逐（对局，座位）Parquet（与 L5_main_2024.parquet 逐列完全一致）
    gi = np.searchsorted(klo, rows_a, side="right") - 1
    gidx, first = np.unique(gi, return_index=True)
    ng = len(gidx)
    gpos = np.full(n, -1, np.int64)
    gpos[gidx] = np.arange(ng)

    # 各小局汇总至对局
    Cg = {
        "start": (m_start[klo[gidx]] - 0.25).astype(np.float64),
        "deal": np.add.reduceat(deal_L.astype(np.float64), first, axis=0),
        "ind": np.add.reduceat(ind_L.astype(np.float64), first, axis=0),
        "draw": np.add.reduceat(draw_L.astype(np.float64), first, axis=0),
        "ura": np.zeros((ng, 4, 4), np.float64),
    }
    if len(ura_rows):
        ug = gpos[np.searchsorted(klo, ura_rows, side="right") - 1]
        ok_u = ug >= 0
        np.add.at(Cg["ura"], ug[ok_u], ura_L[ok_u].astype(np.float64))

    ids_sel = np.array(ids, dtype=object)[gidx]
    nk_sel = (khi - klo)[gidx].astype(np.int16)
    rk_sel = (gt["ranks"][gidx] + 1).astype(np.int8)

    cols = {
        "game_id": pa.array(np.repeat(ids_sel, 4), pa.string()),
        "seat": pa.array(np.tile(np.arange(4, dtype=np.int8), ng)),
        "final_rank": pa.array(rk_sel.reshape(-1)),
        "n_kyoku": pa.array(np.repeat(nk_sel, 4)),
    }
    max_zsum = {}
    for c in CATS:
        v = Cg[c].reshape(ng * 4, 4)
        max_zsum[c] = float(np.abs(Cg[c].sum(axis=1)).max())
        for r in range(4):
            cols[f"{c}_r{r + 1}"] = pa.array(v[:, r].astype(np.float32))
    pq.write_table(pa.table(cols), out_pq, compression="zstd")
    print(f"[Stage 3] 导出 {out_pq.name}：{ng:,} 局（{ng * 4:,} 行），四家零和最大误差 {max_zsum}，总用时 {time.time() - t0:.1f}s", flush=True)


# ==============================================================================
# Stage 4: Pre-registered Tests 1, 2, 3
# ==============================================================================
def _write_csv(path: Path, rows: list[dict], check_min_acc: bool = True) -> None:
    if not rows:
        return
    if check_min_acc:
        for r in rows:
            if "n_acc" in r and int(r["n_acc"]) < 20:
                raise RuntimeError(f"隐私红线违规：{path.name} n_acc={r['n_acc']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _boot_mse_diff(y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray, w: np.ndarray, rng: np.random.Generator, B: int = 1000):
    d = (y - p_base) ** 2 - (y - p_cand) ** 2
    pt = float(np.sum(d * w) / np.sum(w))
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    bd = (d[idx] * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    return pt, float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))


def _boot_slope(pred: np.ndarray, y: np.ndarray, w: np.ndarray, rng: np.random.Generator, B: int = 1000):
    def _slp(p, yy, ww):
        wn = ww / np.sum(ww)
        dp = p - np.sum(p * wn)
        dy = yy - np.sum(yy * wn)
        return float(np.sum(dp * dy * wn) / max(float(np.sum(dp * dp * wn)), 1e-12))

    pt = _slp(pred, y, w)
    n = len(y)
    idx = rng.integers(0, n, size=(B, n))
    vals = [_slp(pred[s], y[s], w[s]) for s in idx]
    return pt, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _extract_csr(df: pl.DataFrame, w: np.ndarray):
    aids = df["account_id"].to_numpy().astype(np.int64)
    rk = df["final_rank"].to_numpy().astype(np.int64)
    L4 = np.column_stack([df[f"L_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
    y = w[rk - 1]
    L = L4 @ w
    c = y - L
    dan = df["dan"].to_numpy().astype(np.float64)
    rate = df["rate"].to_numpy().astype(np.float64)
    chg = np.flatnonzero(np.r_[True, aids[1:] != aids[:-1], True])
    u_aids = aids[chg[:-1]]
    return u_aids, chg.astype(np.int64), y, L, c, dan, rate, rk


def stage4_eval() -> None:
    from riichiskill.account.basic import segment_moments
    from riichiskill.account.checks import group_z, identity_statistics, pregame_features, predictability_test
    from riichiskill.account.cs import asymp_cs_scan, asymp_rho
    from riichiskill.account.hier import fit_hier_normal
    from riichiskill.tiles import MJAI_NAMES

    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261206)

    # ---- Test 1A: Replay conservation, uniformity, & CORE-1 3p-ura verification ----
    t3p = MJAI_NAMES.index("3p")
    replay_rows = []
    ura3p_rows = []
    for yr in (2025, 2026):
        chk_p = REPLAY_DIR / "checks" / f"{yr}.npz"
        if not chk_p.exists():
            continue
        z = np.load(chk_p)
        sm = json.loads(str(z["summary"]))
        acc = z["acc"]  # (3, 225, 37) = (O, E, V)
        O, E, V = acc[0], acc[1], acc[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            zv = np.where(V >= 5.0, (O - E) / np.sqrt(V), np.nan)
        ok = np.isfinite(zv)
        z_std = float(np.std(zv[ok], ddof=1))
        err_rate = (sm["parse_err"] + sm["engine_err"]) / max(sm["games"], 1) * 100.0
        replay_rows.append(dict(
            year=yr, games=sm["games"], ok=sm["ok"],
            parse_err=sm["parse_err"], engine_err=sm["engine_err"],
            err_rate_pct=round(err_rate, 5),
            n_valid_cells=int(ok.sum()),
            coarse_z_mean=round(float(np.mean(zv[ok])), 4),
            coarse_z_std=round(z_std, 4),
            pass_err=(err_rate < 0.05),
            pass_zstd=(0.95 <= z_std <= 1.05),
        ))
        # CORE-1 遗留三筒里宝复核：kind == 4 (cells 180..224), tile == 3p
        O_u = float(O[180:225, t3p].sum())
        E_u = float(E[180:225, t3p].sum())
        V_u = float(V[180:225, t3p].sum())
        z_u = (O_u - E_u) / math.sqrt(max(V_u, 1e-12))
        rel_diff = (O_u - E_u) / max(E_u, 1e-12) * 100.0
        ura3p_rows.append(dict(
            year=yr, tile="3p", observed=round(O_u, 1), expected=round(E_u, 1),
            rel_diff_pct=round(rel_diff, 3), z_score=round(z_u, 3),
            pass_within_3z=(abs(z_u) < 3.0),
        ))
        print(f"[检验一·重放] {yr}: games={sm['games']:,}, err={err_rate:.5f}%, z_std={z_std:.4f} | 里宝三筒 rel={rel_diff:+.3f}%, z={z_u:+.2f}", flush=True)

    # ---- Test 1B: L5 Luck Correction Variance Ratio, Zero-Mean, Orthogonality (2025) ----
    dc25 = pl.read_parquet(LUCK_DIR / "L5_sealed_2025.parquet")
    ds25 = pl.read_parquet(DATA_ROOT / "catalog_sealed" / "seats" / "2025.parquet", columns=["game_id", "date", "seat", "account_id", "dan", "rate"])
    j25 = dc25.join(ds25, on=["game_id", "seat"], how="inner")
    assert j25.height == dc25.height, f"2025 座位对齐行数不符：{j25.height} vs {dc25.height}"

    luck_rows = []
    ng25 = j25.height // 4
    rk25 = j25["final_rank"].to_numpy().astype(np.int64)
    for mkey, (mcn, w, _) in METRICS.items():
        y = w[rk25 - 1]
        cat_v = {}
        for c in CATS:
            L4c = np.column_stack([j25[f"{c}_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
            cat_v[c] = L4c @ w
        L_tot = sum(cat_v.values())
        cor = y - L_tot
        vr = float(np.var(cor, ddof=1) / np.var(y, ddof=1))
        # 100-block jackknife SE on games
        y_g = y.reshape(ng25, 4)
        c_g = cor.reshape(ng25, 4)
        blk = np.array_split(np.arange(ng25), 100)
        sy2 = float(np.sum((y_g - y_g.mean()) ** 2))
        sc2 = float(np.sum((c_g - c_g.mean()) ** 2))
        jk_vrs = []
        for idx_b in blk:
            by = float(np.sum((y_g[idx_b] - y_g.mean()) ** 2))
            bc = float(np.sum((c_g[idx_b] - c_g.mean()) ** 2))
            jk_vrs.append((sc2 - bc) / (sy2 - by))
        vr_se = float(math.sqrt(99.0 / 100.0 * sum((v - np.mean(jk_vrs)) ** 2 for v in jk_vrs)))
        # Cross-category correlations & zero-mean z
        max_corr = 0.0
        max_z = 0.0
        z_by_c = {}
        for i, c1 in enumerate(CATS):
            v1 = cat_v[c1]
            z1 = float(v1.mean() / (v1.std(ddof=1) / math.sqrt(len(v1)))) if v1.std(ddof=1) > 0 else 0.0
            z_by_c[c1] = round(z1, 3)
            max_z = max(max_z, abs(z1))
            for c2 in CATS[i + 1:]:
                v2 = cat_v[c2]
                if v1.std() > 0 and v2.std() > 0:
                    max_corr = max(max_corr, abs(float(np.corrcoef(v1, v2)[0, 1])))
        lo_t, hi_t = {"avg_rank": (0.48, 0.54), "7dan_pt": (0.49, 0.55), "10dan_pt": (0.50, 0.56)}[mkey]
        luck_rows.append(dict(
            year=2025, metric=mkey, metric_cn=mcn, n_games=ng25, n_seats=int(j25.height),
            var_raw=round(float(np.var(y, ddof=1)), 4),
            var_corr=round(float(np.var(cor, ddof=1)), 4),
            var_ratio=round(vr, 4), vr_se=round(vr_se, 5),
            var_reduction_pct=round((1.0 - vr) * 100.0, 2),
            max_cat_z=round(max_z, 3), max_cat_corr=round(max_corr, 5),
            z_by_cat=json.dumps(z_by_c),
            pass_vr=(lo_t <= vr <= hi_t),
            pass_orth=(max_z < 3.0 and max_corr < 0.01),
        ))
        print(f"[检验一·L5降噪] 2025 {mcn}: VR={vr:.4f} ± {vr_se:.4f} (降噪 {(1-vr)*100:.2f}%), max_z={max_z:.2f}, max_corr={max_corr:.5f}", flush=True)

    # ---- Prepare 2023–2024 historical (L5) and 2025 sealed (L5) sorted by (account_id, date, game_id) ----
    cdir = DATA_ROOT / "runs" / "luck_big" / "corrections"
    sdir = DATA_ROOT / "catalog" / "seats"
    dfs2324 = []
    for yr in (2023, 2024):
        dc = pl.read_parquet(cdir / f"L5_main_{yr}.parquet")
        ds = pl.read_parquet(sdir / f"{yr}.parquet", columns=["game_id", "date", "seat", "account_id", "dan", "rate"])
        dfs2324.append(dc.join(ds, on=["game_id", "seat"], how="inner"))
    r_exprs = [sum(pl.col(f"{c}_r{r}") for c in CATS).alias(f"L_r{r}") for r in range(1, 5)]
    df2324 = pl.concat(dfs2324).sort(["account_id", "date", "game_id"]).select(["account_id", "date", "game_id", "final_rank", "dan", "rate"] + r_exprs)
    df25 = j25.sort(["account_id", "date", "game_id"]).select(["account_id", "date", "game_id", "final_rank", "dan", "rate"] + r_exprs)

    # ---- Test 1C: Pregame unpredictability & Theorem 6 martingale identities on 2025 ----
    unpred_rows = []
    for mkey in ("7dan_pt", "avg_rank"):
        mcn, w, _ = METRICS[mkey]
        u25, off25, y25, L25, c25, dan25, rate25, _ = _extract_csr(df25, w)
        X25, valid25 = pregame_features(y25, c25, dan25, off25, n_min=20)
        n25 = np.diff(off25)
        aid_row = np.repeat(u25, n25)
        pr = predictability_test(L25, X25, valid25, off25, seed=2026)
        unpred_rows.append(dict(
            metric=mkey, metric_cn=mcn, test="pregame_predictability_2025",
            n_seats=int(pr["n_test_rows"]), n_acc=int(len(np.unique(aid_row[valid25]))),
            stat1_name="R2_oos", stat1_val=round(pr["r2_oos"], 6),
            stat2_name="z_improve", stat2_val=round(pr["z_improve"], 3),
            pass_flag=(pr["r2_oos"] <= 0.0005 and abs(pr["z_improve"]) < 2.5),
        ))
        print(f"[检验一·不可预测] 2025 {mcn}: test_seats={pr['n_test_rows']:,}, R²_oos={pr['r2_oos']:.6f}, z_improve={pr['z_improve']:+.2f}", flush=True)

        # Theorem 6 two identities (first-50-game median split → games 51+)
        eligible = np.flatnonzero(n25 >= 60)
        if len(eligible) >= 40:
            first50 = np.array([y25[off25[i]:off25[i] + 50].mean() for i in eligible])
            med50 = float(np.median(first50))
            for gname, sel_e in (("first50_low", eligible[first50 <= med50]), ("first50_high", eligible[first50 > med50])):
                sl_L = np.concatenate([L25[off25[i] + 50:off25[i + 1]] for i in sel_e])
                sl_off = np.r_[0, np.cumsum([n25[i] - 50 for i in sel_e])].astype(np.int64)
                S_arr, Q_arr = identity_statistics(sl_L, sl_off)
                all_m = np.ones(len(S_arr), bool)
                zs = group_z(S_arr, all_m)
                zq = group_z(Q_arr, all_m)
                unpred_rows.append(dict(
                    metric=mkey, metric_cn=mcn, test=f"thm6_{gname}",
                    n_seats=int(len(sl_L)), n_acc=int(len(sel_e)),
                    stat1_name="z_sumL", stat1_val=round(zs["z"], 3),
                    stat2_name="z_quad", stat2_val=round(zq["z"], 3),
                    pass_flag=(abs(zs["z"]) < 2.5 and abs(zq["z"]) < 2.5),
                ))

    # ---- Test 2 & Test 3: Out-of-time horse race (2023–2024 L5 → 2025 real uncorrected & referee) ----
    # Pregame max dan (2009–2024) for dan-group monotonicity on 2025
    lfs_pre = [pl.scan_parquet(sdir / f"{yr}.parquet").select(["account_id", "dan"]) for yr in range(2009, 2025)]
    pre_dan = pl.concat(lfs_pre).group_by("account_id").agg(pl.col("dan").max().alias("pre_max_dan")).collect()

    race_rows = []
    boot_rows = []
    calib_rows = []
    pair_rows = []
    dangrp_rows = []

    for mkey in ("7dan_pt", "avg_rank"):
        mcn, w, higher_better = METRICS[mkey]
        u1, off1, y1, L1, c1, dan1, rate1, rk1 = _extract_csr(df2324, w)
        u2, off2, y2, L2, c2, dan2, rate2, rk2 = _extract_csr(df25, w)

        n1, my1, ssy1 = segment_moments(y1, off1)
        _, mc1, ssc1 = segment_moments(c1, off1)
        hy1 = fit_hier_normal(n1, my1, ssy1)
        hc1 = fit_hier_normal(n1, mc1, ssc1)

        n2, my2, ssy2 = segment_moments(y2, off2)
        _, mc2, ssc2 = segment_moments(c2, off2)
        hy2 = fit_hier_normal(n2, my2, ssy2)
        hc2 = fit_hier_normal(n2, mc2, ssc2)
        s2_fut_raw = float(ssy2[n2 >= 2].sum() / (n2[n2 >= 2] - 1).sum())
        s2_fut_cor = float(ssc2[n2 >= 2].sum() / (n2[n2 >= 2] - 1).sum())

        # Pregame dan group check on 2025 (accounts with >= 50 games in 2025)
        g25 = pl.DataFrame({
            "account_id": u2, "n25": n2, "raw25": my2, "cor25": mc2, "cor_eb25": hc2.post_mean,
        }).join(pre_dan, on="account_id", how="inner").filter(pl.col("n25") >= 50)
        for glab, cond in (
            ("赛前仅七段(max=16)", pl.col("pre_max_dan") == 16),
            ("赛前到过八段(max=17)", pl.col("pre_max_dan") == 17),
            ("赛前到过九段(max=18)", pl.col("pre_max_dan") == 18),
            ("赛前到过十段/天凤位(max≥19)", pl.col("pre_max_dan") >= 19),
        ):
            sg = g25.filter(cond)
            if sg.height >= 20:
                dangrp_rows.append(dict(
                    metric=mkey, metric_cn=mcn, pregame_group=glab, n_acc=int(sg.height),
                    mean_n25=round(float(sg["n25"].mean()), 1),
                    raw25_mean=round(float(sg["raw25"].mean()), 4),
                    cor25_mean=round(float(sg["cor25"].mean()), 4),
                    cor_eb25_mean=round(float(sg["cor_eb25"].mean()), 4),
                    cor_eb25_sd=round(float(sg["cor_eb25"].std()), 4),
                ))

        # 2024 end dan, end rate, stable dan, CS widths
        last_idx = off1[1:] - 1
        end_dan1 = dan1[last_idx]
        end_rate1 = rate1[last_idx]
        sdan1 = np.full(len(u1), np.nan)
        for i in range(len(u1)):
            rseg = rk1[off1[i]:off1[i + 1]]
            n4 = int(np.sum(rseg == 4))
            if n4 > 0:
                sdan1[i] = (6.0 * int(np.sum(rseg == 1)) + 3.0 * int(np.sum(rseg == 2))) / n4 - 2.0

        sd_y1 = float(y1.std(ddof=0))
        sd_c1 = float(c1.std(ddof=0))
        lo_cy, hi_cy, _ = asymp_cs_scan(y1, off1, asymp_rho(500.0, sd_y1, 0.05), 0.05, 30, np.zeros(len(y1)))
        lo_cc, hi_cc, _ = asymp_cs_scan(c1, off1, asymp_rho(500.0, sd_c1, 0.05), 0.05, 30, np.zeros(len(c1)))

        t1 = pl.DataFrame({
            "account_id": u1, "n_hist": n1, "end_dan": end_dan1, "end_rate": end_rate1, "stable_dan": sdan1,
            "raw_mean": my1, "corr_mean": mc1,
            "raw_eb": hy1.post_mean, "raw_eb_sd": hy1.post_sd,
            "corr_eb": hc1.post_mean, "corr_eb_sd": hc1.post_sd,
            "cs_w_raw": hi_cy - lo_cy, "cs_w_cor": hi_cc - lo_cc,
        })
        t2 = pl.DataFrame({"account_id": u2, "n_fut": n2, "fut_raw": my2, "fut_corr": mc2})
        joined = t1.join(t2, on="account_id", how="inner")

        for min_h, min_f in ((100, 50), (200, 100), (500, 100), (500, 200)):
            sub = joined.filter((pl.col("n_hist") >= min_h) & (pl.col("n_fut") >= min_f))
            if sub.height < 20:
                continue
            nf = sub["n_fut"].to_numpy().astype(np.float64)
            wt = nf / nf.sum()
            yr = sub["fut_raw"].to_numpy()
            yc_ = sub["fut_corr"].to_numpy()
            cs_ratio = float(np.nanmedian(sub["cs_w_cor"].to_numpy() / sub["cs_w_raw"].to_numpy()))

            preds_store_r: dict[str, np.ndarray] = {}
            preds_store_c: dict[str, np.ndarray] = {}
            for mname, col, sd_col, same_scale in (
                ("2024末段位(线性校准)", "end_dan", None, False),
                ("2024末R值(线性校准)", "end_rate", None, False),
                ("2023-24安定段位(线性校准)", "stable_dan", None, False),
                ("2023-24原始均分", "raw_mean", None, True),
                ("2023-24修正均分(L5)", "corr_mean", None, True),
                ("2023-24原始层级后验", "raw_eb", "raw_eb_sd", True),
                ("2023-24牌运修正层级后验(L5)", "corr_eb", "corr_eb_sd", True),
            ):
                x = sub[col].to_numpy().astype(np.float64)
                ok = np.isfinite(x)
                xv, yrv, ycv, wv, nfv = x[ok], yr[ok], yc_[ok], wt[ok], nf[ok]
                wv = wv / wv.sum()
                r_raw = float(np.corrcoef(xv, yrv)[0, 1])
                r_cor = float(np.corrcoef(xv, ycv)[0, 1])
                if (not same_scale) and (not higher_better):
                    r_raw, r_cor = -r_raw, -r_cor

                if same_scale:
                    pr_r, pr_c = xv, xv
                else:
                    pr_r, pr_c = np.empty_like(xv), np.empty_like(xv)
                    for fo in (0, 1):
                        tr_m = (np.arange(len(xv)) & 1) != fo
                        te_m = ~tr_m
                        A_tr = np.column_stack([np.ones(tr_m.sum()), xv[tr_m]])
                        A_te = np.column_stack([np.ones(te_m.sum()), xv[te_m]])
                        b_r, *_ = np.linalg.lstsq(A_tr * np.sqrt(wv[tr_m])[:, None], yrv[tr_m] * np.sqrt(wv[tr_m]), rcond=None)
                        b_c, *_ = np.linalg.lstsq(A_tr * np.sqrt(wv[tr_m])[:, None], ycv[tr_m] * np.sqrt(wv[tr_m]), rcond=None)
                        pr_r[te_m] = A_te @ b_r
                        pr_c[te_m] = A_te @ b_c
                if ok.all():
                    preds_store_r[col] = pr_r
                    preds_store_c[col] = pr_c

                mse_raw = float(np.sum(wv * (yrv - pr_r) ** 2))
                mse_cor = float(np.sum(wv * (ycv - pr_c) ** 2))
                race_rows.append(dict(
                    metric=mkey, metric_cn=mcn, min_hist=min_h, min_fut=min_f, n_acc=int(ok.sum()),
                    method=mname,
                    corr_fut_raw=round(r_raw, 4), corr_fut_corr=round(r_cor, 4),
                    wmse_fut_raw=round(mse_raw, 4), wmse_fut_corr=round(mse_cor, 4),
                    cs_width_ratio=(round(cs_ratio, 4) if col == "corr_eb" else ""),
                ))

                # Test 3A: Interval coverage & slope for raw_eb and corr_eb
                if sd_col is not None:
                    sdv = sub[sd_col].to_numpy()[ok]
                    for tname, yy, s2f in (("uncorrected_real", yrv, s2_fut_raw), ("corrected_referee", ycv, s2_fut_cor)):
                        tot_sd = np.sqrt(sdv ** 2 + s2f / nfv)
                        c80 = float(np.mean(np.abs(yy - xv) <= Z80 * tot_sd))
                        c95 = float(np.mean(np.abs(yy - xv) <= Z95 * tot_sd))
                        slp, slo, shi = _boot_slope(xv, yy, nfv, rng)
                        calib_rows.append(dict(
                            metric=mkey, metric_cn=mcn, min_hist=min_h, min_fut=min_f, n_acc=int(ok.sum()),
                            target=tname, model=col,
                            cov80=round(c80, 4), cov95=round(c95, 4),
                            slope=round(slp, 3), slope_ci=f"[{slo:.3f}, {shi:.3f}]",
                            pass_cov80=(0.75 <= c80 <= 0.85), pass_cov95=(0.90 <= c95 <= 0.98),
                            pass_slope_incl_1=(slo <= 1.0 <= shi),
                        ))

            # Bootstrap MSE diffs: corr_eb vs each baseline
            for bcol, bname in (("raw_eb", "原始层级后验"), ("stable_dan", "安定段位"), ("end_rate", "2024末R值"), ("end_dan", "2024末段位")):
                if bcol in preds_store_r and "corr_eb" in preds_store_r:
                    d_r, lo_r, hi_r = _boot_mse_diff(yr, preds_store_r[bcol], preds_store_r["corr_eb"], nf, rng)
                    d_c, lo_c, hi_c = _boot_mse_diff(yc_, preds_store_c[bcol], preds_store_c["corr_eb"], nf, rng)
                    boot_rows.append(dict(
                        metric=mkey, metric_cn=mcn, min_hist=min_h, min_fut=min_f, n_acc=int(sub.height),
                        baseline=bname,
                        diff_raw=round(d_r, 4), ci_raw=f"[{lo_r:+.4f}, {hi_r:+.4f}]", pass_raw=(d_r > 0 and lo_r > 0),
                        diff_corr=round(d_c, 4), ci_corr=f"[{lo_c:+.4f}, {hi_c:+.4f}]", pass_corr=(d_c > 0 and lo_c > 0),
                    ))

            # Test 3B: Pairwise calibration on corr_eb
            pm = sub["corr_eb"].to_numpy()
            psd = sub["corr_eb_sd"].to_numpy()
            sign_dir = 1.0 if higher_better else -1.0
            n_s = len(pm)
            n_pairs = min(60000, n_s * (n_s - 1) // 2)
            ia = rng.integers(0, n_s, size=n_pairs)
            ib = rng.integers(0, n_s, size=n_pairs)
            mne = ia != ib
            ia, ib = ia[mne], ib[mne]
            swap = sign_dir * (pm[ia] - pm[ib]) < 0
            ia2, ib2 = np.where(swap, ib, ia), np.where(swap, ia, ib)
            dm = sign_dir * (pm[ia2] - pm[ib2])
            acc_f20 = np.arange(n_s) % 20
            for tname, yy, s2f in (("uncorrected_real", yr, s2_fut_raw), ("corrected_referee", yc_, s2_fut_cor)):
                sd_p = np.sqrt(psd[ia2] ** 2 + psd[ib2] ** 2 + s2f / nf[ia2] + s2f / nf[ib2])
                p_pred = stats.norm.cdf(dm / np.maximum(sd_p, 1e-9))
                won = (sign_dir * (yy[ia2] - yy[ib2]) > 0).astype(np.float64) + 0.5 * (yy[ia2] == yy[ib2]).astype(np.float64)
                for bname, mask in (("pred_ge_0.70", p_pred >= 0.70), ("pred_ge_0.60", p_pred >= 0.60), ("all_pairs", np.ones(len(p_pred), bool))):
                    cnt = int(mask.sum())
                    if cnt < 100:
                        continue
                    mp_v, ma_v = float(p_pred[mask].mean()), float(won[mask].mean())
                    jk = []
                    for ff in range(20):
                        mf = mask & (acc_f20[ia2] != ff) & (acc_f20[ib2] != ff)
                        if mf.sum() >= 20:
                            jk.append(float(won[mf].mean() - p_pred[mf].mean()))
                    se = float(math.sqrt(19.0 / 20.0 * sum((v - np.mean(jk)) ** 2 for v in jk)))
                    z_pa = (ma_v - mp_v) / max(se, 1e-9)
                    pair_rows.append(dict(
                        metric=mkey, metric_cn=mcn, min_hist=min_h, min_fut=min_f, n_acc=n_s,
                        target=tname, bin=bname, n_pairs=cnt,
                        pred_prob=round(mp_v, 4), actual_win=round(ma_v, 4),
                        diff=round(ma_v - mp_v, 4), se_jackknife=round(se, 4), z=round(z_pa, 2),
                        pass_within_2se=(abs(z_pa) <= 2.0),
                    ))

            if mkey == "7dan_pt" and (min_h, min_f) in ((200, 100), (500, 100)):
                r_raw_eb = next(r for r in race_rows if r["metric"] == mkey and r["min_hist"] == min_h and r["min_fut"] == min_f and r["method"] == "2023-24原始层级后验")
                r_cor_eb = next(r for r in race_rows if r["metric"] == mkey and r["min_hist"] == min_h and r["min_fut"] == min_f and r["method"] == "2023-24牌运修正层级后验(L5)")
                b_raw = next(b for b in boot_rows if b["metric"] == mkey and b["min_hist"] == min_h and b["min_fut"] == min_f and b["baseline"] == "原始层级后验")
                print(
                    f"[检验二·赛马] 7dan_pt ({min_h},{min_f}) n={sub.height}: "
                    f"wMSE raw_eb={r_raw_eb['wmse_fut_raw']:.2f} → L5_eb={r_cor_eb['wmse_fut_raw']:.2f} "
                    f"(diff={b_raw['diff_raw']:+.2f} {b_raw['ci_raw']}, pass={b_raw['pass_raw']}) | "
                    f"corr raw={r_raw_eb['corr_fut_raw']:.3f} → L5={r_cor_eb['corr_fut_raw']:.3f} (referee {r_cor_eb['corr_fut_corr']:.3f}) | "
                    f"CS_ratio={cs_ratio:.3f}",
                    flush=True,
                )

    _write_csv(RES_DIR / "test1_replay_calib.csv", replay_rows, check_min_acc=False)
    _write_csv(RES_DIR / "test1_ura3p_check.csv", ura3p_rows, check_min_acc=False)
    _write_csv(RES_DIR / "test1_luck_metrics.csv", luck_rows, check_min_acc=False)
    _write_csv(RES_DIR / "test1_unpredictability.csv", unpred_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test2_account_race.csv", race_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test2_race_bootstrap.csv", boot_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test2_pregame_dan_groups.csv", dangrp_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test3_interval_calib.csv", calib_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test3_pairwise_calib.csv", pair_rows, check_min_acc=True)

    summary = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_eval_sec=round(time.time() - t0, 1),
        replay=replay_rows,
        ura3p=ura3p_rows,
        luck=luck_rows,
        unpred=unpred_rows,
        dangrp=dangrp_rows,
        race_boot=boot_rows,
        calib=calib_rows,
        pair=pair_rows,
    )
    (RES_DIR / "exam_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage 4] 天凤 2025–2026 封存盲测全部汇总完成，用时 {time.time() - t0:.1f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "replay", "feats", "luck", "eval"], default="all")
    a = ap.parse_args()
    verify_manifest()
    if a.stage in ("all", "replay"):
        stage1_replay((2025, 2026))
    if a.stage in ("all", "feats"):
        stage2_feats(2025, procs=6)
    if a.stage in ("all", "luck"):
        stage3_luck_l5(2025)
    if a.stage in ("all", "eval"):
        stage4_eval()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
