# -*- coding: utf-8 -*-
"""DOC-4-MS / ACC-4-MS：雀魂 2025–2026 封存盲测一次性评估流水线（天凤严格不触碰）。

硬红线：
  1. 启动即校验冻结承诺清单 results/freeze/majsoul_sha256_manifest.txt，任一文件缺失或哈希不符立即中止。
  2. [Redacted for the public release: the names of the sealed source files]
     [Redacted for the public release: a note on a mislabelled source file]
  3. 中间产物全部写入隔离目录 ~/riichiskill/ms/sealed_2025_2026/，只读访问 2019–2024 模型/参数/目录。
  4. 绝不向屏幕、日志或任何项目文件打印昵称、账号编号或个体估计值；results/sealed_ms/ 每格账号数 >= 20。

阶段（全部可断点续跑，--stage all 顺序跑完）：
  catalog -> replay -> feats -> luck -> eval
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
MS_ORIG = HOME / "riichiskill" / "ms"
SEALED = MS_ORIG / "sealed_2025_2026"
RES_DIR = ROOT / "results" / "sealed_ms"
PROG_FILE = ROOT / "progress" / "ACC-4-MS.txt"
MANIFEST = ROOT / "results" / "freeze" / "majsoul_sha256_manifest.txt"

# 授权封存包（按先小后大排序，尽快出前两个包信号并全程断点保护）
ALLOWED_PACKS: tuple[tuple[str, int], ...] = (
    ("throne", 2026),
    ("jade", 2026),
    ("jade", 2025),
)
ALLOWED_SET = set(ALLOWED_PACKS)

WT_THRONE = np.array([135.0, 65.0, -5.0, -240.0], dtype=np.float64)
WT_JADE = np.array([125.0, 60.0, -5.0, -195.0], dtype=np.float64)
WT_RANK = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)


def note(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    PROG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PROG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def verify_freeze_manifest() -> str:
    """开封前强制校验 DOC-4-MS SHA-256 承诺清单。"""
    if not MANIFEST.exists():
        raise SystemExit(f"中止：冻结承诺清单不存在：{MANIFEST}（必须先运行 freeze_majsoul.py --freeze）")
    checked = 0
    manifest_sha = ""
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("# manifest_body_sha256:"):
            manifest_sha = s.split(":", 1)[1].strip()
            continue
        if not s or s.startswith("#"):
            continue
        sha, size_s, tag, rel = s.split("\t")
        p = Path(rel) if rel.startswith("/") else (ROOT / rel)
        if not p.exists():
            raise SystemExit(f"中止：冻结文件缺失 {tag} -> {p}")
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while True:
                b = f.read(1024 * 1024)
                if not b:
                    break
                h.update(b)
        if h.hexdigest() != sha or str(p.stat().st_size) != size_s:
            raise SystemExit(f"中止：冻结文件被修改 {tag} -> {p}")
        checked += 1
    if checked < 25:
        raise SystemExit(f"中止：冻结清单条目异常少（checked={checked}）")
    note(f"冻结清单核验通过：{checked} 个文件 100% 匹配（manifest_sha256={manifest_sha[:16]}...）")
    return manifest_sha


def authorize_sealed_majsoul_only() -> dict:
    """仅在本进程内放行三个已授权雀魂封存包，并把所有写路径重定向到 ~/riichiskill/ms/sealed_2025_2026/。
    先缓存 2019–2024 只读冻结统计（MS-4 起家素点均值、MS-5 起家常数）再切换 RUN 目录。
    """
    from riichiskill.feats import reader as FR
    from riichiskill.ms.catalog import tario as CT
    from riichiskill.ms.luck import b5analysis as B5A
    from riichiskill.ms.luck import b5common as C5
    from riichiskill.ms.luck import common as C4
    from riichiskill.ms.luck import export as E4
    from riichiskill.ms.replay import common as RM
    from riichiskill.ms.replay import pack as RP
    from riichiskill.replay import cache as RC
    from riichiskill.replay import consts as RCON

    # 1. 先从只读的 2019–2024 目录读出冻结的起家常数（零接触 2025/2026）
    frozen_start_pts_ms4 = E4.start_pts_means().copy()
    frozen_start_const_ms5 = B5A.start_constants(force=False)
    frozen_b1_coef = json.loads((MS_ORIG / "runs" / "ms5" / "corrections" / "B1_coefficients.json").read_text(encoding="utf-8"))

    # 2. 严格白名单放行三个雀魂封存包（拒绝 throne-2025 与全部天凤包）
    def _checked_require_open(path: str) -> tuple[str, int]:
        room, year = CT.parse_tar_name(path)
        if (room, year) in ALLOWED_SET or (2019 <= year <= 2024):
            return room, year
        raise CT.SealedDataError(f"拒绝未授权包：{room}-{year}")

    CT.require_open = _checked_require_open

    orig_parse_pack = RP.parse_pack_name

    def _checked_parse_pack(path: str) -> tuple[str, int]:
        m = RP._NAME_RE.fullmatch(os.path.basename(path))
        if m is None:
            raise RP.SealedDataError(f"不是雀魂包：{os.path.basename(path)}")
        room, year = m.group(1), int(m.group(2))
        if (room, year) in ALLOWED_SET or (2019 <= year <= 2024):
            return room, year
        raise RP.SealedDataError(f"拒绝未授权包：{room}-{year}")

    def _checked_pack_path(room: str, year: int, root: str | None = None) -> str:
        y = int(year)
        if (room, y) in ALLOWED_SET or (room in RP.ROOMS and 2019 <= y <= 2024):
            return os.path.join(root or RP.RAW_ROOT, f"{room}-{y}.tar")  # [Redacted for the public release: source file naming]
        raise RP.SealedDataError(f"拒绝未授权包：{room}-{y}")

    RP.MAX_YEAR = 2026
    RP.parse_pack_name = _checked_parse_pack
    RP.pack_path = _checked_pack_path
    RCON.MAX_YEAR = 2026
    RC.MAX_YEAR = 2026
    FR.MAX_YEAR = 2026

    # 3. 隔离全部封存写入路径（2019–2024 原始目录 100% 只读）
    SEALED.mkdir(parents=True, exist_ok=True)
    C4.CATALOG = SEALED / "catalog"
    C4.A_REPLAY = SEALED / "replay_a"
    C4.A_FEATS = SEALED / "feats_a"
    C4.RUN = SEALED / "ms4"
    C4.PROGRESS = PROG_FILE

    C5.CATALOG = SEALED / "catalog"
    C5.B_REPLAY = SEALED / "replay_b"
    C5.B_FEATS = SEALED / "feats_b"
    C5.RUN = SEALED / "ms5"
    C5.PROGRESS = PROG_FILE
    # C5.NETS_FT2 与 C5.NETS_PTS1 保持指向冻结的 2019–2024 MS-4 网络！
    RM.CACHE_ROOT = str(SEALED / "replay_a")
    RM.CACHE_ROOT_B = str(SEALED / "replay_b")

    return dict(
        start_pts_ms4=frozen_start_pts_ms4,
        start_const_ms5=frozen_start_const_ms5,
        b1_coef=frozen_b1_coef,
    )


# ---------------------------------------------------------------------------------------------------------------
# 阶段 1：目录库（复用 MS-1 build_tar + 2019–2024 只读 accounts.parquet）
# ---------------------------------------------------------------------------------------------------------------
def stage_catalog(procs: int = 3) -> dict:
    from riichiskill.ms.catalog import build as CB
    from riichiskill.ms.catalog import consts as CC

    cat_dir = str(SEALED / "catalog")
    reg_path = str(MS_ORIG / "catalog" / "accounts.parquet")
    jobs = [{"room": r, "year": y, "out_dir": cat_dir, "limit": None} for r, y in ALLOWED_PACKS]
    note(f"[1/5 catalog] 开始建封存目录库（3 个包，进程 {procs}，只读关联 2019–2024 账号表）")
    t0 = time.time()
    ctx = mp.get_context("fork")
    stats = {}
    with ctx.Pool(min(procs, len(jobs)), initializer=CB.init_worker, initargs=(reg_path,)) as pool:
        for st in pool.imap_unordered(CB.build_tar, jobs):
            tag = f"{st['room']}-{st['year']}"
            flag = "跳过（已完成）" if st.get("skipped") else f"完成（{st['seconds']} 秒）"
            note(f"  catalog {tag}: {flag}｜对局 {st['members']:,}，座位行 {st['seat_rows']:,}，小局行 {st['kyoku_rows']:,}")
            stats[tag] = st

    # 统计每个包的新/旧格式分布与老账号返回比例
    fmt_summary = {}
    for r, y in ALLOWED_PACKS:
        tag = f"{r}-{y}"
        g = pl.read_parquet(SEALED / "catalog" / "games" / f"{tag}.parquet", columns=["fmt", "players", "parse_note"])
        s = pl.read_parquet(SEALED / "catalog" / "seats" / f"{tag}.parquet", columns=["account_id"])
        n_new = int((g["fmt"] == CC.FMT_NEW).sum())
        n_old = int((g["fmt"] == CC.FMT_OLD).sum())
        n_mix = int((g["fmt"] == CC.FMT_MIXED).sum())
        n_ret = int((s["account_id"] >= 0).sum())
        n_seats = int(s.height)
        fmt_summary[tag] = dict(
            games=int(g.height),
            fmt_new=n_new,
            fmt_old=n_old,
            fmt_mixed=n_mix,
            seats=n_seats,
            returning_seats=n_ret,
            returning_share=round(n_ret / max(n_seats, 1), 4),
        )
        note(
            f"  format {tag}: 总 {g.height:,}（新格式 A={n_new:,}，旧格式 B={n_old:,}，混合={n_mix:,}）；"
            f"老账号座位 {n_ret:,}/{n_seats:,} ({n_ret / max(n_seats, 1):.1%})"
        )
    (SEALED / "catalog_summary.json").write_text(json.dumps(fmt_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    note(f"[1/5 catalog] 结束，用时 {time.time() - t0:.1f} 秒")
    return fmt_summary


# ---------------------------------------------------------------------------------------------------------------
# 阶段 2：重放与守恒/均匀性核对（复用 MS-2 run_pack，按格式自动分流）
# ---------------------------------------------------------------------------------------------------------------
def _replay_worker(job: tuple[str, int, str]) -> dict:
    from riichiskill.ms.replay import store as ST
    from riichiskill.ms.replay.run import run_pack

    room, year, fmt = job
    cache_root = str(SEALED / ("replay_a" if fmt == "A" else "replay_b"))
    chk_dir = SEALED / ("checks_a" if fmt == "A" else "checks_b")
    chk_dir.mkdir(parents=True, exist_ok=True)
    js_path = chk_dir / f"{room}-{year}.json"
    npz_path = chk_dir / f"{room}-{year}.npz"
    if js_path.exists() and ST.cache_done(room, year, cache_root):
        return dict(room=room, year=year, fmt=fmt, skipped=True, scalar=json.loads(js_path.read_text(encoding="utf-8")))

    w = ST.MsCacheWriter(room, year, cache_root)
    res = run_pack(room, year, check=2, writer=w, acc=True, fmt=fmt, progress=lambda m: note(f"  replay[{fmt}] {m}"))
    arrays = ("acc", "nc", "errcnt", "type_counts", "result_counts", "flag_counts", "parse_flag_counts", "first_err_games", "cls_counts", "n_mode")
    np.savez_compressed(str(npz_path) + ".tmp.npz", **{k: res[k] for k in arrays})
    os.replace(str(npz_path) + ".tmp.npz", npz_path)
    scalars = (
        "games", "ok", "parse_err", "engine_err", "events", "kyoku", "melds", "bytes",
        "bad_names", "n_members", "dir_mismatch", "year_mismatch", "unreadable",
        "t_read", "t_kernel", "t_write", "t_total", "year", "room", "fmt",
        "skipped_other_fmt", "n_triple_games", "n_triple_kyoku",
    )
    scal = {
        k: (res[k] if isinstance(res[k], str) else (int(res[k]) if isinstance(res[k], (int, np.integer)) else float(res[k])))
        for k in scalars
    }
    js_path.write_text(json.dumps(scal, ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(room=room, year=year, fmt=fmt, skipped=False, scalar=scal)


def stage_replay(fmt_summary: dict, procs: int = 3) -> list[tuple[str, str, int]]:
    jobs = []
    for r, y in ALLOWED_PACKS:
        fs = fmt_summary[f"{r}-{y}"]
        if fs["fmt_new"] > 0 or fs["fmt_mixed"] > 0:
            jobs.append((r, y, "A"))
        if fs["fmt_old"] > 0 or fs["fmt_mixed"] > 0:
            jobs.append((r, y, "B"))
    note(f"[2/5 replay] 待重放通道任务：{jobs}（进程 {procs}）")
    t0 = time.time()
    ctx = mp.get_context("fork")
    active_caches: list[tuple[str, str, int]] = []
    with ctx.Pool(min(procs, max(1, len(jobs)))) as pool:
        for out in pool.imap_unordered(_replay_worker, jobs):
            sc = out["scalar"]
            tag = f"{out['fmt']}/{out['room']}-{out['year']}"
            flag = "跳过" if out["skipped"] else f"完成({sc['t_total']:.0f}s)"
            note(
                f"  replay {tag}: {flag}｜解析 {sc['games']:,}，通过 {sc['ok']:,}，"
                f"parse_err={sc['parse_err']}，engine_err={sc['engine_err']}，事件 {sc['events']:,}"
            )
            if sc["games"] > 0:
                active_caches.append((out["fmt"], out["room"], out["year"]))
    active_caches.sort(key=lambda x: (0 if x[1] == "throne" else 1, -x[2], x[0]))
    (SEALED / "active_caches.json").write_text(json.dumps(active_caches), encoding="utf-8")
    note(f"[2/5 replay] 结束，用时 {time.time() - t0:.1f} 秒，非空缓存={active_caches}")
    return active_caches


# ---------------------------------------------------------------------------------------------------------------
# 阶段 3：派生特征（复用 MS-3 feats.build）
# ---------------------------------------------------------------------------------------------------------------
_FEAT_SRC: dict = {}


def _feats_worker(task: tuple[str, str, int, int, int]):
    from riichiskill.feats import build

    ch, room, year, g0, g1 = task
    rr = str(SEALED / ("replay_a" if ch == "A" else "replay_b") / room)
    fr = str(SEALED / ("feats_a" if ch == "A" else "feats_b") / room)
    key = (ch, room, year)
    if key not in _FEAT_SRC:
        while len(_FEAT_SRC) >= 2:
            _FEAT_SRC.pop(next(iter(_FEAT_SRC)))
        _FEAT_SRC[key] = build.YearSource(year, rr)
    res = build.run_shard(year, g0, g1, fr, rr, src=_FEAT_SRC[key])
    return ch, room, year, g0, g1, res


def stage_feats(active_caches: list[tuple[str, str, int]], procs: int = 8) -> None:
    import riichiskill.ms.decision  # noqa: F401
    from riichiskill.feats import build
    from riichiskill.feats.reader import year_done
    from riichiskill.hand import get_tables
    from riichiskill.replay import api
    from riichiskill.replay.cache import YearCache

    todo = []
    for ch, room, y in active_caches:
        fr = str(SEALED / ("feats_a" if ch == "A" else "feats_b") / room)
        if not year_done(y, fr):
            todo.append((ch, room, y))
    if not todo:
        note("[3/5 feats] 全部封存缓存派生特征已完成，跳过")
        return

    plans, tasks, left = {}, [], {}
    for ch, room, y in todo:
        rr = str(SEALED / ("replay_a" if ch == "A" else "replay_b") / room)
        fr = str(SEALED / ("feats_a" if ch == "A" else "feats_b") / room)
        plans[(ch, room, y)] = build.init_year(y, fr, rr, build.SHARD_GAMES)
        pend = build.pending_shards(y, plans[(ch, room, y)], fr)
        left[(ch, room, y)] = len(pend)
        tasks += [(ch, room, y, g0, g1) for g0, g1 in pend]

    note(f"[3/5 feats] 开始算派生特征：{todo}，分片 {len(tasks)}，进程 {procs}")
    t0 = time.time()
    get_tables()
    c0 = todo[0]
    yc0 = YearCache(c0[2], str(SEALED / ("replay_a" if c0[0] == "A" else "replay_b") / c0[1]))
    ga = yc0.game(0)
    api.replay_arrays(ga, check=2)
    build.features_from_arrays(ga)

    cache_t0 = {k: time.time() for k in todo}
    done_ev = n_done = 0
    ctx = mp.get_context("fork")
    with ctx.Pool(min(procs, max(1, len(tasks)))) as pool:
        for ch, room, y, g0, g1, res in pool.imap_unordered(_feats_worker, tasks, chunksize=1):
            key = (ch, room, y)
            left[key] -= 1
            n_done += 1
            done_ev += res["events"]
            if n_done % 15 == 0 or left[key] == 0:
                el = time.time() - t0
                note(f"  feats {ch}/{room}-{y} {g0}-{g1}｜累计 {n_done}/{len(tasks)} 片，{done_ev / max(el, 1e-6):,.0f} 事件/秒")
            if left[key] == 0:
                rr = str(SEALED / ("replay_a" if ch == "A" else "replay_b") / room)
                fr = str(SEALED / ("feats_a" if ch == "A" else "feats_b") / room)
                meta = build.finalize_year(y, fr, rr, t_build=time.time() - cache_t0[key])
                note(f"  feats {ch}/{room}-{y} 完成：事件 {meta['events']:,}，跳过 err={meta['kyoku_skipped_err']}，失败={meta['kyoku_kernel_failed']}")
    note(f"[3/5 feats] 结束，用时 {time.time() - t0:.1f} 秒")


# ---------------------------------------------------------------------------------------------------------------
# 阶段 4：GPU 牌运修正（严格使用冻结 2019–2024 FT2 / PTS1 / G3 / B1_coefficients）
# ---------------------------------------------------------------------------------------------------------------
def _run_luck_channel_a(room: str, year: int, frozen_start_pts: np.ndarray, shard: int = 20000, workers: int = 5) -> Path:
    import torch
    from riichiskill.ms.luck import apply as A4
    from riichiskill.ms.luck import common as C4
    from riichiskill.ms.luck import data as D4
    from riichiskill.ms.luck import export as X4
    from riichiskill.ms.luck import nets as N4
    from riichiskill.ms.luck import ptshead as PH
    from riichiskill.ms.luck import ura as U4

    name = C4.ry_name(room, year)
    out_path = C4.run_dir("corrections") / f"A1_{room}_{year}.parquet"
    if out_path.exists():
        note(f"  luck[A] {name}: 已有导出表 {out_path.name}，跳过")
        return out_path

    yd = D4.MsYear(room, year, need_feats=True)
    gt = yd.gt
    keep_idx = np.flatnonzero(gt["keep"])
    note(f"  luck[A] {name}: 保留对局 {len(keep_idx):,}/{yd.n_games:,}，按对局折分两批用冻结 FT2+PTS1")

    apply_dir = C4.run_dir("apply")
    shard_files = []
    ft2_root = MS_ORIG / "runs" / "ms4" / "nets" / "FT2"
    pts_root = MS_ORIG / "runs" / "ms4" / "nets" / "PTS1"

    for net_f in (0, 1):
        eval_g = 1 - net_f
        ids_f = keep_idx[gt["fold"][keep_idx] == eval_g]
        if len(ids_f) == 0:
            continue
        shards = [ids_f[i : i + shard] for i in range(0, len(ids_f), shard)]
        need = [k for k in range(len(shards)) if not (apply_dir / f"A1f{net_f}_{name}_s{k}.npz").exists()]
        if need:
            d_net = ft2_root / f"f{net_f}"
            p_net = pts_root / f"f{net_f}"
            vf = N4.load_vf(str(d_net / "draw.pt"), str(d_net / "ind.pt"), str(d_net / "deal.pt"))
            pts_fn = PH.PtsFunction(vf, {k: PH.load_head(str(p_net / f"{k}_pts.pt")) for k in ("draw", "ind", "deal")})
            for k in need:
                ids = shards[k]
                p = apply_dir / f"A1f{net_f}_{name}_s{k}.npz"
                gs = np.zeros(yd.n_games, bool)
                gs[ids] = True
                t0 = time.time()
                res = A4.apply_year(
                    yd, vf, gs, era=gt["era"], plant=None, workers=workers, node_batch=16384,
                    null_twin=False, pts_fn=pts_fn, log=lambda m: note(f"    {m}"),
                )
                st = res.pop("stats")
                st.update(shard=k, net_fold=net_f, room=room, year=year)
                tmp = p.with_suffix(".tmp.npz")
                np.savez(tmp, stats=json.dumps(st), games=ids.astype(np.int64), **res)
                os.replace(tmp, p)
                note(f"  luck[A] {name} f{net_f} s{k+1}/{len(shards)}: {len(ids):,} 局，{time.time() - t0:.1f}s")
            del vf, pts_fn
            torch.cuda.empty_cache()
        for k in range(len(shards)):
            shard_files.append(str(apply_dir / f"A1f{net_f}_{name}_s{k}.npz"))

    # 里宝修正（G3，CPU）
    ura_path = C4.run_dir("ura") / f"U0_{name}.npz"
    if not ura_path.exists():
        t0 = time.time()
        ures = U4.ura_year(yd, gt["keep"], "G3", procs=6, chunk_games=3000, ankan_breaks=True, log=lambda m: note(f"    {m}"))
        ust = ures.pop("stats")
        tmp = ura_path.with_suffix(".tmp.npz")
        np.savez(tmp, stats=json.dumps(ust), **ures)
        os.replace(tmp, ura_path)
        note(f"  luck[A] {name} ura 完成：成功 {ust['ok_rows']:,}，{time.time() - t0:.1f}s")

    # 合成导出表（严格使用冻结起家素点均值 frozen_start_pts）
    sh = X4.load_shards(shard_files)
    gi = np.unique(sh["games"])
    assert np.array_equal(gi, keep_idx), f"{name}: 分片对局与保留对局不一致"
    klo = yd.g["kyoku_lo"].astype(np.int64)
    sums = {c: X4.game_sums(sh["rows"], sh[c], klo, gi, strict=True) for c in ("deal", "ind", "draw")}
    sums["start"] = X4.start_matrix(yd.yc, gi) - 0.25
    u = np.load(ura_path)
    sums["ura"] = X4.game_sums(u["rows"].astype(np.int64), u["L"], klo, gi, strict=False)
    pts = {c: X4.game_sums(sh["rows"], sh[f"pts_{c}"], klo, gi, strict=True) for c in ("deal", "ind", "draw")}
    pts["start"] = frozen_start_pts[1 - gt["fold"][gi].astype(np.int64)]
    pts["ura"] = X4.game_sums(u["rows"].astype(np.int64), u["pts"], klo, gi, strict=False)
    ids = [x.decode() for x in gt["game_id"][gi]]
    meta = dict(task="ACC-4-MS", room=room, year=year, games=len(gi), nets="frozen MS-4 FT2+PTS1+G3")
    X4.write_parquet(out_path, ids, gt["ranks"][gi].astype(np.int64), yd.cnt[gi], sums, meta, pts=pts)
    max_seat = max(float(np.abs(sums[c].sum(axis=1)).max()) for c in C4.CATS)
    max_rank = max(float(np.abs(sums[c].sum(axis=2)).max()) for c in C4.CATS)
    note(f"  luck[A] {name} 导出完成：{len(gi):,} 局，四座和最大误差={max_seat:.1e}，四名次和最大误差={max_rank:.1e}")
    return out_path


def _run_luck_channel_b(year: int, frozen_sc: dict, shard: int = 20000, workers: int = 5) -> Path:
    import torch
    from riichiskill.ms.luck import b5apply as BA
    from riichiskill.ms.luck import b5common as C5
    from riichiskill.ms.luck import b5data as BD
    from riichiskill.ms.luck import b5net as BN

    out_path = C5.run_dir("corrections") / f"B1_jade_{year}.parquet"
    if out_path.exists():
        note(f"  luck[B] jade-{year}: 已有导出表 {out_path.name}，跳过")
        return out_path

    yd = BD.B5Year(year, need_feats=True)
    gt = yd.gt
    keep_idx = np.flatnonzero(gt["keep"])
    note(f"  luck[B] jade-{year}: 保留旧格式对局 {len(keep_idx):,}/{yd.n_games:,}，用冻结 FT2+PTS1 融合核")

    apply_dir = C5.run_dir("apply")
    first_dropped = np.ones(yd.n_games, bool)
    deal_desig = gt["era"] == 0

    all_g = []
    all_cls = []
    all_cnt = []

    for net_f in (0, 1):
        eval_g = 1 - net_f
        ids_f = keep_idx[gt["fold"][keep_idx] == eval_g]
        if len(ids_f) == 0:
            continue
        shards = [ids_f[i : i + shard] for i in range(0, len(ids_f), shard)]
        need = [k for k in range(len(shards)) if not (apply_dir / f"B5_jade-{year}_f{net_f}_s{k}.npz").exists()]
        if need:
            vf, pts_fn, _ = BN.load_fold_nets(net_f, set())
            for k in need:
                ids = shards[k]
                p = apply_dir / f"B5_jade-{year}_f{net_f}_s{k}.npz"
                t0 = time.time()
                res = BA.apply_games(
                    yd, vf, pts_fn, ids, first_dropped, deal_desig,
                    plant=None, eval_after_kan=False, twin=False, cells=False,
                    cats=("deal", "ind", "draw"), workers=workers, node_batch=16384,
                    log=lambda m: note(f"    {m}"),
                )
                st = res.pop("stats")
                ng = len(ids)
                acc = res.pop("acc").reshape(ng, 3, 2, 2, 2, C5.NVAL)[:, :, :, 0].sum(axis=3)  # (ng, 3, 2, 20)
                cnt = res.pop("cnt").astype(np.int32)
                tmp = p.with_suffix(".tmp.npz")
                np.savez(tmp, stats=json.dumps(st), games=ids.astype(np.int64), acc=acc.astype(np.float32), cnt=cnt)
                os.replace(tmp, p)
                note(f"  luck[B] jade-{year} f{net_f} s{k+1}/{len(shards)}: {ng:,} 局，{time.time() - t0:.1f}s")
            del vf, pts_fn
            torch.cuda.empty_cache()
        for k in range(len(shards)):
            z = np.load(apply_dir / f"B5_jade-{year}_f{net_f}_s{k}.npz", allow_pickle=False)
            all_g.append(z["games"])
            all_cls.append(z["acc"].reshape(len(z["games"]), 6, C5.NVAL))
            all_cnt.append(z["cnt"])

    g_arr = np.concatenate(all_g, axis=0)
    cls_arr = np.concatenate(all_cls, axis=0)
    cnt_arr = np.concatenate(all_cnt, axis=0)
    order = np.argsort(g_arr)
    g_arr, cls_arr, cnt_arr = g_arr[order], cls_arr[order], cnt_arr[order]
    assert np.array_equal(g_arr, keep_idx), f"jade-{year}: B 通道分片与保留对局不一致"

    ng = len(g_arr)
    fold_arr = gt["fold"][g_arr].astype(np.int64)
    src = 1 - fold_arr
    sr = frozen_sc["rank"][src]  # (ng, 4, 4)
    sp = frozen_sc["pts"][src]   # (ng, 4)
    gids = [x.decode() for x in gt["game_id"][g_arr]]
    cols = {
        "game_id": pa.array(np.repeat(np.asarray(gids, dtype=object), 4), pa.string()),
        "seat": pa.array(np.tile(np.arange(4, dtype=np.int8), ng)),
        "pre_rank": pa.array(gt["pre_rank"][g_arr].astype(np.int8).reshape(-1)),
        "pre_pts": pa.array(gt["pre_pts"][g_arr].astype(np.int32).reshape(-1)),
        "n_kyoku": pa.array(np.repeat(yd.cnt[g_arr].astype(np.int16), 4)),
        "era": pa.array(np.repeat(gt["era"][g_arr].astype(np.int8), 4)),
    }
    for r in range(4):
        cols[f"start_r{r + 1}"] = pa.array(sr[:, :, r].reshape(-1).astype(np.float32))
    cols["start_pts"] = pa.array(sp.reshape(-1).astype(np.float32))
    for ci, cname in enumerate(C5.CLASSES[1:]):
        x = cls_arr[:, ci]
        for r in range(4):
            cols[f"{cname}_r{r + 1}"] = pa.array(x[:, :16].reshape(ng, 4, 4)[:, :, r].reshape(-1).astype(np.float32))
        cols[f"{cname}_pts"] = pa.array(x[:, 16:].reshape(-1).astype(np.float32))
    tbl = pa.table(cols)
    tmp = str(out_path) + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, out_path)
    note(f"  luck[B] jade-{year} 导出完成：{ng:,} 局 ({tbl.num_rows:,} 行)")
    return out_path


def stage_luck(active_caches: list[tuple[str, str, int]], frozen_ctx: dict) -> None:
    note(f"[4/5 luck] 开始 GPU 牌运修正，顺序={active_caches}")
    t0 = time.time()
    for ch, room, year in active_caches:
        if ch == "A":
            _run_luck_channel_a(room, year, frozen_ctx["start_pts_ms4"])
        else:
            _run_luck_channel_b(year, frozen_ctx["start_const_ms5"])
    note(f"[4/5 luck] 全部完成，用时 {time.time() - t0:.1f} 秒")


# ---------------------------------------------------------------------------------------------------------------
# 阶段 5：三大预先登记检验线评估（严格不输出任何昵称/账号编号，每格 >= 20 账号）
# ---------------------------------------------------------------------------------------------------------------
def _coarse_z_std(acc: np.ndarray, fmt: str) -> tuple[float, int]:
    """MS-2 粗格摸牌均匀性 z 标准差。A 通道用全节点；B 通道排除巡目段 0（含指定庄家第一摸）与无意义类。"""
    # acc shape: (225, 3, 37) where dim1=(O, E, V), cell = kind*45 + seg*9 + pstate*3 + nreach
    zs = []
    for cell in range(acc.shape[0]):
        kind = cell // 45
        seg = (cell // 9) % 5
        if fmt == "B":
            if kind != 1 or seg == 0:
                continue
        O = acc[cell, 0]
        E = acc[cell, 1]
        V = acc[cell, 2]
        m = V >= 5.0
        if m.any():
            zs.append((O[m] - E[m]) / np.sqrt(V[m]))
    if not zs:
        return float("nan"), 0
    z = np.concatenate(zs)
    return float(np.std(z, ddof=1)), int(len(z))


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(x * w) / np.sum(w))


def _wcorr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    wn = w / np.sum(w)
    da = a - float(np.sum(a * wn))
    db = b - float(np.sum(b * wn))
    den = math.sqrt(max(float(np.sum(da * da * wn)) * float(np.sum(db * db * wn)), 1e-18))
    return float(np.sum(da * db * wn) / den)


def _boot_mse_diff(y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray, w: np.ndarray, rng: np.random.Generator, B: int = 1000):
    """正值表示 cand 优于 base（MSE 更低）。"""
    e0 = (y - p_base) ** 2
    e1 = (y - p_cand) ** 2
    d = e0 - e1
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
    vals = []
    for k in range(B):
        s = idx[k]
        vals.append(_slp(pred[s], y[s], w[s]))
    return pt, float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def _oof_r2_and_cluster_z(X: np.ndarray, y: np.ndarray, acc_id: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """定理六第 1 条：10 折按账号交叉拟合线性回归预测封存期 L_g，报样本外 R² 与账号聚类 z。"""
    uacc, inv = np.unique(acc_id, return_inverse=True)
    fold_acc = rng.permutation(len(uacc)) % 10
    fold = fold_acc[inv]
    pred = np.empty_like(y, dtype=np.float64)
    for k in range(10):
        tr, te = fold != k, fold == k
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-12
        A = (X[tr] - mu) / sd
        ym = float(y[tr].mean())
        b = np.linalg.solve(A.T @ A + 1e-4 * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
        pred[te] = ym + ((X[te] - mu) / sd) @ b
    y0 = y - float(y.mean())
    mse_null = float(np.mean(y0 ** 2))
    mse_mod = float(np.mean((y - pred) ** 2))
    r2_oos = 1.0 - mse_mod / max(mse_null, 1e-18)
    # 按账号聚类的相关统计量 z（pred0 * y0 逐账号求和）
    p0 = pred - float(pred.mean())
    prod = p0 * y0
    acc_sum = np.bincount(inv, weights=prod, minlength=len(uacc))
    se = float(np.std(acc_sum, ddof=1) * math.sqrt(len(uacc)))
    z = float(acc_sum.sum() / max(se, 1e-18))
    return r2_oos, z


def _load_sealed_room_seats(room: str, frozen_ctx: dict) -> tuple[pl.DataFrame, dict]:
    """读取封存期某房间全部保留对局的 (game_id, seat, account_id, date, game_no, y_raw, luck, y_cor, ch, cat_cols...)。"""
    b1_beta = frozen_ctx["b1_coef"]["coefficients"]["jade"]["C"]["beta"]
    b1_cls = ("deal0", "deal1", "ind0", "ind1", "draw0", "draw1")
    a_cats = ("start", "deal", "ind", "draw", "ura")
    W = WT_THRONE if room == "throne" else WT_JADE

    dfs = []
    chan_stats = []
    for r, y in ALLOWED_PACKS:
        if r != room:
            continue
        seat_p = SEALED / "catalog" / "seats" / f"{r}-{y}.parquet"
        seats = pl.read_parquet(
            seat_p,
            columns=["game_id", "seat", "account_id", "date", "game_no", "rank", "final_pts", "pre_rank", "pre_pts"],
        ).with_columns(pl.col("seat").cast(pl.Int8))

        p_a = SEALED / "ms4" / "corrections" / f"A1_{r}_{y}.parquet"
        if p_a.exists():
            ca = pl.read_parquet(p_a).with_columns(pl.col("seat").cast(pl.Int8))
            cat_exprs = []
            for c in a_cats:
                expr = sum(pl.col(f"{c}_r{k}").cast(pl.Float64) * float(W[k - 1]) for k in (1, 2, 3, 4)) + pl.col(f"{c}_pts").cast(pl.Float64)
                cat_exprs.append(expr.alias(f"L_{c}"))
            ca2 = ca.select(["game_id", "seat", "final_rank"] + cat_exprs).with_columns(
                sum(pl.col(f"L_{c}") for c in a_cats).alias("luck")
            )
            j = seats.join(ca2, on=["game_id", "seat"], how="inner").drop_nulls(["final_rank", "final_pts"])
            pts = j["final_pts"].to_numpy().astype(np.float64)
            rnk = j["final_rank"].to_numpy().astype(np.int64)
            y_raw = np.ceil((pts - 25000.0) / 1000.0 - 1e-9) + W[rnk - 1]
            luck = j["luck"].to_numpy().astype(np.float64)
            j = j.with_columns(
                pl.Series("y_raw", y_raw),
                pl.Series("y_cor", y_raw - luck),
                pl.lit("A").alias("channel"),
                pl.lit(y).alias("pack_year"),
            )
            # 通道级牌局层统计
            cat_mat = np.column_stack([j[f"L_{c}"].to_numpy() for c in a_cats])
            max_corr = 0.0
            for i in range(len(a_cats)):
                for k in range(i + 1, len(a_cats)):
                    if cat_mat[:, i].std() > 1e-9 and cat_mat[:, k].std() > 1e-9:
                        max_corr = max(max_corr, abs(float(np.corrcoef(cat_mat[:, i], cat_mat[:, k])[0, 1])))
            cat_z = {
                c: float(cat_mat[:, i].mean() / max(cat_mat[:, i].std(ddof=1) / math.sqrt(len(cat_mat)), 1e-12))
                for i, c in enumerate(a_cats)
            }
            vr = float(np.var(y_raw - luck, ddof=1) / np.var(y_raw, ddof=1))
            chan_stats.append(dict(
                room=r, year=y, channel="A", n_games=int(j.height // 4), n_seats=int(j.height),
                var_raw=float(np.var(y_raw, ddof=1)), var_cor=float(np.var(y_raw - luck, ddof=1)),
                var_ratio=vr, luck_mean=float(luck.mean()),
                luck_mean_z=float(luck.mean() / max(luck.std(ddof=1) / math.sqrt(len(luck)), 1e-12)),
                max_cat_corr=max_corr, max_abs_cat_z=max(abs(v) for v in cat_z.values()), cat_z=cat_z,
            ))
            dfs.append(j.select(["game_id", "seat", "account_id", "date", "game_no", "y_raw", "luck", "y_cor", "channel", "pack_year"]))

        p_b = SEALED / "ms5" / "corrections" / f"B1_{r}_{y}.parquet"
        if p_b.exists():
            cb = pl.read_parquet(p_b).with_columns(pl.col("seat").cast(pl.Int8))
            ws = lambda c: sum(pl.col(f"{c}_r{k}").cast(pl.Float64) * float(W[k - 1]) for k in (1, 2, 3, 4))
            cat_exprs = [(float(b1_beta["start"]) * (ws("start") + pl.col("start_pts").cast(pl.Float64))).alias("L_start")]
            for c in b1_cls:
                cat_exprs.append((float(b1_beta[f"{c}_R"]) * ws(c) + float(b1_beta[f"{c}_P"]) * pl.col(f"{c}_pts").cast(pl.Float64)).alias(f"L_{c}"))
            all_b_cats = ("start",) + b1_cls
            cb2 = cb.select(["game_id", "seat", "pre_rank", "pre_pts"] + cat_exprs).with_columns(
                sum(pl.col(f"L_{c}") for c in all_b_cats).alias("luck")
            )
            j = seats.drop(["pre_rank", "pre_pts"]).join(cb2, on=["game_id", "seat"], how="inner").drop_nulls(["pre_rank", "pre_pts"])
            pts = j["pre_pts"].to_numpy().astype(np.float64)
            rnk = j["pre_rank"].to_numpy().astype(np.int64)
            y_raw = np.ceil((pts - 25000.0) / 1000.0 - 1e-9) + W[rnk - 1]
            luck = j["luck"].to_numpy().astype(np.float64)
            j = j.with_columns(
                pl.Series("y_raw", y_raw),
                pl.Series("y_cor", y_raw - luck),
                pl.lit("B").alias("channel"),
                pl.lit(y).alias("pack_year"),
            )
            cat_mat = np.column_stack([j[f"L_{c}"].to_numpy() for c in all_b_cats])
            max_corr = 0.0
            for i in range(len(all_b_cats)):
                for k in range(i + 1, len(all_b_cats)):
                    if cat_mat[:, i].std() > 1e-9 and cat_mat[:, k].std() > 1e-9:
                        max_corr = max(max_corr, abs(float(np.corrcoef(cat_mat[:, i], cat_mat[:, k])[0, 1])))
            cat_z = {
                c: float(cat_mat[:, i].mean() / max(cat_mat[:, i].std(ddof=1) / math.sqrt(len(cat_mat)), 1e-12))
                for i, c in enumerate(all_b_cats)
            }
            vr = float(np.var(y_raw - luck, ddof=1) / np.var(y_raw, ddof=1))
            chan_stats.append(dict(
                room=r, year=y, channel="B", n_games=int(j.height // 4), n_seats=int(j.height),
                var_raw=float(np.var(y_raw, ddof=1)), var_cor=float(np.var(y_raw - luck, ddof=1)),
                var_ratio=vr, luck_mean=float(luck.mean()),
                luck_mean_z=float(luck.mean() / max(luck.std(ddof=1) / math.sqrt(len(luck)), 1e-12)),
                max_cat_corr=max_corr, max_abs_cat_z=max(abs(v) for v in cat_z.values()), cat_z=cat_z,
            ))
            dfs.append(j.select(["game_id", "seat", "account_id", "date", "game_no", "y_raw", "luck", "y_cor", "channel", "pack_year"]))

    full = pl.concat(dfs).sort(["account_id", "date", "game_no", "game_id", "seat"]) if dfs else pl.DataFrame()
    return full, dict(chan_stats=chan_stats)


def _write_csv(path: Path, rows: list[dict], check_min_acc: bool = False) -> None:
    if not rows:
        return
    if check_min_acc:
        for r in rows:
            for k in ("n_acc", "账号数"):
                if k in r and int(r[k]) < 20:
                    raise RuntimeError(f"隐私红线违规：{path.name} 存在账号数 < 20 的格子 ({r[k]})")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def stage_eval(frozen_ctx: dict, manifest_sha: str) -> dict:
    from riichiskill.ms.ind import p_eval as PE
    from riichiskill.ms.ind import p_syn as SY

    RES_DIR.mkdir(parents=True, exist_ok=True)
    prm = PE.load_params()
    s2_cfg = prm["raw"]["s2"]
    rng = np.random.default_rng(20261205)

    # ---------- 检验一（牌局层）：重放守恒 + 均匀性 + 方差比 + 正交零均值 + 赛前不可预测 ----------
    t1_replay_rows = []
    for fmt, cdir in (("A", SEALED / "checks_a"), ("B", SEALED / "checks_b")):
        if not cdir.exists():
            continue
        for jp in sorted(cdir.glob("*.json")):
            sc = json.loads(jp.read_text(encoding="utf-8"))
            if sc["games"] == 0:
                continue
            npz = np.load(jp.with_suffix(".npz"))
            zstd, ncell = _coarse_z_std(npz["acc"], fmt)
            err_rate = (sc["parse_err"] + sc["engine_err"]) / max(sc["games"], 1)
            t1_replay_rows.append(dict(
                pack=jp.stem, channel=fmt, games=sc["games"], ok=sc["ok"],
                parse_err=sc["parse_err"], engine_err=sc["engine_err"],
                err_rate=round(err_rate, 6), coarse_z_std=round(zstd, 4), coarse_cells=ncell,
                pass_err=err_rate < 0.0005, pass_calib=(0.95 <= zstd <= 1.05),
            ))
            note(f"  [检验一·重放] {jp.stem}({fmt}): games={sc['games']:,}, err_rate={err_rate:.5%}, coarse_z_std={zstd:.4f} (cells={ncell})")

    t1_luck_rows = []
    t1_unpred_rows = []
    t2_race_rows = []
    t3_calib_rows = []
    t3_pair_rows = []

    for room in ("throne", "jade"):
        note(f"[5/5 eval] 开始评估 {room} 封存数据...")
        sdf, meta_s = _load_sealed_room_seats(room, frozen_ctx)
        if sdf.height == 0:
            note(f"  {room}: 无封存数据，跳过")
            continue

        # 检验一：牌运方差比与正交零均值
        for cs in meta_s["chan_stats"]:
            lo_vr, hi_vr = (0.49, 0.56) if room == "throne" else ((0.46, 0.56) if cs["channel"] == "A" else (0.59, 0.66))
            row = dict(
                room=cs["room"], year=cs["year"], channel=cs["channel"],
                n_games=cs["n_games"], n_seats=cs["n_seats"],
                var_raw=round(cs["var_raw"], 1), var_cor=round(cs["var_cor"], 1),
                var_ratio=round(cs["var_ratio"], 4),
                luck_mean=round(cs["luck_mean"], 4), luck_mean_z=round(cs["luck_mean_z"], 3),
                max_abs_cat_z=round(cs["max_abs_cat_z"], 3), max_cat_corr=round(cs["max_cat_corr"], 5),
                pass_vr=(lo_vr <= cs["var_ratio"] <= hi_vr),
                pass_zero=(abs(cs["luck_mean_z"]) < 3.0 and cs["max_abs_cat_z"] < 3.0),
                pass_ortho=(cs["max_cat_corr"] < 0.01),
            )
            t1_luck_rows.append(row)
            note(
                f"  [检验一·牌运] {cs['room']}-{cs['year']}({cs['channel']}): "
                f"VR={cs['var_ratio']:.4f} (目标[{lo_vr},{hi_vr}]), "
                f"max|z|={cs['max_abs_cat_z']:.2f}, max_corr={cs['max_cat_corr']:.5f}"
            )

        # 读取 2019–2024 历史记录（通过冻结的 PRec，严格只含 <=2024）
        rec = SY.PRec(room, with_tech=True, drop_nan=True, tech_source="ext")
        hist_raw_df = pl.read_parquet(
            MS_ORIG / "runs" / "ind1" / f"{room}_games.parquet",
            columns=["acc", "y", "L"],
        )
        # 按账号聚合 2019–2024 历史统计（原始均分、修正均分、历史局数、历史技术分均分）
        acc_to_idx = {int(a): i for i, a in enumerate(rec.acc_id)}
        hist_raw_agg = (
            hist_raw_df.filter(pl.col("L").is_not_null())
            .group_by("acc")
            .agg([
                pl.len().alias("n_hist"),
                pl.col("y").mean().alias("hist_raw_mean"),
                (pl.col("y") - pl.col("L")).mean().alias("hist_cor_mean"),
            ])
        )
        # 接上技术分均分
        hist_tech_mean = np.full(rec.n_acc, np.nan)
        for i in range(rec.n_acc):
            s0, s1 = int(rec.start[i]), int(rec.start[i] + rec.G[i])
            t_seg = rec.tech_row[s0:s1]
            ok_t = np.isfinite(t_seg)
            if ok_t.any():
                hist_tech_mean[i] = float(t_seg[ok_t].mean())
        hist_map_df = hist_raw_agg.join(
            pl.DataFrame({"acc": rec.acc_id.astype(np.int64), "hist_tech_mean": hist_tech_mean}),
            on="acc", how="inner",
        )

        # 检验一·赛前不可预测（定理六第 1 条）：用 2024 底前已知特征预测封存期逐局 L_g
        sdf_ret = sdf.filter(pl.col("account_id") >= 0).join(
            hist_map_df.rename({"acc": "account_id"}), on="account_id", how="inner"
        ).filter(pl.col("n_hist") >= 50)
        if sdf_ret.height >= 2000:
            X_u = np.column_stack([
                sdf_ret["hist_raw_mean"].to_numpy(),
                sdf_ret["hist_cor_mean"].to_numpy(),
                np.log(sdf_ret["n_hist"].to_numpy().astype(np.float64)),
                np.nan_to_num(sdf_ret["hist_tech_mean"].to_numpy(), nan=0.0),
            ])
            y_u = sdf_ret["luck"].to_numpy().astype(np.float64)
            a_u = sdf_ret["account_id"].to_numpy().astype(np.int64)
            r2_oos, z_cl = _oof_r2_and_cluster_z(X_u, y_u, a_u, rng)
            n_uacc = int(len(np.unique(a_u)))
            t1_unpred_rows.append(dict(
                room=room, n_seats=int(sdf_ret.height), n_acc=n_uacc,
                r2_oos=round(r2_oos, 6), cluster_z=round(z_cl, 3),
                pass_unpred=(r2_oos <= 0.0005 and abs(z_cl) < 2.5),
            ))
            note(f"  [检验一·不可预测] {room}: seats={sdf_ret.height:,}, acc={n_uacc:,}, R²_oos={r2_oos:.6f}, cluster_z={z_cl:+.2f}")

        # ---------- 检验二 & 检验三：账号层跨期赛马 + IND-4 区间覆盖与两人比较校准 ----------
        # 对玉之间，若封存期为旧格式 B 通道，与历史口径（old = 截断成绩）100% 同口径；
        # 若有 A 通道，按主通道分群或全部评估。此处先统一看同口径延续账号。
        n_min_hist = 100 if room == "throne" else 50
        k_mins = (20, 50, 100) if room == "throne" else (20, 25, 100)

        # 按账号聚合封存期成绩（并记录前 K=25、K=50、K=100 局的前缀均分）
        sdf_acc_grp = sdf.filter(pl.col("account_id") >= 0).sort(["account_id", "date", "game_no", "game_id", "seat"])
        s_acc = sdf_acc_grp["account_id"].to_numpy().astype(np.int64)
        s_yraw = sdf_acc_grp["y_raw"].to_numpy().astype(np.float64)
        s_ycor = sdf_acc_grp["y_cor"].to_numpy().astype(np.float64)
        if len(s_acc) == 0:
            continue
        st_s = np.r_[0, np.flatnonzero(np.diff(s_acc)) + 1]
        en_s = np.r_[st_s[1:], len(s_acc)]
        u_sacc = s_acc[st_s]
        k_s = en_s - st_s

        # 筛选在历史表里且满足最低历史局数 & 封存局数 >= 20 的全部账号，统一调用冻结 IND-4 evaluate_record 一次！
        elig = []
        for idx_s, aid in enumerate(u_sacc):
            if k_s[idx_s] < 20:
                continue
            hi = acc_to_idx.get(int(aid))
            if hi is None or rec.G[hi] < n_min_hist or rec.bad_acc[hi]:
                continue
            elig.append((idx_s, hi, int(aid)))

        note(f"  [{room}] 符合历史>={n_min_hist} 且封存>=20 局的延续账号：{len(elig):,} 个；开始调用冻结 IND-4 evaluate_record...")
        if len(elig) < 20:
            note(f"  [{room}] 延续账号不足 20，跳过检验二/三")
            continue

        # 原始历史均分映射
        hist_raw_dict = dict(zip(hist_raw_agg["acc"].to_list(), hist_raw_agg["hist_raw_mean"].to_list()))
        s2_raw_room = float(s2_cfg[room]["raw"]["all"] if room == "throne" else s2_cfg[room]["raw"])
        s2_cor_room = float(s2_cfg[room]["corrected"]["all"] if room == "throne" else s2_cfg[room]["old"]["all"])
        fam_key = "throne" if room == "throne" else "jade:main"
        pop = prm["fams"][fam_key]

        rec_rows = []
        for idx_s, hi, aid in elig:
            s0, s1 = int(rec.start[hi]), int(rec.start[hi] + rec.G[hi])
            n_h = int(rec.G[hi])
            tg = int(rec.grp_acc[hi]) if rec.grp_acc[hi] >= 0 else None
            ev = PE.evaluate_record(
                room=room,
                dates=rec.date[s0:s1],
                scores=rec.c[s0:s1],
                tech=rec.tech_row[s0:s1],
                style_num=rec.NUM[s0:s1],
                style_den=rec.DEN[s0:s1],
                complete=(room == "throne"),
                p="main",
                level="old",
                account_fold=None,   # 严格使用冻结的 2019–2024 全量参数，零 2025/2026 接触
                tech_group=tg,
                params=prm,
            )
            # 基准 #1：原始均分 & 原始 EB（同人群先验 μ、V，噪声 s2_raw / n_h）
            raw_m = float(hist_raw_dict[aid])
            mu_p = float(pop.lookup("whole", float(n_h), "mu", "all"))
            V_p = float(pop.lookup("whole", float(n_h), "V_day", "all"))
            nv_raw = s2_raw_room / n_h
            raw_eb = mu_p + (V_p / (V_p + nv_raw)) * (raw_m - mu_p)

            p1 = ev["part1_results"]
            p2_all = ev["part2_model"]["all_models"]
            p2_tech = p2_all.get("tech") or ev["part2_model"]
            p2_S = p2_all.get("S") or p2_all.get("S0") or ev["part2_model"]
            # 第三部分优先取 K=100，若无（玉之间极短档）取 K=25，再无退回 p2_S
            h100 = ev["part3_next"]["horizons"].get("100", {})
            h25 = ev["part3_next"]["horizons"].get("25", {})
            p3_m = float(h100["post_mean"]) if h100.get("ok") else (float(h25["post_mean"]) if h25.get("ok") else float(p2_S["post_mean"]))
            p3_sd = float(h100["post_sd"]) if h100.get("ok") else (float(h25["post_sd"]) if h25.get("ok") else float(p2_S["post_sd"]))
            p3_25_m = float(h25["post_mean"]) if h25.get("ok") else p3_m
            p3_25_sd = float(h25["post_sd"]) if h25.get("ok") else p3_sd

            a0, a1 = int(st_s[idx_s]), int(en_s[idx_s])
            kk = a1 - a0
            rec_rows.append(dict(
                n_h=n_h, K=kk,
                y_raw_all=float(s_yraw[a0:a1].mean()),
                y_cor_all=float(s_ycor[a0:a1].mean()),
                y_raw_25=float(s_yraw[a0 : a0 + 25].mean()) if kk >= 25 else float("nan"),
                y_cor_25=float(s_ycor[a0 : a0 + 25].mean()) if kk >= 25 else float("nan"),
                y_raw_50=float(s_yraw[a0 : a0 + 50].mean()) if kk >= 50 else float("nan"),
                y_cor_50=float(s_ycor[a0 : a0 + 50].mean()) if kk >= 50 else float("nan"),
                y_raw_100=float(s_yraw[a0 : a0 + 100].mean()) if kk >= 100 else float("nan"),
                y_cor_100=float(s_ycor[a0 : a0 + 100].mean()) if kk >= 100 else float("nan"),
                raw_mean=raw_m, raw_eb=raw_eb,
                p1_m=float(p1["post_mean"]), p1_sd=float(p1["post_sd"]),
                p2t_m=float(p2_tech["post_mean"]), p2t_sd=float(p2_tech["post_sd"]),
                p2s_m=float(p2_S["post_mean"]), p2s_sd=float(p2_S["post_sd"]),
                p3_m=p3_m, p3_sd=p3_sd, p3_25_m=p3_25_m, p3_25_sd=p3_25_sd,
                has_tech=bool("tech" in p2_all),
            ))

        rdf = pl.DataFrame(rec_rows)

        # ---- 检验二：账号层跨期赛马 ----
        for kmin in k_mins:
            sub = rdf.filter(pl.col("K") >= kmin)
            if sub.height < 20:
                continue
            # 总体 + 按历史局数分层
            strata = [("all", sub)]
            if room == "jade":
                strata += [
                    ("short_50_150", sub.filter((pl.col("n_h") >= 50) & (pl.col("n_h") < 150))),
                    ("mid_150_300", sub.filter((pl.col("n_h") >= 150) & (pl.col("n_h") < 300))),
                    ("long_300p", sub.filter(pl.col("n_h") >= 300)),
                ]
            else:
                strata += [
                    ("short_100_300", sub.filter((pl.col("n_h") >= 100) & (pl.col("n_h") < 300))),
                    ("mid_300_1000", sub.filter((pl.col("n_h") >= 300) & (pl.col("n_h") < 1000))),
                    ("long_1000p", sub.filter(pl.col("n_h") >= 1000)),
                ]

            for sname, df_s in strata:
                if df_s.height < 20:
                    continue
                w = df_s["K"].to_numpy().astype(np.float64)
                w_eq = np.ones_like(w)
                for target_name, col_y in (("uncorrected_real", "y_raw_all"), ("corrected_referee", "y_cor_all")):
                    y = df_s[col_y].to_numpy()
                    m_raw = df_s["raw_mean"].to_numpy()
                    m_raweb = df_s["raw_eb"].to_numpy()
                    m_p1 = df_s["p1_m"].to_numpy()
                    m_p2t = df_s["p2t_m"].to_numpy()
                    m_p2s = df_s["p2s_m"].to_numpy()
                    m_p3 = df_s["p3_m"].to_numpy()

                    d_p1_raweb, lo1, hi1 = _boot_mse_diff(y, m_raweb, m_p1, w, rng)
                    d_p3_p1, lo2, hi2 = _boot_mse_diff(y, m_p1, m_p3, w, rng)
                    d_p3_raweb, lo3, hi3 = _boot_mse_diff(y, m_raweb, m_p3, w, rng)
                    row = dict(
                        room=room, K_min=kmin, stratum=sname, target=target_name,
                        n_acc=int(df_s.height), total_sealed_games=int(w.sum()),
                        wmse_raw=round(_wmean((y - m_raw) ** 2, w), 2),
                        wmse_raw_eb=round(_wmean((y - m_raweb) ** 2, w), 2),
                        wmse_p1_cor=round(_wmean((y - m_p1) ** 2, w), 2),
                        wmse_p2_tech=round(_wmean((y - m_p2t) ** 2, w), 2),
                        wmse_p2_S=round(_wmean((y - m_p2s) ** 2, w), 2),
                        wmse_p3_next=round(_wmean((y - m_p3) ** 2, w), 2),
                        eqmse_raw_eb=round(_wmean((y - m_raweb) ** 2, w_eq), 2),
                        eqmse_p1_cor=round(_wmean((y - m_p1) ** 2, w_eq), 2),
                        eqmse_p3_next=round(_wmean((y - m_p3) ** 2, w_eq), 2),
                        wcorr_raw_eb=round(_wcorr(m_raweb, y, w), 4),
                        wcorr_p1_cor=round(_wcorr(m_p1, y, w), 4),
                        wcorr_p2_tech=round(_wcorr(m_p2t, y, w), 4),
                        wcorr_p3_next=round(_wcorr(m_p3, y, w), 4),
                        diff_p1_vs_raweb=round(d_p1_raweb, 2), ci_p1_vs_raweb=f"[{lo1:+.2f}, {hi1:+.2f}]",
                        diff_p3_vs_p1=round(d_p3_p1, 2), ci_p3_vs_p1=f"[{lo2:+.2f}, {hi2:+.2f}]",
                        diff_p3_vs_raweb=round(d_p3_raweb, 2), ci_p3_vs_raweb=f"[{lo3:+.2f}, {hi3:+.2f}]",
                        pass_p1_gt_raw=(d_p1_raweb > 0 and lo1 > 0),
                        pass_p3_gt_p1=(d_p3_p1 > 0 and lo2 > 0),
                    )
                    t2_race_rows.append(row)
                    if sname == "all" and target_name == "uncorrected_real":
                        note(
                            f"  [检验二·赛马] {room} K>={kmin} (n={df_s.height:,}): "
                            f"wMSE raw_eb={row['wmse_raw_eb']:.2f} → p1={row['wmse_p1_cor']:.2f} "
                            f"→ p2_tech={row['wmse_p2_tech']:.2f} → p3={row['wmse_p3_next']:.2f} | "
                            f"p1>raw: {row['ci_p1_vs_raweb']} | p3>p1: {row['ci_p3_vs_p1']} | wcorr p3={row['wcorr_p3_next']:.3f}"
                        )

        # ---- 检验三：区间覆盖、斜率校准与两人比较把握校准 ----
        horizons = [("any_K20p", 20, "y_raw_all", "y_cor_all", None)]
        if room == "jade":
            horizons += [("fixed_K25", 25, "y_raw_25", "y_cor_25", 25), ("fixed_K100", 100, "y_raw_100", "y_cor_100", 100)]
        else:
            horizons += [("fixed_K50", 50, "y_raw_50", "y_cor_50", 50), ("fixed_K100", 100, "y_raw_100", "y_cor_100", 100)]

        c80_lo, c80_hi = (0.77, 0.83) if room == "jade" else (0.75, 0.85)
        c95_lo, c95_hi = (0.92, 0.98) if room == "jade" else (0.90, 0.99)

        for hname, kmin, col_yr, col_yc, k_fix in horizons:
            sub = rdf.filter(pl.col("K") >= kmin)
            if sub.height < 20:
                continue
            k_vec = np.full(sub.height, float(k_fix)) if k_fix is not None else sub["K"].to_numpy().astype(np.float64)
            for target_name, col_y, s2_fut in (("uncorrected_real", col_yr, s2_raw_room), ("corrected_referee", col_yc, s2_cor_room)):
                y = sub[col_y].to_numpy()
                w = k_vec
                models = [
                    ("part1_cor", sub["p1_m"].to_numpy(), sub["p1_sd"].to_numpy()),
                    ("part2_tech", sub["p2t_m"].to_numpy(), sub["p2t_sd"].to_numpy()),
                    ("part2_S", sub["p2s_m"].to_numpy(), sub["p2s_sd"].to_numpy()),
                    (
                        "part3_next",
                        sub["p3_25_m"].to_numpy() if k_fix == 25 else sub["p3_m"].to_numpy(),
                        sub["p3_25_sd"].to_numpy() if k_fix == 25 else sub["p3_sd"].to_numpy(),
                    ),
                ]
                for mname, pm, psd in models:
                    obs_sd = np.sqrt(psd ** 2 + s2_fut / k_vec)
                    err = np.abs(y - pm)
                    c80 = float(np.mean(err <= PE.Z80 * obs_sd))
                    c95 = float(np.mean(err <= PE.Z95 * obs_sd))
                    slp, slo, shi = _boot_slope(pm, y, w, rng)
                    t3_calib_rows.append(dict(
                        room=room, horizon=hname, target=target_name, model=mname,
                        n_acc=int(sub.height),
                        cov80=round(c80, 4), cov95=round(c95, 4),
                        slope=round(slp, 3), slope_ci=f"[{slo:.3f}, {shi:.3f}]",
                        pass_cov80=(c80_lo <= c80 <= c80_hi),
                        pass_cov95=(c95_lo <= c95 <= c95_hi),
                        pass_slope_incl_1=(slo <= 1.0 <= shi),
                    ))
                    if target_name == "uncorrected_real" and mname in ("part1_cor", "part3_next"):
                        note(
                            f"  [检验三·覆盖] {room} {hname} {mname} (n={sub.height:,}): "
                            f"cov80={c80:.3f}, cov95={c95:.3f}, slope={slp:.3f} [{slo:.3f},{shi:.3f}]"
                        )

            # 两人比较把握校准（基于 part3_next 对封存期未来实际高低；抽样 50,000 对 + 账号自助法标准误）
            pm = (sub["p3_25_m"].to_numpy() if k_fix == 25 else sub["p3_m"].to_numpy())
            psd = (sub["p3_25_sd"].to_numpy() if k_fix == 25 else sub["p3_sd"].to_numpy())
            for target_name, col_y, s2_fut in (("uncorrected_real", col_yr, s2_raw_room), ("corrected_referee", col_yc, s2_cor_room)):
                y = sub[col_y].to_numpy()
                n = len(y)
                n_pairs = min(80000, n * (n - 1) // 2)
                ia = rng.integers(0, n, size=n_pairs)
                ib = rng.integers(0, n, size=n_pairs)
                m_ne = ia != ib
                ia, ib = ia[m_ne], ib[m_ne]
                diff_m = pm[ia] - pm[ib]
                # 统一定向为预测高者在前
                swap = diff_m < 0
                ia2 = np.where(swap, ib, ia)
                ib2 = np.where(swap, ia, ib)
                dm = pm[ia2] - pm[ib2]
                sd_fut_pair = np.sqrt(psd[ia2] ** 2 + psd[ib2] ** 2 + s2_fut / k_vec[ia2] + s2_fut / k_vec[ib2])
                from scipy.stats import norm
                p_pred = norm.cdf(dm / np.maximum(sd_fut_pair, 1e-9))
                won = (y[ia2] > y[ib2]).astype(np.float64) + 0.5 * (y[ia2] == y[ib2]).astype(np.float64)

                # 预测把握 >= 0.70 合并档 + 全对合并档
                for bname, mask in (("pred_ge_0.70", p_pred >= 0.70), ("pred_ge_0.60", p_pred >= 0.60), ("all_pairs", np.ones(len(p_pred), bool))):
                    cnt = int(mask.sum())
                    if cnt < 100:
                        continue
                    mp = float(p_pred[mask].mean())
                    ma = float(won[mask].mean())
                    # 用账号重抽样估标准误（避免把配对当独立样本低估标准误！）
                    # 简化：按账号编号分 20 折刀切
                    acc_fold20 = np.arange(n) % 20
                    jk = []
                    for ff in range(20):
                        mf = mask & (acc_fold20[ia2] != ff) & (acc_fold20[ib2] != ff)
                        if mf.sum() >= 20:
                            jk.append(float(won[mf].mean() - p_pred[mf].mean()))
                    se_jk = float(math.sqrt(19.0 / 20.0 * sum((v - np.mean(jk)) ** 2 for v in jk))) if len(jk) >= 10 else float(math.sqrt(ma * (1 - ma) / cnt))
                    diff_pa = ma - mp
                    z_pa = diff_pa / max(se_jk, 1e-9)
                    t3_pair_rows.append(dict(
                        room=room, horizon=hname, target=target_name, bin=bname,
                        n_acc=n, n_pairs=cnt,
                        pred_prob=round(mp, 4), actual_win=round(ma, 4),
                        diff=round(diff_pa, 4), se_jackknife=round(se_jk, 4), z=round(z_pa, 2),
                        pass_within_2se=(abs(z_pa) <= 2.0),
                    ))
                    if target_name == "uncorrected_real" and bname == "pred_ge_0.70":
                        note(f"  [检验三·两人] {room} {hname} (p>=0.70, pairs={cnt:,}): pred={mp:.4f}, actual={ma:.4f}, diff={diff_pa:+.4f}, z={z_pa:+.2f}")

    # 写入全部汇总表（强制隐私检查：每格账号 >= 20）
    _write_csv(RES_DIR / "test1_replay_calib.csv", t1_replay_rows, check_min_acc=False)
    _write_csv(RES_DIR / "test1_luck_metrics.csv", t1_luck_rows, check_min_acc=False)
    _write_csv(RES_DIR / "test1_unpredictability.csv", t1_unpred_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test2_account_race.csv", t2_race_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test3_interval_calib.csv", t3_calib_rows, check_min_acc=True)
    _write_csv(RES_DIR / "test3_pairwise_calib.csv", t3_pair_rows, check_min_acc=True)

    summary = dict(
        manifest_sha256=manifest_sha,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        sealed_packs=[f"{r}-{y}" for r, y in ALLOWED_PACKS],
        excluded_packs=["throne-2025 (mislabeled Tenhou 2024)", "all Tenhou 2025/2026 (strictly sealed)"],
        test1_replay=t1_replay_rows,
        test1_luck=t1_luck_rows,
        test1_unpred=t1_unpred_rows,
        test2_race=t2_race_rows,
        test3_calib=t3_calib_rows,
        test3_pair=t3_pair_rows,
    )
    (RES_DIR / "exam_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    note(f"[5/5 eval] 全部完成！汇总已写入 {RES_DIR}")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="DOC-4-MS / ACC-4-MS 雀魂 2025–2026 封存盲测流水线")
    ap.add_argument("--stage", default="all", choices=["all", "catalog", "replay", "feats", "luck", "eval"])
    ap.add_argument("--procs", type=int, default=8)
    args = ap.parse_args()

    manifest_sha = verify_freeze_manifest()
    frozen_ctx = authorize_sealed_majsoul_only()

    if args.stage in ("all", "catalog"):
        fmt_summary = stage_catalog(procs=min(3, args.procs))
    else:
        fmt_summary = json.loads((SEALED / "catalog_summary.json").read_text(encoding="utf-8"))

    if args.stage in ("all", "replay"):
        active_caches = stage_replay(fmt_summary, procs=min(3, args.procs))
    else:
        active_caches = [tuple(x) for x in json.loads((SEALED / "active_caches.json").read_text(encoding="utf-8"))]

    if args.stage in ("all", "feats"):
        stage_feats(active_caches, procs=args.procs)

    if args.stage in ("all", "luck"):
        stage_luck(active_caches, frozen_ctx)

    if args.stage in ("all", "eval"):
        stage_eval(frozen_ctx, manifest_sha)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
