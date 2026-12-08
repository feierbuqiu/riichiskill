"""IND-4 数据层：把 DEC-5 的打法计数表（每个半庄座位 26 项 z 类特征的分子、分母）接到 IND-1 的账号半庄表的行上。

  王座之间：DEC-5 的 style_throne.npz 与 DEC-2 的 gametab 同一个行次序（账号、pos）；IND-1 的王座之间表是它的子集（至少 21 个半庄的账号），按（账号, pos）对上，
            核对日期、座位、半庄数相同。
  玉之间  ：style_jade.npz 按（账号, 日期, 对局序号）排序；IND-1 表的行 = 目录库座位表去掉空值、至少 21 个半庄的账号，按（账号, 日期, 对局序号, 对局编号, 座位）排序。
            用目录库座位表（只读）重建 IND-1 的行次序并核对，取到每行的对局序号，再按（账号, 日期, 对局序号）接到计数表；这个键只有一对重复，按次序分配。
结果存成 ~/riichiskill/ms/runs/ind4/style_<房间>_NUM.npy、_DEN.npy（int16，行 = IND-1 表的行，列 = DEC-5 的 26 项 z 类特征），
以及人群常数 consts_<房间>.npz（只用打法计数，不用任何结果）。个别账号的数只在这个运行目录里。
"""
from __future__ import annotations

import json
import time

import numpy as np
import polars as pl

from . import p_paths as PP4

import riichiskill.ms.skill  # noqa: F401,E402  必须先于下面的 DEC-5 模块（设好 numba 缓存目录）
from riichiskill.ms.skill import d5style as ST  # noqa: E402

F_Z = int(ST.F_Z)


def _paths(room: str):
    d = PP4.run_dir()
    return d / f"style_{room}_NUM.npy", d / f"style_{room}_DEN.npy", d / f"style_{room}_meta.json"


def _ind1(room: str, cols):
    return pl.read_parquet(PP4.RUN1 / f"{room}_games.parquet", columns=cols)


def build_throne(log=print) -> dict:
    t0 = time.time()
    z = np.load(PP4.DEC5_WORK / "style_throne.npz", allow_pickle=True)
    acc_g, pos_g, G_g = z["acc"].astype(np.int64), z["pos"].astype(np.int64), z["G"]
    key_g = acc_g * 100000 + pos_g
    if not np.all(np.diff(key_g) > 0):
        raise RuntimeError("style_throne 的行不是按（账号, pos）严格递增")
    df = _ind1("throne", ["acc", "pos", "G", "date"])
    acc_i, pos_i = df["acc"].to_numpy().astype(np.int64), df["pos"].to_numpy().astype(np.int64)
    key_i = acc_i * 100000 + pos_i
    j = np.searchsorted(key_g, key_i)
    if not (np.all(j < len(key_g)) and np.all(key_g[np.minimum(j, len(key_g) - 1)] == key_i)):
        raise RuntimeError("IND-1 王座之间表里有行在打法计数表里找不到")
    gt = np.load(PP4.DEC2_WORK / "gametab.npz", allow_pickle=True)
    chk = dict(G_equal=bool(np.array_equal(G_g[j], df["G"].to_numpy())), date_equal=bool(np.array_equal(gt["date"][j], df["date"].to_numpy())))
    if not (chk["G_equal"] and chk["date_equal"]):
        raise RuntimeError(f"王座之间对齐核对失败 {chk}")
    ix = np.asarray(ST.IDX_Z)
    NUMs = z["NUM"]
    NUM = np.ascontiguousarray(NUMs[j][:, ix])
    del NUMs
    DENs = z["DEN"]
    DEN = np.ascontiguousarray(DENs[j][:, ix])
    del DENs
    meta = dict(room="throne", rows=int(len(acc_i)), accounts=int(len(np.unique(acc_i))), style_rows=int(len(acc_g)), checks=chk, keys=[ST.FKEY[i] for i in ix])
    log(f"  王座之间：IND-1 行 {meta['rows']:,} 全部接上（打法计数表 {meta['style_rows']:,} 行）；半庄数与日期核对相同（{time.time() - t0:.0f} 秒）")
    return dict(NUM=NUM, DEN=DEN, meta=meta)


def build_jade(log=print) -> dict:
    from . import data as D
    t0 = time.time()
    seats = D.read_seats("jade")
    s, cnt = D.order_accounts(seats)
    df = _ind1("jade", ["acc", "pos", "date", "seat"])
    acc_i = df["acc"].to_numpy().astype(np.int64)
    date_i = df["date"].to_numpy().astype(np.int64)
    same = (np.array_equal(s["account_id"].to_numpy().astype(np.int64), acc_i) and np.array_equal(s["pos"].to_numpy(), df["pos"].to_numpy())
            and np.array_equal(s["date"].to_physical().cast(pl.Int32).to_numpy().astype(np.int64), date_i) and np.array_equal(s["seat"].to_numpy(), df["seat"].to_numpy()))
    if not same:
        raise RuntimeError("用目录库座位表重建的 IND-1 行次序与 IND-1 玉之间表不一致")
    gno_i = s["game_no"].to_numpy().astype(np.int64)
    del seats, s
    z = np.load(PP4.DEC5_WORK / "style_jade.npz", allow_pickle=True)
    sa, sd, sg = z["acc"].astype(np.int64), z["date"].astype(np.int64), z["game_no"].astype(np.int64)
    base = 17000
    key_s = (sa * 100000 + (sd - base)) * 10_000_000_000 + sg
    key_i = (acc_i * 100000 + (date_i - base)) * 10_000_000_000 + gno_i
    order = np.argsort(key_s, kind="stable")                 # 同一键的计数行保持计数表自己的次序（来源、年份、行号）
    ks = key_s[order]
    j = np.searchsorted(ks, key_i, side="left")
    # 同一键重复的行（IND-1 表里相邻）：按次序分配
    dupi = np.r_[False, key_i[1:] == key_i[:-1]]
    rank = np.zeros(len(key_i), np.int64)
    for k in np.flatnonzero(dupi):
        rank[k] = rank[k - 1] + 1
    j = j + rank
    okj = (j < len(ks)) & (ks[np.minimum(j, len(ks) - 1)] == key_i)
    if not okj.all():
        raise RuntimeError(f"IND-1 玉之间表里有 {int((~okj).sum())} 行在打法计数表里找不到")
    idx = order[j]
    ix = np.asarray(ST.IDX_Z)
    NUMs = z["NUM"]
    if NUMs.shape[1] != len(ix):
        raise RuntimeError(f"玉之间打法计数表有 {NUMs.shape[1]} 列，应为 {len(ix)}")
    NUM = NUMs[idx]
    del NUMs
    DENs = z["DEN"]
    DEN = DENs[idx]
    del DENs
    meta = dict(room="jade", rows=int(len(acc_i)), accounts=int(len(np.unique(acc_i))), style_rows=int(len(sa)), dup_keys_in_ind1=int(dupi.sum()),
                style_rows_unused=int(len(sa) - len(np.unique(idx))), keys=[str(k) for k in z["keys"]])
    log(f"  玉之间：IND-1 行 {meta['rows']:,} 全部接上（打法计数表 {meta['style_rows']:,} 行，未用 {meta['style_rows_unused']:,}；重复键 {meta['dup_keys_in_ind1']} 个）（{time.time() - t0:.0f} 秒）")
    return dict(NUM=NUM, DEN=DEN, meta=meta)


def build_aligned(room: str, log=print) -> dict:
    b = build_throne(log) if room == "throne" else build_jade(log)
    pn, pd_, pm = _paths(room)
    np.save(pn, b["NUM"])
    np.save(pd_, b["DEN"])
    pm.write_text(json.dumps(b["meta"], ensure_ascii=False), encoding="utf-8")
    return b["meta"]


def load_aligned(room: str, mmap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    pn, pd_, _ = _paths(room)
    mm = "r" if mmap else None
    return np.load(pn, mmap_mode=mm), np.load(pd_, mmap_mode=mm)


# ---------------------------------------------------------------------------------------------------------------
# 人群常数
# ---------------------------------------------------------------------------------------------------------------
def consts_path(room: str):
    return PP4.run_dir() / f"consts_{room}.npz"


def build_consts(room: str, g_min: int = 100, log=print) -> "ST.Consts":
    """王座之间：DEC-5 的 consts_global.npz 的 z 类部分（DEC-5 第一步用的就是它）。玉之间：按王座之间同样的办法（estimate_consts，g_min = 100 个抽到的半庄）
    用 IND-1 玉之间表里的全部账号的打法计数估出（只用打法计数）。"""
    if room == "throne":
        cG = ST.Consts.load(PP4.DEC5_WORK / "consts_global.npz")
        c = cG.take(np.asarray(ST.IDX_Z))
        c.meta = dict(c.meta, source="DEC-5 consts_global.npz（z 类部分）")
    else:
        NUM, DEN = load_aligned("jade", mmap=True)
        acc = _ind1("jade", ["acc"])["acc"].to_numpy().astype(np.int64)
        c = ST.estimate_consts(acc, NUM, DEN, mask=None, g_min=g_min, chunk=3)
        c.meta = dict(c.meta, source=f"IND-4：玉之间账号半庄表，g_min = {g_min}")
    c.save(consts_path(room))
    log(f"  {room} 人群常数：n_acc 中位 {np.median(c.n_acc):.0f}；k 中位 {np.median(c.k):.1f}（范围 {np.nanmin(c.k):.1f} – {np.nanmax(c.k):.1f}）")
    return c


def load_consts(room: str) -> "ST.Consts":
    return ST.Consts.load(consts_path(room))
