"""训练样本池（第 2 级起）：kernel3 给出的随机节点记录 + 节点之前的整个桌面，按年份、按桶存成 npz。

目录：RUN_ROOT/pool/<节点类>/<train|val>/...
  train：非验证集对局，文件 pool/<类>/train/b<桶号>/<年>.npz（桶 = 随机划分，同一年的样本散在各个桶里，训练时一个桶一个块，块里已经混合了所有年份）
  val  ：验证集对局，文件 pool/<类>/val/<年>.npz
节点类：draw（摸牌与岭上牌）、ind（开局与杠宝牌指示牌）、deal（配牌）。抽样规则与第 0、1 级的 30_extract.py 完全相同
（摸牌：事件下标哈希 < 抽样率；指示牌：小局行号哈希 25%；配牌：每个小局一个、小局行号哈希 25%），所以第 0–1 级与第 2 级起训练用的是同一批节点。
摸牌记录里的 h16 是抽样用的哈希值（16 位）：取 h16 < 阈值 即得嵌套的更小样本（学习曲线的数据量对照）。

字段（行 = 节点；座位一律是绝对座位，换成相对座位在 GPU 上做）：
  draw: ctx int16(N,48)  hand uint8(N,4,13)  meld uint8(N,4,4)  rflag int64(N,4)  recent uint8(N,4,6)  riich uint8(N,4)  dora uint8(N,5)
        mask int64(N,4)  n37p uint8(N,19)  tile int8  act int8  leak int8(N,2)  krow int32  h16 uint16  y3 float16(N,16)  y2 float16(N,16)
  ind : ctx、hand、meld、rflag、recent、riich、dora、mask 同上；n int8(N,37)  inc int8(N,4)（实际指示牌带来的宝牌增量）  tile int8  krow int32  y3  y2
  deal: ctx（开局指示牌节点的上下文）  hand uint8(N,4,13)（实际发到各座位的手牌）  mask int64(N,4)  kdeal int16(N,32)  krow int32  y3  y2
y3 / y2：G3 / G2 值表里该小局的效用 u = m_end − m_start，(N, 4×4)，绝对座位 × 名次。
"""
from __future__ import annotations

import numpy as np

from . import common as C
from . import gtab as GT
from .prep import YearData, run_chunk3

NB = 12                                   # 训练桶数
DRAW_KEYS = ("ctx", "hand", "meld", "rflag", "recent", "riich", "dora", "mask", "n37p", "tile", "act", "leak", "krow", "h16", "y3", "y2")
IND_KEYS = ("ctx", "hand", "meld", "rflag", "recent", "riich", "dora", "mask", "n", "inc", "tile", "krow", "y3", "y2")
DEAL_KEYS = ("ctx", "hand", "mask", "kdeal", "krow", "y3", "y2")
KEYS = dict(draw=DRAW_KEYS, ind=IND_KEYS, deal=DEAL_KEYS)


def hash16_np(idx: np.ndarray, seed: int) -> np.ndarray:
    """与 kernel3._hash16 相同的哈希（16 位），idx 是整年的事件下标。"""
    x = (idx.astype(np.uint64) + np.uint64(seed)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(29)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    return ((x >> np.uint64(40)) & np.uint64(0xFFFF)).astype(np.uint16)


def hash_rows(x: np.ndarray, salt: int) -> np.ndarray:
    """与 30_extract._hash_rows 相同（小局行号的哈希，16 位，int64）。"""
    z = (x.astype(np.uint64) + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15)
    z ^= z >> np.uint64(29)
    z *= np.uint64(0xBF58476D1CE4E5B9)
    return ((z >> np.uint64(40)) & np.uint64(0xFFFF)).astype(np.int64)


def draw_seed(year: int) -> int:
    return 1000 + year


def collect_chunk(yd: YearData, gi0: int, gi1: int, draw_q: int, ind_frac: float, deal_frac: float) -> dict:
    """一个对局块的样本，按“训练 / 验证”分开：{"train": {kind: {key: array}}, "val": ...}（y3、y2 在整年汇总时再取）。"""
    year = yd.year
    out = run_chunk3(yd, gi0, gi1, sample_q=draw_q, seed=draw_seed(year))
    assert out["status"] == 0
    isval = yd.gt["val"]
    dg = np.searchsorted(yd.g["kyoku_lo"], out["d_krow"], side="right") - 1
    dval = isval[dg]
    ig = np.searchsorted(yd.g["kyoku_lo"], out["i_krow"], side="right") - 1
    ival = isval[ig]
    sel_i = hash_rows(out["i_krow"].astype(np.int64) * 8 + (out["i_ev"] >= 0), 7 + year) < int(ind_frac * 65536)
    is_open = out["i_ev"] < 0
    sel_l = is_open & (hash_rows(out["i_krow"].astype(np.int64), 91 + year) < int(deal_frac * 65536))
    inc_act = out["i_inc"][np.arange(out["ni"]), out["i_tile"].astype(np.int64)]
    h16 = hash16_np(out["d_ev"].astype(np.int64), draw_seed(year))
    res = {}
    for tag, dm, im in (("train", ~dval, ~ival), ("val", dval, ival)):
        d = dict(ctx=out["d_ctx"][dm], hand=out["d_hand"][dm], meld=out["d_meld"][dm], rflag=out["d_rflag"][dm],
                 recent=out["d_recent"][dm], riich=out["d_riich"][dm], dora=out["d_dora"][dm], mask=out["d_mask"][dm],
                 n37p=out["d_n37p"][dm], tile=out["d_tile"][dm], act=out["d_act"][dm], leak=out["d_leak"][dm],
                 krow=out["d_krow"][dm], h16=h16[dm])
        m = im & sel_i
        i = dict(ctx=out["i_ctx"][m], hand=out["i_hand"][m], meld=out["i_meld"][m], rflag=out["i_rflag"][m],
                 recent=out["i_recent"][m], riich=out["i_riich"][m], dora=out["i_dora"][m], mask=out["i_mask"][m],
                 n=out["i_n"][m].astype(np.int8), inc=inc_act[m], tile=out["i_tile"][m], krow=out["i_krow"][m])
        m2 = im & sel_l
        kk = out["i_krow"][m2]
        l = dict(ctx=out["i_ctx"][m2], hand=out["i_hand"][m2], mask=out["i_mask"][m2],
                 kdeal=out["k_deal"][kk - out["k_lo"]], krow=kk)
        res[tag] = dict(draw=d, ind=i, deal=l)
    return res


def _cat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def targets_for(year: int, krow: np.ndarray, gname: str) -> np.ndarray:
    g = GT.g_tables(year, gname)
    u = g["m_end"][krow].astype(np.float32) - g["m_start"][krow].astype(np.float32)
    return u.reshape(len(krow), 16).astype(np.float16)


def write_year(year: int, draw_frac: float = 0.02, ind_frac: float = 0.25, deal_frac: float = 0.25, force: bool = False,
               chunk_games: int = 1500) -> str:
    """抽取并写出某一年的样本池。已有标记文件时跳过。返回 'skip' 或 'ok'。"""
    root = C.run_dir("pool")
    done = root / f"done_{year}.txt"
    if done.exists() and not force:
        return "skip"
    yd = YearData(year)
    q = int(round(draw_frac * 65536))
    acc = {"train": {k: [] for k in KEYS}, "val": {k: [] for k in KEYS}}
    for gi0, gi1 in yd.chunk_ranges(chunk_games):
        r = collect_chunk(yd, gi0, gi1, q, ind_frac, deal_frac)
        for tag in ("train", "val"):
            for kind in KEYS:
                acc[tag][kind].append(r[tag][kind])
    rng = np.random.default_rng(777 + year)
    counts = {}
    for tag in ("train", "val"):
        for kind in KEYS:
            d = _cat(acc[tag][kind])
            d["y3"] = targets_for(year, d["krow"], "G3")
            d["y2"] = targets_for(year, d["krow"], "G2")
            n = len(d["krow"])
            counts[(tag, kind)] = n
            if tag == "val":
                p = C.run_dir("pool", kind, "val") / f"{year}.npz"
                np.savez(p, **d)
                continue
            b = rng.integers(0, NB, n)
            order = np.argsort(b, kind="stable")
            bs = np.searchsorted(b[order], np.arange(NB + 1))
            for j in range(NB):
                sl = order[bs[j]:bs[j + 1]]
                p = C.run_dir("pool", kind, "train", f"b{j:02d}") / f"{year}.npz"
                np.savez(p, **{k: v[sl] for k, v in d.items()})
    done.write_text("\n".join(f"{t} {k} {n}" for (t, k), n in counts.items()) + "\n")
    return "ok"


def write_year_extra(year: int, lo_q: int = 1311, hi_q: int = 2622, force: bool = False, chunk_games: int = 1500) -> str:
    """摸牌样本池的扩充（只含训练对局的摸牌样本）：哈希值 h16 ∈ [lo_q, hi_q) 的节点，存到 pool_x/draw/train/b<桶>/<年>.npz。
    与 pool/ 里 h16 < lo_q 的样本合起来就是 h16 < hi_q 的嵌套样本（数据量加倍：lo_q = 1311 对应 2%，hi_q = 2622 对应 4%）。
    验证样本不扩充（评价与选模型仍用原来的验证样本）。已有标记文件时跳过。"""
    root = C.run_dir("pool_x")
    done = root / f"done_{year}.txt"
    if done.exists() and not force:
        return "skip"
    yd = YearData(year)
    isval = yd.gt["val"]
    acc = {k: [] for k in DRAW_KEYS if k not in ("y3", "y2")}
    for gi0, gi1 in yd.chunk_ranges(chunk_games):
        out = run_chunk3(yd, gi0, gi1, sample_q=hi_q, seed=draw_seed(year))
        assert out["status"] == 0
        dg = np.searchsorted(yd.g["kyoku_lo"], out["d_krow"], side="right") - 1
        h16 = hash16_np(out["d_ev"].astype(np.int64), draw_seed(year))
        m = (~isval[dg]) & (h16 >= lo_q) & (h16 < hi_q)
        d = dict(ctx=out["d_ctx"][m], hand=out["d_hand"][m], meld=out["d_meld"][m], rflag=out["d_rflag"][m],
                 recent=out["d_recent"][m], riich=out["d_riich"][m], dora=out["d_dora"][m], mask=out["d_mask"][m],
                 n37p=out["d_n37p"][m], tile=out["d_tile"][m], act=out["d_act"][m], leak=out["d_leak"][m],
                 krow=out["d_krow"][m], h16=h16[m])
        for k in acc:
            acc[k].append(d[k])
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d["y3"] = targets_for(year, d["krow"], "G3")
    d["y2"] = targets_for(year, d["krow"], "G2")
    n = len(d["krow"])
    rng = np.random.default_rng(778 + year)
    b = rng.integers(0, NB, n)
    order = np.argsort(b, kind="stable")
    bs = np.searchsorted(b[order], np.arange(NB + 1))
    for j in range(NB):
        sl = order[bs[j]:bs[j + 1]]
        p = C.run_dir("pool_x", "draw", "train", f"b{j:02d}") / f"{year}.npz"
        np.savez(p, **{k: v[sl] for k, v in d.items()})
    done.write_text(f"train draw {n}\n")
    return "ok"


def load_block(kind: str, buckets: list[int], years: list[int], thr: int | None = None, val: bool = False,
               root: str = "pool") -> dict:
    """读取若干个桶（val=True 时读验证样本，忽略 buckets）里指定年份的样本，拼成一个块。thr：只留 h16 < thr 的摸牌样本。
    root：pool（原样本池）或 pool_x（摸牌样本的扩充，见 write_year_extra）。"""
    parts = []
    for y in years:
        paths = [C.run_dir(root, kind, "val") / f"{y}.npz"] if val else \
            [C.run_dir(root, kind, "train", f"b{b:02d}") / f"{y}.npz" for b in buckets]
        for p in paths:
            z = np.load(p)
            d = {k: z[k] for k in z.files}
            if thr is not None and kind == "draw":
                keep = d["h16"] < thr
                d = {k: v[keep] for k, v in d.items()}
            parts.append(d)
    return _cat(parts)
