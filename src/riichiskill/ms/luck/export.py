"""分片结果的合并、按对局合计、起家项，以及（对局，座位）表的导出。

导出格式与天凤的 VAL-3a 相同（riichiskill.luck2 的 70_export.py）：每（对局，座位）一行，列
  game_id（字符串）、seat（起始座位 0..3，int8）、final_rank（1..4，int8）、n_kyoku（int16）、
  <类别>_r1..<类别>_r4（类别 ∈ start、deal、ind、draw、ura，float32）。
一个（对局，座位）的名次指示量 e_{名次} 修正后 = e_{名次} − Σ_类别 <类别>_r。素点部分另有 <类别>_pts 列（千点，float32）。
"""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import common as C


def load_shards(files: list[str]) -> dict:
    """合并 10_apply.py 的分片文件：行数组按分片顺序连接，格子累计量与相邻乘积求和。stats 为各分片 stats 的列表。"""
    out = {"stats": [], "adj": np.zeros(3)}
    parts: dict[str, list] = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        out["stats"].append(json.loads(str(z["stats"])))
        out["adj"] = out["adj"] + z["adj"]
        for k in z.files:
            if k in ("stats", "adj"):
                continue
            parts.setdefault(k, []).append(z[k])
    for k, v in parts.items():
        if k.startswith("cell_") or k.startswith("sim_cell_"):
            out[k] = np.sum(v, axis=0)
        else:
            out[k] = np.concatenate(v, axis=0)
    return out


def game_sums(rows: np.ndarray, L: np.ndarray, klo: np.ndarray, gi: np.ndarray, strict: bool = True) -> np.ndarray:
    """小局行上的 L (n,...) → 对局合计 (len(gi),...)，gi 是升序的对局序号。strict=False 时丢掉不在 gi 里的行。"""
    rows = np.asarray(rows, np.int64)
    g_of = np.searchsorted(klo, rows, side="right") - 1
    pos = np.searchsorted(gi, g_of)
    ok = (pos < len(gi)) & (gi[np.minimum(pos, len(gi) - 1)] == g_of)
    if strict and not ok.all():
        raise ValueError(f"{int((~ok).sum())} 个小局行不在选中的对局里")
    shape = L.shape[1:]
    flat = L.reshape(len(rows), -1).astype(np.float64)
    out = np.zeros((len(gi), flat.shape[1]))
    for c in range(flat.shape[1]):
        out[:, c] = np.bincount(pos[ok], weights=flat[ok, c], minlength=len(gi))
    return out.reshape((len(gi),) + shape)


def start_matrix(yc, gi: np.ndarray, gname: str = "G3", device: str = "cuda") -> np.ndarray:
    """每个对局第一个小局的 G 值 (len(gi),4,4)（座位 × 名次）；起家项 = 这个矩阵 − 1/4。"""
    from riichiskill.luck2 import gtab as GT
    from riichiskill.value.features import make_states
    first = yc.g["kyoku_lo"][gi].astype(np.int64)
    kt = yc.kyoku_table(["bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    c = {k: kt.column(k).to_numpy()[first] for k in kt.column_names}
    pts = np.stack([c[f"score{i}"] for i in range(4)], axis=1)
    X = make_states(c["bakaze"], c["kyoku"], c["honba"], c["kyotaku"], c["oya"], pts)
    return GT.g_of_states(gname, X, device=device).astype(np.float64)


_START_PTS = {}


def start_pts_means() -> np.ndarray:
    """素点部分起家项的唯一入口：每折、每个起始座位的期望“(终局点数 − 25000) ÷ 1000”减去四个座位的平均，(折, 座位)，四座合计为 0。
    2026-12-07 以前这个函数返回未减四座平均的值，开发期的 start_pts 另外减了，封存脚本 scripts/checks/ms_sealed_eval.py 却直接用了它，
    王座之间 2026 的起家项因此每个座次差一个常数（约 −0.012 分），预先登记的类别均值检验没有通过（外部审阅 2026-12-07 指出）。
    现在中心化只在这里做一次，所有调用方拿到的都是四座合计为 0 的值。"""
    m = _raw_start_pts_means()
    return m - m.mean(1, keepdims=True)


def _raw_start_pts_means() -> np.ndarray:
    """未中心化的座位平均：A 通道全部保留对局里这一折的座位平均（某一折的对局用另一折的平均，交叉拟合）。只供 start_pts_means 使用。"""
    if "m" not in _START_PTS:
        from . import data as D
        n = np.zeros((2, 4))
        s = np.zeros((2, 4))
        for room, year in C.ROOM_YEARS:
            gt = D.game_table(room, year)
            m = gt["keep"]
            x = (gt["pts"][m].astype(np.float64) - 25000.0) / 1000.0
            f = gt["fold"][m].astype(np.int64)
            for k in (0, 1):
                s[k] += x[f == k].sum(0)
                n[k] += (f == k).sum()
        _START_PTS["m"] = s / n                                                   # (折, 座位)，n 的四列相同
    return _START_PTS["m"]


def start_pts(gt: dict, gi: np.ndarray) -> np.ndarray:
    """(len(gi), 4)：每个对局四个座位的素点起家项 = 另一折的座位平均减四座平均（start_pts_means 已中心化，四座位合计为 0）。"""
    m = start_pts_means()
    f = gt["fold"][gi].astype(np.int64)
    return m[1 - f]


def write_parquet(path, game_ids, ranks0: np.ndarray, n_kyoku: np.ndarray, sums: dict, meta: dict, pts: dict | None = None) -> None:
    """sums：{类别: (ng,4,4)}；ranks0：(ng,4) 名次 0..3；pts：{类别: (ng,4)} 素点部分（千点，可选）。"""
    ng = len(game_ids)
    cols = {
        "game_id": pa.array(np.repeat(np.asarray(game_ids, dtype=object), 4), pa.string()),
        "seat": pa.array(np.tile(np.arange(4, dtype=np.int8), ng)),
        "final_rank": pa.array((ranks0 + 1).astype(np.int8).reshape(-1)),
        "n_kyoku": pa.array(np.repeat(n_kyoku.astype(np.int16), 4)),
    }
    for c in C.CATS:
        v = sums[c].reshape(ng * 4, 4)
        for r in range(4):
            cols[f"{c}_r{r + 1}"] = pa.array(v[:, r].astype(np.float32))
    if pts:
        for c in C.CATS:
            cols[f"{c}_pts"] = pa.array(pts[c].reshape(ng * 4).astype(np.float32))
    tbl = pa.table(cols).replace_schema_metadata({k.encode(): str(v).encode() for k, v in meta.items()})
    tmp = str(path) + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    import os
    os.replace(tmp, path)
