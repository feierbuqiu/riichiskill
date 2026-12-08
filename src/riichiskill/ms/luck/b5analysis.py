"""MS-5 第一步的分析：A 通道（装作旧格式）各（房间，年份）的数据块、起家常数、各计分的矩累计与表。

数据块 part（一个（房间，年份）里 b5apply 处理过的对局，对局序号升序）：
  games、game_id、fold、era、pre_rank、pre_pts、rank0（真实终局名次 0..3）、fpts（真实终局点数）、n_kyoku、
  cls (ng,6,20) 六个节点类（deal0 deal1 ind0 ind1 draw0 draw1，开杠之前）的合计（名次 16 + 素点 4，绝对座位）、clsT 同形的孪生、
  ak (ng,3,20) 开杠之后的摸牌（第 0 组、第 1 组）与杠宝牌指示牌节点的合计（全信息，A 通道独有）、wrong (ng,20) 开杠之前、不在最后小局里的节点合计（植入错误“只算不是最后小局的节点”）、
  ura (ng,4,5) MS-4 的里宝修正（名次 4 + 素点 1，绝对座位）、cnt (ng,3,2,2)。
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import b5common as C
from . import b5data as BD
from . import b5stats as S
from riichiskill.ms.luck import common as C4


def start_constants(parts: dict | None = None, force: bool = False) -> dict:
    """起家常数（A 通道指定牌时期对局上估出，两折分开）：rank (2,4,4)[折][座位][名次] = P(pre_rank = 名次 | 座位) − 1/4；pts (2,4)[折][座位] = E[ceil((pre_pts − 25000)/1000) | 座位] − 总平均。
    折号 = 对局的折（common.fold_of）；折 f 的对局用折 1 − f 的常数（与网络的交叉拟合同一做法；B 通道的对局同一规则）。"""
    p = S.start_const_path()
    if p.exists() and not force:
        z = np.load(p)
        return dict(rank=z["rank"], pts=z["pts"], n=z["n"])
    cnt = np.zeros((2, 4, 4))
    sp = np.zeros((2, 4))
    n = np.zeros(2)
    for room, year in C.A_ROOM_YEARS:
        yd = BD.A5Year(room, year, need_feats=False)
        m = yd.use & (yd.gt["era"] == 0)
        idx = np.flatnonzero(m)
        f = yd.gt["fold"][idx].astype(np.int64)
        pr = yd.pre_rank[idx].astype(np.int64) - 1
        x = np.ceil((yd.pre_pts[idx] - 25000.0) / 1000.0 - 1e-9)
        for k in (0, 1):
            sel = f == k
            n[k] += sel.sum()
            for s in range(4):
                for r in range(4):
                    cnt[k, s, r] += (pr[sel, s] == r).sum()
                sp[k, s] += x[sel, s].sum()
    rank = cnt / n[:, None, None] - 0.25
    pts = sp / n[:, None]
    pts = pts - pts.mean(1, keepdims=True)
    np.savez(p, rank=rank, pts=pts, n=n)
    return dict(rank=rank, pts=pts, n=n)


def start_part(fold: np.ndarray, w: np.ndarray, has_pts: bool, sc: dict) -> tuple[np.ndarray, np.ndarray]:
    """每个对局的起家项在计分 w 上的名次部分 R (ng,4) 与素点部分 P (ng,4)；折 f 的对局用折 1 − f 的常数。"""
    src = 1 - fold.astype(np.int64)
    R = np.einsum("gsr,r->gs", sc["rank"][src], w)
    P = sc["pts"][src] if has_pts else np.zeros_like(R)
    return R, P


def ura_arrays(room: str, year: int, ids: np.ndarray) -> np.ndarray:
    """MS-4 的里宝修正（A1 导出表）→ (ng,4,5)：名次 4 个分量 + 素点（座位 × 5）。"""
    t = pq.read_table(C4.RUN / "corrections" / f"A1_{room}_{year}.parquet", columns=["game_id", "seat", "ura_r1", "ura_r2", "ura_r3", "ura_r4", "ura_pts"])
    gid = t["game_id"].to_numpy(zero_copy_only=False).reshape(-1, 4)[:, 0]
    pos = pc.index_in(pa.array(ids.astype(str)), value_set=pa.array(gid)).to_numpy(zero_copy_only=False)
    assert not np.isnan(pos.astype(float)).any(), "里宝导出表缺对局"
    pos = pos.astype(np.int64)
    seat = t["seat"].to_numpy().reshape(-1, 4)
    assert (seat == np.arange(4)[None, :]).all()
    arr = np.stack([t[c].to_numpy().reshape(-1, 4) for c in ("ura_r1", "ura_r2", "ura_r3", "ura_r4", "ura_pts")], axis=-1).astype(np.float64)
    return arr[pos]


def a_part(room: str, year: int, tag: str = "A5", with_ura: bool = True) -> dict | None:
    sh = S.load_shards(tag, f"{room}-{year}")
    if sh is None:
        return None
    yd = BD.A5Year(room, year, need_feats=False)
    g = sh["games"]
    gt = yd.gt
    acc = sh["acc"].astype(np.float64)
    cls = S.class_sums(acc)
    ak = np.zeros((len(g), 3, C.NVAL))
    ak[:, 0] = acc[:, [C.slot_id(2, 0, 1, 0), C.slot_id(2, 0, 1, 1)]].sum(1)
    ak[:, 1] = acc[:, [C.slot_id(2, 1, 1, 0), C.slot_id(2, 1, 1, 1)]].sum(1)
    ak[:, 2] = acc[:, [C.slot_id(1, gg, 1, ll) for gg in (0, 1) for ll in (0, 1)]].sum(1)
    wrong = np.zeros((len(g), C.NVAL))
    for cat in range(3):
        for grp in (0, 1):
            wrong += acc[:, C.slot_id(cat, grp, 0, 0)]
    part = dict(room=room, year=year, games=g, game_id=gt["game_id"][g].astype(str), fold=gt["fold"][g], era=gt["era"][g], pre_rank=yd.pre_rank[g], pre_pts=yd.pre_pts[g],
                rank0=gt["ranks"][g], fpts=gt["pts"][g], n_kyoku=yd.cnt[g], cls=cls, ak=ak, wrong=wrong, cnt=sh["cnt"], stats=sh["stats"], adj=sh["adj"],
                cells={k: v for k, v in sh.items() if k.startswith(("cell_", "sim_cell_"))})
    if "accT" in sh:
        part["clsT"] = S.class_sums(sh["accT"].astype(np.float64))
    if with_ura:
        part["ura"] = ura_arrays(room, year, part["game_id"])
    return part


B_TIERS = ("p1", "p2", "p3")


def b_part(year: int, tag: str = "B5", tiers=B_TIERS, with_cells: bool = True) -> dict | None:
    """B 通道（玉之间旧格式）一年的数据块：各档分片合并，对局序号升序；与 a_part 同样的键（没有的量取 0：真实终局名次、开杠之后、里宝、植入错误）。
    没有任何分片返回 None。tiers：要合并的档。stats 为各分片 stats 的列表（含 net_fold）。"""
    from . import b5data as BD
    shs = []
    for t in tiers:
        sh = S.load_shards(tag, f"B-jade-{year}-{t}")
        if sh is not None:
            sh["tier"] = np.full(len(sh["games"]), int(t[1]), np.int8)
            shs.append(sh)
    if not shs:
        return None
    g = np.concatenate([s["games"] for s in shs])
    order = np.argsort(g, kind="stable")
    cat = lambda k: np.concatenate([s[k] for s in shs], axis=0)[order]
    gt = BD.b_game_table(year)
    g = g[order]
    assert gt["keep"][g].all() and (np.diff(g) > 0).all(), "B 分片里有重复或不保留的对局"
    acc = cat("acc").astype(np.float64)
    part = dict(room="jade", year=year, channel="B", games=g, game_id=gt["game_id"][g].astype(str), fold=gt["fold"][g], era=gt["era"][g],
                pre_rank=gt["pre_rank"][g], pre_pts=gt["pre_pts"][g], rank0=np.zeros((len(g), 4), np.int8), fpts=np.zeros((len(g), 4)),
                n_kyoku=(gt["khi"] - gt["klo"])[g], cls=S.class_sums(acc), ak=np.zeros((len(g), 3, C.NVAL)), wrong=np.zeros((len(g), C.NVAL)),
                cnt=cat("cnt"), tier=cat("tier"), stats=[x for s in shs for x in s["stats"]], adj=sum(s["adj"] for s in shs))
    if "accT" in shs[0]:
        part["clsT"] = S.class_sums(cat("accT").astype(np.float64))
    if with_cells:
        part["cells"] = {k: sum(s[k] for s in shs) for k in shs[0] if k.startswith(("cell_", "sim_cell_"))}
    return part


def z_columns(part: dict, w: np.ndarray, has_pts: bool, sc: dict, twin: bool = False) -> np.ndarray:
    """(ng,4,D) 矩累计的列（见 b5stats.COLS）。twin=True 时节点类取孪生（起家不变；Y 照旧）。"""
    ng = len(part["games"])
    Z = np.zeros((ng, 4, S.D))
    Z[..., S.CI["Y"]] = S.score_Y(part["pre_rank"], part["pre_pts"], w, has_pts)
    Z[..., S.CI["Yf"]] = S.score_final(part["rank0"], part["fpts"], w, has_pts)
    R0, P0 = start_part(part["fold"], w, has_pts, sc)
    Z[..., S.CI["start"]] = R0 + P0
    X = part["clsT"] if twin else part["cls"]
    for i, name in enumerate(C.CLASSES[1:]):
        R, P = S.project(X[:, i], w, has_pts)
        Z[..., S.CI[name + "_R"]] = R
        Z[..., S.CI[name + "_P"]] = P
    for j, name in enumerate(("ak_draw0", "ak_draw1", "ak_ind")):
        R, P = S.project(part["ak"][:, j], w, has_pts)
        Z[..., S.CI[name]] = R + P
    if "ura" in part:
        R = part["ura"][..., :4] @ w
        Z[..., S.CI["ura"]] = R + (part["ura"][..., 4] if has_pts else 0.0)
    R, P = S.project(part["wrong"], w, has_pts)
    Z[..., S.CI["wrong"]] = R + P + R0 + P0
    return Z
