"""CORE-1b 第 7 步：用改动之后的代码重算 VAL-2 的修正项（天凤 2023 年缓存里前 N 个对局），
与 ~/riichiskill/runs/luck_baseline/corrections/main_2023.parquet 里同一批对局的行逐列比较。

方法与 scripts/luck/{50_apply,20_ura,70_export}.py、luck/stats.py 的 YearArr 相同（主集合 main：2023 年评价期，G3，
一等网络 nets/main/{draw,ind,deal}.pt），差别只有四处：
  * 设备参数全部是 "cpu"，并在导入 torch 之前把 CUDA_VISIBLE_DEVICES 置空，不用显卡；
  * 只处理缓存顺序里前 N 个对局（再与对局表的 keep 相与）；
  * 起家项（G(开局状态) − 1/4）也用 CPU 重算，而不是读 gtab/G3_2023.npz；
  * 结果只写在 ~/riichiskill/runs/core1b/val2_recompute/ 与 results/core1b/；不写 ~/riichiskill/runs/luck_baseline/，
    也不调用 luck.common.note（它会往 progress/VAL-2.txt 追加）。
比较分三层：
  1. 逐小局：apply 的 deal/ind/draw 与 corr/main_eval_2023.npz 里同一批小局行；里宝与 ura/G3_all_2023.npz 同一批行；
  2. 逐对局：起家项与 gtab/G3_2023.npz 的 m_start 取开局行；
  3. 最终：把（对局，座位）合计成与 70_export.py 相同的 20 列，与 corrections/main_2023.parquet 同一批对局的行逐列比较（验收用这一层）。
用法：run.sh core1b_val2_recompute.py [--games 2000] [--label cpu]
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""           # 必须在导入 torch 之前

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from riichiskill.luck import common as C
from riichiskill.luck import gtab as GT
from riichiskill.luck import nets as NT
from riichiskill.luck.apply import apply_year
from riichiskill.luck.prep import YearData
from riichiskill.luck.ura import ura_year
from riichiskill.value.features import make_states

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.path.expanduser("~/riichiskill/runs/luck_baseline"))             # 只读
OUT = Path(os.path.expanduser("~/riichiskill/runs/core1b/val2_recompute"))
RES = ROOT / "results" / "core1b"


def stat_block(d: np.ndarray, scale: np.ndarray) -> dict:
    d = np.asarray(d, np.float64).reshape(-1)
    return dict(n=int(d.size), max_abs_diff=float(d.max()) if d.size else 0.0, mean_abs_diff=float(d.mean()) if d.size else 0.0,
                p999_abs_diff=float(np.quantile(d, 0.999)) if d.size else 0.0,
                frac_exactly_equal=float((d == 0).mean()) if d.size else 1.0,
                max_abs_reference=float(np.abs(scale).max()) if scale.size else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--games", type=int, default=2000, help="缓存顺序里前多少个对局")
    ap.add_argument("--procs", type=int, default=3, help="里宝枚举的进程数（加上主进程共 4 个）")
    ap.add_argument("--workers", type=int, default=3, help="内核线程数")
    ap.add_argument("--threads", type=int, default=3, help="torch 的 CPU 线程数")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--label", default="cpu")
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    gname, year, dev = cfg["G"], a.year, a.device
    assert year in cfg["eval"], "只重算评价期的年份"
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    info = dict(label=a.label, set=a.set, year=year, G=gname, games_requested=a.games, device=dev)

    # ---- 对局选择：缓存顺序里前 N 个 ----
    yd = YearData(year)
    sel = np.zeros(yd.n_games, bool)
    sel[:a.games] = True
    keep = yd.gt["keep"] & sel
    info["games_in_cache_total"] = int(yd.n_games)
    info["games_kept"] = int(keep.sum())

    # ---- A. 里宝（先于 torch 的线程池，里面用 fork 的进程池）----
    t0 = time.time()
    yd0 = YearData(year, need_feats=False)
    ura = ura_year(yd0, sel, gname, procs=a.procs, device=dev)
    info["ura_seconds"] = round(time.time() - t0, 1)
    info["ura_stats"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in ura["stats"].items()}
    print(f"[ura] {info['ura_stats']}", flush=True)

    # ---- B. 配牌、指示牌、摸牌（网络在 CPU 上）----
    import torch
    torch.set_num_threads(a.threads)
    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    nets = RUN / "nets" / a.set
    vf = NT.ValueFunction(NT.load_net(str(nets / "draw.pt"), dev), NT.load_net(str(nets / "ind.pt"), dev),
                          NT.load_net(str(nets / "deal.pt"), dev), dev)
    t0 = time.time()
    res = apply_year(yd, vf, sel, plant=None, workers=a.workers, log=lambda m: print(m, flush=True), device=dev)
    info["apply_seconds"] = round(time.time() - t0, 1)
    info["apply_stats"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in res["stats"].items()}

    # ---- C. 按 stats.YearArr 的方式合计到（对局，座位）----
    gt = yd.gt
    rows = res["rows"].astype(np.int64)
    nrow = len(rows)
    gi = np.searchsorted(gt["klo"], rows, side="right") - 1
    gidx, first = np.unique(gi, return_index=True)
    ng = len(gidx)
    L = {c: res[c] for c in ("deal", "ind", "draw")}
    ura_l = np.zeros((nrow, 4, 4), np.float32)
    ur = ura["rows"].astype(np.int64)
    pos = np.minimum(np.searchsorted(rows, ur), max(nrow - 1, 0))
    inb = (rows[pos] == ur) if nrow else np.zeros(len(ur), bool)
    assert inb.all(), "里宝行不在所选小局之内"
    ura_l[pos[inb]] = ura["L"][inb]
    L["ura"] = ura_l
    kt = yd.yc.kyoku_table(["bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3"])
    kc = {c: kt.column(c).to_numpy() for c in kt.column_names}
    fr = rows[first]
    pts = np.stack([kc[f"score{i}"][fr] for i in range(4)], axis=1)
    X = make_states(kc["bakaze"][fr], kc["kyoku"][fr], kc["honba"][fr], kc["kyotaku"][fr], kc["oya"][fr], pts)
    from riichiskill.value.grp import load_grp
    m_start = load_grp(gname, cache=True).seat_rank_probs(X, backend="torch", device=dev).astype(np.float32)
    Cg = {"start": m_start.astype(np.float64) - 0.25}
    for c in ("deal", "ind", "draw", "ura"):
        Cg[c] = np.add.reduceat(L[c].reshape(nrow, 16).astype(np.float64), first, axis=0).reshape(-1, 4, 4)

    ids = np.array(yd.yc.game_ids, dtype=object)[gidx]
    nk = (yd.g["kyoku_hi"] - yd.g["kyoku_lo"])[gidx].astype(np.int16)
    ranks = gt["ranks"][gidx].astype(np.int64)
    mine = {"game_id": np.repeat(ids, 4), "seat": np.tile(np.arange(4, dtype=np.int8), ng),
            "final_rank": (ranks + 1).astype(np.int8).reshape(-1), "n_kyoku": np.repeat(nk, 4)}
    for c in C.CATS:
        v = Cg[c].reshape(ng * 4, 4)
        for r in range(4):
            mine[f"{c}_r{r + 1}"] = v[:, r].astype(np.float32)
    import pyarrow as pa
    pq.write_table(pa.table({k: (pa.array(v, pa.string()) if k == "game_id" else pa.array(v)) for k, v in mine.items()}),
                   OUT / f"{a.set}_{year}_first{a.games}_{a.label}.parquet", compression="zstd")
    info["games_compared"] = int(ng)
    info["rows_compared"] = int(ng * 4)
    info["kyoku_rows"] = int(nrow)

    # ---- 比较 1：逐小局 ----
    lvl = {}
    z = np.load(RUN / "corr" / f"{a.set}_eval_{year}.npz")
    zr = z["rows"].astype(np.int64)
    loc = np.searchsorted(zr, rows)
    assert (zr[np.minimum(loc, len(zr) - 1)] == rows).all(), "参考的小局行里没有找全"
    for c in ("deal", "ind", "draw"):
        ref = z[c][loc]
        lvl[f"per_kyoku_{c}"] = stat_block(np.abs(L[c].astype(np.float64) - ref.astype(np.float64)), ref)
    u0 = np.load(RUN / "ura" / f"{gname}_all_{year}.npz")
    m = np.isin(u0["rows"].astype(np.int64), ur)
    assert np.array_equal(u0["rows"].astype(np.int64)[m], ur), "里宝的行集合与参考不同"
    lvl["per_kyoku_ura"] = stat_block(np.abs(ura["L"].astype(np.float64) - u0["L"][m].astype(np.float64)), u0["L"][m])
    lvl["per_kyoku_ura"]["rows"] = int(len(ur))
    lvl["per_kyoku_ura"]["same_ref_game_and_nrc"] = bool(np.array_equal(ura["ref"], u0["ref"][m]) and np.array_equal(ura["nrc"], u0["nrc"][m]))
    # ---- 比较 2：起家项 ----
    gz = np.load(RUN / "gtab" / f"{gname}_{year}.npz")
    ms_ref = gz["m_start"][fr]
    lvl["per_game_start"] = stat_block(np.abs(m_start.astype(np.float64) - ms_ref.astype(np.float64)), ms_ref)

    # ---- 比较 3：最终的 20 列（与 corrections/main_2023.parquet 同一批对局的行）----
    t = pq.read_table(RUN / "corrections" / f"{a.set}_{year}.parquet")
    ref_ids = np.array(t.column("game_id").to_pylist(), dtype=object)
    first_ids = ref_ids[0::4]
    idmap = {g: i for i, g in enumerate(first_ids.tolist())}
    pg = np.array([idmap[g] for g in ids.tolist()], np.int64)
    rrow = (pg[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
    assert (ref_ids[rrow] == mine["game_id"]).all()
    same = {}
    for k in ("seat", "final_rank", "n_kyoku"):
        same[k] = bool(np.array_equal(t.column(k).to_numpy()[rrow], mine[k]))
    final = {}
    allmax = 0.0
    for c in C.CATS:
        d = []
        sc = []
        for r in range(4):
            ref = t.column(f"{c}_r{r + 1}").to_numpy()[rrow]
            d.append(np.abs(mine[f"{c}_r{r + 1}"].astype(np.float64) - ref.astype(np.float64)))
            sc.append(ref)
        final[c] = stat_block(np.concatenate(d), np.concatenate(sc))
        allmax = max(allmax, final[c]["max_abs_diff"])
    all_d = np.concatenate([np.abs(mine[f"{c}_r{r + 1}"].astype(np.float64) -
                                   t.column(f"{c}_r{r + 1}").to_numpy()[rrow].astype(np.float64)) for c in C.CATS for r in range(4)])
    final["ALL"] = stat_block(all_d, np.concatenate([t.column(f"{c}_r{r + 1}").to_numpy()[rrow] for c in C.CATS for r in range(4)]))
    info.update(identical_columns=same, final_by_category=final, per_level=lvl,
                final_max_abs_diff=float(allmax), tolerance=1e-5, within_tolerance=bool(allmax <= 1e-5),
                seconds_total=round(time.time() - t_all, 1))
    outp = RES / f"step7_val2_recompute_{a.label}.json"
    outp.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("games_kept", "games_compared", "rows_compared", "final_max_abs_diff", "within_tolerance",
                                            "seconds_total", "cuda_available")}, ensure_ascii=False), flush=True)
    for k, v in lvl.items():
        print(f"{k}: max {v['max_abs_diff']:.3e} mean {v['mean_abs_diff']:.3e} n {v['n']}", flush=True)
    for k, v in final.items():
        print(f"final {k}: max {v['max_abs_diff']:.3e} mean {v['mean_abs_diff']:.3e} exact {v['frac_exactly_equal']:.4f} ref_max {v['max_abs_reference']:.3f}", flush=True)
    print("identical columns:", same, flush=True)


if __name__ == "__main__":
    main()
