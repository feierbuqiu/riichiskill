"""MS-4 天凤复现检验：用本任务的代码路径（10_apply.py --tenhou 2023）算出的天凤 2023 年前 N 个保留对局的修正项，
与 ~/riichiskill/runs/luck_big/corrections/L5_main_2023.parquet 里相同的（对局，座位）行比较，报告各类的最大绝对差。

用法：run.sh 11_tenhou_check.py --tag T5 [--ura-tag ...]
  deal / ind / draw：取自本流水线（10_apply 的分片文件）；
  start：天凤的 G3 对局表（只读）；ura：--ura-npz 给定时取自该文件（本任务的里宝模块在天凤上的输出，格式同 VAL-2 的 ura 表），否则取 VAL-2 的里宝表。
"""
import argparse
import glob
import json

import numpy as np
import polars as pl

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import export as X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="T5")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--ura-npz", default=None)
    ap.add_argument("--first", type=int, default=2000, help="只比较前这么多个对局（按对局序号）")
    a = ap.parse_args()
    from riichiskill.luck2.prep import YearData
    yd = YearData(a.year)
    files = sorted(glob.glob(str(C.RUN / "apply" / f"{a.tag}_tenhou-{a.year}_s*.npz")))
    sh = X.load_shards(files)
    ref = pl.read_parquet(str(C.TENHOU_RUN / "corrections" / f"L5_main_{a.year}.parquet"))
    ids_all = np.array(yd.yc.game_ids, dtype=object)
    gi = np.unique(sh["games"])[:a.first]
    gid = ids_all[gi]
    mine = {}
    for c in ("deal", "ind", "draw"):
        mine[c] = X.game_sums(sh["rows"], sh[c], yd.g["kyoku_lo"], gi, strict=False)
    from riichiskill.luck2 import gtab as GT
    g = GT.g_tables(a.year, "G3")
    first = yd.g["kyoku_lo"][gi]
    mine["start"] = g["m_start"][first].astype(np.float64) - 0.25
    if a.ura_npz:
        u = np.load(a.ura_npz)
    else:
        u = np.load(C.TENHOU_BASE / "ura" / f"G3_all_{a.year}.npz")
    mine["ura"] = X.game_sums(u["rows"].astype(np.int64), u["L"], yd.g["kyoku_lo"], gi, strict=False)
    tab = pl.DataFrame({"game_id": np.repeat(gid, 4), "seat": np.tile(np.arange(4, dtype=np.int8), len(gid))})
    j = tab.join(ref, on=["game_id", "seat"], how="left")
    assert j["final_rank"].null_count() == 0, "参照表里缺行"
    out = {}
    for c in ("start", "deal", "ind", "draw", "ura"):
        r = np.stack([j[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in range(1, 5)], axis=1)
        m = mine[c].reshape(-1, 4)
        d = np.abs(r - m)
        out[c] = dict(max_abs_diff=float(d.max()), mean_abs_diff=float(d.mean()), max_abs_value=float(np.abs(r).max()),
                      rows=int(len(r)))
    C.note(f"11_tenhou_check {a.tag}: 对局 {len(gid)}，行 {len(j)}；各类最大绝对差 "
           + "，".join(f"{c} {v['max_abs_diff']:.2e}" for c, v in out.items()))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
