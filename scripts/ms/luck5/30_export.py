"""MS-5 第二步的导出：每（对局，座位）一行的修正项表（未乘系数）。

  ~/riichiskill/ms/runs/ms5/corrections/B1_jade_<年份>.parquet   B 通道（玉之间旧格式）的对局
  ~/riichiskill/ms/runs/ms5/corrections/B1_jadeA_<年份>.parquet  玉之间 A 通道（2019、2020）的对局，同一做法（装作旧格式，交叉网络）
  ~/riichiskill/ms/runs/ms5/corrections/B1_coefficients.json     系数表（A 通道上估好的，原样套用；另有 results/ms5/step1/coef.csv）

列
  game_id（字符串）、seat（起始座位 0..3，int8）、pre_rank（最后一个小局开局时的名次 1..4，int8）、pre_pts（最后一个小局开局时的点数，int32）、n_kyoku（int16）、era（庄家第一摸时期，int8）
  start_r1..start_r4、start_pts：起家项（A 通道指定牌时期上估的起家常数，交叉折：折 f 的对局用折 1 − f 的常数）
  <类别><组>_r1..r4、<类别><组>_pts：类别 ∈ deal、ind、draw，组 ∈ 0（南四局之前）、1（南四局及以后）；名次分量 r1..r4 是该座位在名次 1..4 上的修正项合计，pts 是素点分量（千点）
  n_<类别><组>：算进去的节点数（开杠之前）；nk_<类别><组>：因同一小局里已经开过杠而略去的节点数
一个（对局，座位）的修正后成绩 = 截断成绩 − Σ_类别 β_类别 · 修正项（名次部分按计分权重 w 合成，素点部分直接加），β 见系数表。
"""
import argparse
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from riichiskill.ms.luck import b5analysis as AN
from riichiskill.ms.luck import b5common as C
from riichiskill.ms.luck import b5stats as S

CATS = ("deal", "ind", "draw")


def build_table(part: dict, sc: dict, meta: dict) -> pa.Table:
    ng = len(part["games"])
    src = 1 - part["fold"].astype(np.int64)
    cols = {
        "game_id": pa.array(np.repeat(np.asarray(part["game_id"], dtype=object), 4), pa.string()),
        "seat": pa.array(np.tile(np.arange(4, dtype=np.int8), ng)),
        "pre_rank": pa.array(part["pre_rank"].astype(np.int8).reshape(-1)),
        "pre_pts": pa.array(part["pre_pts"].astype(np.int32).reshape(-1)),
        "n_kyoku": pa.array(np.repeat(part["n_kyoku"].astype(np.int16), 4)),
        "era": pa.array(np.repeat(part["era"].astype(np.int8), 4)),
    }
    sr = sc["rank"][src]                                   # (ng,4,4) 座位 × 名次
    sp = sc["pts"][src]                                    # (ng,4)
    for r in range(4):
        cols[f"start_r{r + 1}"] = pa.array(sr[:, :, r].reshape(-1).astype(np.float32))
    cols["start_pts"] = pa.array(sp.reshape(-1).astype(np.float32))
    cls = part["cls"]                                      # (ng,6,20)：deal0 deal1 ind0 ind1 draw0 draw1
    for ci, name in enumerate(C.CLASSES[1:]):
        x = cls[:, ci]
        for r in range(4):
            cols[f"{name}_r{r + 1}"] = pa.array(x[:, :16].reshape(ng, 4, 4)[:, :, r].reshape(-1).astype(np.float32))
        cols[f"{name}_pts"] = pa.array(x[:, 16:].reshape(-1).astype(np.float32))
    cnt = part["cnt"]                                      # (ng,3,2,2)：类别 × 组 × 开杠之后
    for ci, cat in enumerate(CATS):
        for g in (0, 1):
            cols[f"n_{cat}{g}"] = pa.array(np.repeat(cnt[:, ci, g, 0].astype(np.int16), 4))
    for ci, cat in enumerate(CATS):
        for g in (0, 1):
            cols[f"nk_{cat}{g}"] = pa.array(np.repeat(cnt[:, ci, g, 1].astype(np.int16), 4))
    return pa.table(cols).replace_schema_metadata({k.encode(): str(v).encode() for k, v in meta.items()})


def write(path, tbl):
    tmp = str(path) + ".tmp"
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["B", "jadeA", "all"])
    ap.add_argument("--years", default="2019-2024")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    out = C.run_dir("corrections")
    sc = AN.start_constants()
    t0 = time.time()
    coef = json.load(open(C.run_dir() / "coef_A.json", encoding="utf-8"))
    with open(out / "B1_coefficients.json", "w", encoding="utf-8") as f:
        json.dump(dict(note="A 通道（王座之间 + 玉之间 A）指定牌时期、装作旧格式上估的系数，原样套用到 B 通道；beta 的键是修正项列（见 b5stats.COLS），"
                            "名次部分按计分权重合成后乘 beta，素点部分直接乘 beta；变体 C = 13 个系数全自由",
                       scorings={k: {"weights": C.SCORINGS[k].tolist(), "has_pts": C.HAS_PTS[k]} for k in C.SCORINGS}, coefficients=coef), f, ensure_ascii=False, indent=1)
    if a.what in ("B", "all"):
        for y in range(max(lo, 2019), min(hi, 2024) + 1):
            part = AN.b_part(y, with_cells=False)
            if part is None:
                continue
            meta = dict(task="MS-5", table="B1_jade", year=y, n_games=len(part["games"]), start_const="A5 指定牌时期，交叉折", nets="MS-4 FT2 + PTS1（折 1 − 对局折）",
                        node_rule="同一小局第一次开杠之前的节点；组 0 = 局序 < 7，组 1 = 局序 >= 7")
            tbl = build_table(part, sc, meta)
            write(out / f"B1_jade_{y}.parquet", tbl)
            C.note(f"30_export B1_jade_{y}: {len(part['games']):,} 个对局，{tbl.num_columns} 列，用时 {time.time() - t0:.0f} 秒", progress=False)
            del part, tbl
    if a.what in ("jadeA", "all"):
        for y in (2019, 2020):
            if not (lo <= y <= hi):
                continue
            part = AN.a_part("jade", y, with_ura=False)
            if part is None:
                continue
            meta = dict(task="MS-5", table="B1_jadeA", year=y, n_games=len(part["games"]), start_const="A5 指定牌时期，交叉折", nets="MS-4 FT2 + PTS1（折 1 − 对局折）",
                        node_rule="同一小局第一次开杠之前的节点；组 0 = 局序 < 7，组 1 = 局序 >= 7；装作旧格式（庄家第一摸当作已知）")
            tbl = build_table(part, sc, meta)
            write(out / f"B1_jadeA_{y}.parquet", tbl)
            C.note(f"30_export B1_jadeA_{y}: {len(part['games']):,} 个对局，{tbl.num_columns} 列，用时 {time.time() - t0:.0f} 秒", progress=False)
            del part, tbl


if __name__ == "__main__":
    main()
