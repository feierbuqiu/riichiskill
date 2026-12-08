"""VAL-3a：把每个（对局，座位）的五类修正项合计写成 Parquet，按年分片。

用法：run.sh 70_export.py --level L0 [--set main|rep|both] [--prefix LC_ --years 2023]
  --prefix / --years：只在评价期的一部分对局上评价的级别（99_run_sub.sh）：读标签 <前缀><级>_<集合>_eval 的结果，只导出这些对局（文件里的 subset 元数据写明）。
输入：corr/<集合>_eval_<年>.npz（50_apply.py）、ura/<G>_all_<年>.npz（20_ura.py）、gtab/（对局表与 G 值表）。
输出：~/riichiskill/runs/luck_big/corrections/<级>_<集合>_<年>.parquet（列与 VAL-2 的相同）；每行 = 一个（对局，座位）。
列：
  game_id      对局编号（字符串；不含账号）
  seat         起始座位 0..3（缓存里的座位序号；0 = 第一局的亲家）
  final_rank   该座位的终局名次 1..4
  n_kyoku      对局的小局数
  <类别>_r1..r4  类别 ∈ start、deal、ind、draw、ura：该座位在该对局里的这一类修正项合计，对“终局名次 = 1..4”四个指示量的分量
               （一个（对局，座位）的名次指示量 e_{名次} 的修正后值 = e_{名次} − Σ_类别 <类别>_r。原始修正项，没有乘缩放系数）
各类定义：start = G(开局状态) − 1/4；deal、ind、draw、ura 是各随机节点修正项 L 按对局的合计。
对每个对局，四个座位合起来每一列的合计为 0（行和列和为 0 的结构），任何类别的整体均值为 0。
"""
import argparse
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from riichiskill.luck2 import common as C
from riichiskill.luck2 import stats as S
from riichiskill.replay.cache import YearCache


def export(level: str, set_name: str, year: int, prefix: str = "") -> dict:
    cfg = C.SETS[set_name]
    out_dir = C.run_dir("corrections")
    ya = S.YearArr(f"{prefix}{level}_{set_name}_eval", year, cfg["G"], "all")
    yc = YearCache(year)
    ids = np.array(yc.game_ids, dtype=object)[ya.gidx]
    gt = yc.g
    nk = (gt["kyoku_hi"] - gt["kyoku_lo"])[ya.gidx].astype(np.int16)
    ng = ya.ng
    cols = {
        "game_id": pa.array(np.repeat(ids, 4), pa.string()),
        "seat": pa.array(np.tile(np.arange(4, dtype=np.int8), ng)),
        "final_rank": pa.array((ya.ranks + 1).astype(np.int8).reshape(-1)),
        "n_kyoku": pa.array(np.repeat(nk, 4)),
    }
    sums = {}
    for c in C.CATS:
        v = ya.Cg[c].reshape(ng * 4, 4)
        sums[c] = v
        for r in range(4):
            cols[f"{c}_r{r + 1}"] = pa.array(v[:, r].astype(np.float32))
    tbl = pa.table(cols)
    meta = {b"level": level.encode(), b"set": set_name.encode(), b"G": cfg["G"].encode(), b"year": str(year).encode(),
            b"subset": (f"{ya.ng} games of {year} (tag {prefix}{level}_{set_name}_eval)" if prefix else "all games").encode(),
            b"note": "raw correction sums per (game, seat); corrected indicator = e_rank - sum of the five categories".encode()}
    tbl = tbl.replace_schema_metadata(meta)
    p = out_dir / f"{level}_{set_name}_{year}.parquet"
    pq.write_table(tbl, p, compression="zstd")
    # 自查：四个座位合起来每一类、每个名次分量的合计为 0（对局内）；各类整体均值
    chk = {c: float(np.abs(sums[c].reshape(ng, 4, 4).sum(1)).max()) for c in C.CATS}
    return dict(path=str(p), rows=ng * 4, games=ng, max_abs_col_sum=chk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--set", default="both", choices=["main", "rep", "both"])
    ap.add_argument("--prefix", default="")
    ap.add_argument("--years", default=None)
    a = ap.parse_args()
    sets = ["main", "rep"] if a.set == "both" else [a.set]
    t0 = time.time()
    for s in sets:
        for y in ([int(x) for x in a.years.split(",")] if a.years else C.SETS[s]["eval"]):
            t1 = time.time()
            r = export(a.level, s, y, a.prefix)
            C.note(f"70_export {s} {y}: 对局 {r['games']}，行 {r['rows']}，对局内座位合计的最大绝对值 "
                   + "，".join(f"{k} {v:.2e}" for k, v in r["max_abs_col_sum"].items()) + f"，{time.time() - t1:.0f} 秒，{r['path']}")
    C.note(f"70_export 完成，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
