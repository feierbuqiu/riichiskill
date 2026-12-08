"""VAL-3a：检查 ~/riichiskill/runs/luck_big/corrections/ 里每个导出文件的格式，写成 results/luck_big/summary/export_check.csv。

检查项（每个文件）：
  1) 列名与顺序和 VAL-2 的 luck_baseline/corrections/<集合>_<年>.parquet 完全相同（game_id、seat、final_rank、n_kyoku，以及 start、deal、ind、draw、ura 各自的 _r1.._r4
     四个名次分量，共 24 列）；
  2) 每个 game_id 恰有 4 行，座位 0–3 各一行；
  3) 对局内四个座位合起来，每个类别每个名次分量之和的最大绝对值（应为 0，浮点误差）；
  4) 每一行里每个类别四个名次分量之和的最大绝对值（应为 0）；
  5) 行数、对局数。
用法：run.sh 69_check_exports.py
"""
import csv
import os

import polars as pl

from riichiskill.luck2 import common as C

BIG = os.path.expanduser("~/riichiskill/runs/luck_big/corrections")
BASE = os.path.expanduser("~/riichiskill/runs/luck_baseline/corrections")
CATS = ["start", "deal", "ind", "draw", "ura"]


def main():
    ref = pl.read_parquet(os.path.join(BASE, "main_2023.parquet"), n_rows=5)
    cols = ref.columns
    rows = []
    for f in sorted(os.listdir(BIG)):
        if not f.endswith(".parquet"):
            continue
        d = pl.read_parquet(os.path.join(BIG, f))
        same_cols = d.columns == cols
        g = d.group_by("game_id").agg(pl.len().alias("n"), pl.col("seat").n_unique().alias("ns"),
                                      *[pl.col(f"{c}_r{k}").sum().alias(f"s_{c}_r{k}") for c in CATS for k in (1, 2, 3, 4)])
        four = bool(((g["n"] == 4) & (g["ns"] == 4)).all())
        seat_sum = max(float(g[f"s_{c}_r{k}"].abs().max()) for c in CATS for k in (1, 2, 3, 4))
        rank_sum = max(float(d.select((pl.sum_horizontal([pl.col(f"{c}_r{k}") for k in (1, 2, 3, 4)])).abs().max().alias("m"))["m"][0]) for c in CATS)
        rows.append([f, int(same_cols), d.height, g.height, int(four), f"{seat_sum:.3g}", f"{rank_sum:.3g}"])
        print(rows[-1])
    out = C.RESULTS / "summary" / "export_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["文件", "列与VAL-2相同", "行数", "对局数", "每对局4行且座位0-3各一", "对局内四座位合计最大绝对值", "每行四个名次分量合计最大绝对值"])
        w.writerows(rows)
    C.note(f"69_check_exports 完成：{out}")


if __name__ == "__main__":
    main()
