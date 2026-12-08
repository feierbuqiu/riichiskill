"""CORE-2 第二部分的补充：每一条采用的点数规则，换成另一种常见的规则会在多少行和了上给出不同的点数变动。

第二部分的核对（20_check_scoring.py）里，采用的规则在全部 20,949,360 行上与牌谱一致。本脚本数的是“若换成别的规则，有多少行会不一致”，
说明牌谱数据能把这些规则区分开（行数为 0 的备选规则不能被数据否定，要单独标出）。只读 hora 表，用 DuckDB 一次扫完。
用法：python -I -B 21_scoring_alternatives.py --catalog <目录> --out-dir <结果目录> [--years 2009-2024]
"""
import argparse
import csv
import os
import sys
import time

import duckdb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--years", default="2009-2024")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-"))
    files = [os.path.join(a.catalog, "hora", f"{y}.parquet") for y in range(lo, hi + 1) if 2009 <= y <= 2024]
    os.makedirs(a.out_dir, exist_ok=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='4GB'")
    t0 = time.time()
    flist = ", ".join(f"'{f}'" for f in files)
    q = f"""
      SELECT count(*) AS rows_all,
        count(*) FILTER (WHERE len(yakuman_ids) = 0 AND ((han = 4 AND fu = 30) OR (han = 3 AND fu = 60))) AS kiriage,
        count(*) FILTER (WHERE len(yakuman_ids) = 0 AND han = 12) AS han12,
        count(*) FILTER (WHERE len(yakuman_ids) = 0 AND han = 11) AS han11,
        count(*) FILTER (WHERE len(yakuman_ids) = 0 AND han BETWEEN 8 AND 10) AS han8_10,
        count(*) FILTER (WHERE len(yakuman_ids) = 0 AND han >= 13) AS han13_plus,
        count(*) FILTER (WHERE len(yakuman_ids) = 0 AND han >= 14) AS han14_plus,
        count(*) FILTER (WHERE list_contains(yakuman_ids, 41) OR list_contains(yakuman_ids, 46)
                               OR list_contains(yakuman_ids, 48) OR list_contains(yakuman_ids, 49)) AS special_ids,
        count(*) FILTER (WHERE len(list_distinct(yakuman_ids)) >= 2) AS stacked,
        count(*) FILTER (WHERE pao IS NOT NULL AND is_tsumo) AS pao_tsumo,
        count(*) FILTER (WHERE pao IS NOT NULL AND NOT is_tsumo AND pao != loser) AS pao_ron,
        count(*) FILTER (WHERE pao IS NOT NULL AND NOT is_tsumo AND pao != loser AND honba > 0) AS pao_ron_honba,
        count(*) FILTER (WHERE pao IS NOT NULL AND is_tsumo AND honba > 0) AS pao_tsumo_honba,
        count(*) FILTER (WHERE pao IS NOT NULL AND len(list_distinct(yakuman_ids)) >= 2) AS pao_stacked
      FROM read_parquet([{flist}])"""
    cur = con.execute(q)
    names = [d[0] for d in cur.description]
    r = dict(zip(names, cur.fetchone()))
    # 双响：同一小局里 seq = 0 与 seq = 1 配对（本场与供托记在第一个和了者的行上）
    q2 = f"""
      WITH h AS (SELECT game_id, kyoku, seq, honba, sticks FROM read_parquet([{flist}]) WHERE seq <= 1)
      SELECT count(*) AS pairs,
             count(*) FILTER (WHERE a.honba > 0) AS pairs_honba,
             count(*) FILTER (WHERE a.sticks > 0) AS pairs_sticks,
             count(*) FILTER (WHERE a.honba != b.honba) AS pairs_honba_differs
      FROM h a JOIN h b ON a.game_id = b.game_id AND a.kyoku = b.kyoku AND a.seq = 0 AND b.seq = 1"""
    cur = con.execute(q2)
    r.update(dict(zip([d[0] for d in cur.description], cur.fetchone())))
    rows = [
        ("采用：30 符 4 番与 60 符 3 番按基本点 1920 付（不切上满贯）", "改成切上满贯（按 2000）", r["kiriage"], r["rows_all"]),
        ("采用：12 番按 6000 基本点（三倍满）", "改成 12 番起算数え役满", r["han12"], r["rows_all"]),
        ("采用：11 番按 6000 基本点", "改成按 4000（倍满）", r["han11"], r["rows_all"]),
        ("采用：13 番及以上按数え役满 8000 基本点", "改成 14 番才算数え役满", r["han13_plus"] - r["han14_plus"], r["rows_all"]),
        ("采用：13 番及以上按数え役满 8000 基本点", "改成不设数え役满（封顶 6000）", r["han13_plus"], r["rows_all"]),
        ("采用：每个役满种类算 1 倍（四暗刻单骑、国士十三面、纯正九莲、大四喜不翻倍）", "改成这四种算 2 倍", r["special_ids"], r["rows_all"]),
        ("采用：不同役满种类叠加（大三元加字一色等算 2 倍）", "改成只算一个役满", r["stacked"], r["rows_all"]),
        ("采用：双响的第二个和了者不拿本场（本场归第一个和了者）", "改成第二个和了者也拿本场", r["pairs_honba"], r["pairs"]),
        ("采用：双响的第二个和了者不拿供托（供托归第一个和了者）", "改成第二个和了者也拿供托", r["pairs_sticks"], r["pairs"]),
        ("采用：包牌自摸，包牌者付全部（含本场）", "改成三家各自付", r["pao_tsumo"], r["rows_all"]),
        ("采用：包牌荣和，放铳者与包牌者各付一半", "改成包牌者全付", r["pao_ron"], r["rows_all"]),
        ("采用：包牌荣和，本场由包牌者付", "改成放铳者付本场", r["pao_ron_honba"], r["rows_all"]),
        ("采用：包牌自摸，本场由包牌者付", "改成三家各自付本场", r["pao_tsumo_honba"], r["rows_all"]),
    ]
    with open(os.path.join(a.out_dir, "scoring_rule_alternatives.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["采用的规则", "备选规则", "备选规则会给出不同点数变动的行数", "该规则涉及的总行数", "采用规则的不一致行数（第二部分核对）"])
        for adopted, alt, n_diff, n_all in rows:
            w.writerow([adopted, alt, n_diff, n_all, 0])
    print("采用的规则 | 备选规则 | 备选会不一致的行数 | 涉及总行数")
    for adopted, alt, n_diff, n_all in rows:
        print(f"{adopted} | {alt} | {n_diff} | {n_all}")
    print("raw:", r)
    print(f"elapsed={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
