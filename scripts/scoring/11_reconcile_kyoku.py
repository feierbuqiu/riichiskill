"""CORE-2 第一部分验收：小局表与 hora、ryuukyoku、games 三张表逐局对账（2009–2024，按年份逐年做）。

对账项：局数、本场、供托、亲家、开局宝牌指示牌、和了者集合、放铳者、自摸或荣和、点数变动合计、流局种类、听牌者，
以及小局表自身的恒等式（结果标签里的点数 = 起始点数 − 1000 × 立直成立；起始点数之和 + 1000 × 供托 = 100000；亲家 = 局数 mod 4）。
每项报告“检查了多少行、有多少行不符”。用法：python -I -B 11_reconcile_kyoku.py --catalog <目录> --out-dir <结果目录>
"""
import argparse
import csv
import os
import sys
import time
from collections import OrderedDict

import duckdb

YEARS = range(2009, 2025)


def checks_for_year(con, cat: str, y: int) -> "OrderedDict[str, tuple[int, int]]":
    K = f"read_parquet('{cat}/kyoku/{y}.parquet')"
    H = f"read_parquet('{cat}/hora/{y}.parquet')"
    R = f"read_parquet('{cat}/ryuukyoku/{y}.parquet')"
    G = f"read_parquet('{cat}/games/{y}.parquet')"
    con.execute(f"""CREATE OR REPLACE TEMP TABLE hs AS
      SELECT game_id, kyoku, count(*) AS n_h,
             bit_or((1::INTEGER) << winner::INTEGER) AS wmask,
             sum(delta0) AS d0, sum(delta1) AS d1, sum(delta2) AS d2, sum(delta3) AS d3,
             max(CASE WHEN seq=0 THEN round_no END) AS h_round, max(CASE WHEN seq=0 THEN dealer END) AS h_dealer,
             max(CASE WHEN seq=0 THEN honba END) AS h_honba, max(CASE WHEN seq=0 THEN sticks END) AS h_sticks,
             max(CASE WHEN seq=0 THEN dora_ind_id136[1] END) AS h_dora, max(CASE WHEN seq=0 THEN loser END) AS h_loser,
             bool_or(CASE WHEN seq=0 THEN is_tsumo END) AS h_tsumo,
             sum(CASE WHEN seq>0 THEN 1 ELSE 0 END) AS n_second,
             sum(CASE WHEN seq>0 AND (sticks != 0) THEN 1 ELSE 0 END) AS second_sticks_nonzero
      FROM {H} GROUP BY 1, 2""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE rs AS
      SELECT game_id, kyoku, round_no AS r_round, dealer AS r_dealer, honba AS r_honba, sticks AS r_sticks, kind AS r_kind,
             delta0 AS rd0, delta1 AS rd1, delta2 AS rd2, delta3 AS rd3,
             (CASE WHEN tenpai0 THEN 1 ELSE 0 END) + (CASE WHEN tenpai1 THEN 2 ELSE 0 END)
               + (CASE WHEN tenpai2 THEN 4 ELSE 0 END) + (CASE WHEN tenpai3 THEN 8 ELSE 0 END) AS r_tmask
      FROM {R}""")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE kk AS
      SELECT k.*, hs.*, rs.* EXCLUDE (game_id, kyoku)
      FROM {K} k LEFT JOIN hs USING (game_id, kyoku) LEFT JOIN rs USING (game_id, kyoku)""")
    out: "OrderedDict[str, tuple[int, int]]" = OrderedDict()

    def add(name, where, bad):
        n, b = con.execute(f"SELECT count(*), coalesce(sum(CASE WHEN {bad} THEN 1 ELSE 0 END), 0) FROM kk WHERE {where}").fetchone()
        out[name] = (int(n), int(b))

    A = "result_kind = 'agari'"
    add("小局表的和了局在 hora 里没有对应", A, "n_h IS NULL")
    add("和了局：和了标签数 = hora 行数", A, "n_agari != n_h")
    add("和了局：局数 round_no", A, "round_no != h_round")
    add("和了局：亲家", A, "dealer != h_dealer")
    add("和了局：本场", A, "honba != h_honba")
    add("和了局：供托（起始供托 + 本局立直成立数 = hora 里的供托）", A, "sticks + n_riichi != h_sticks")
    add("和了局：开局宝牌指示牌（与 hora 的第一枚指示牌）", A, "dora_ind_id136 != h_dora")
    add("和了局：和了者集合", A, "winner_mask != wmask")
    add("和了局：放铳者", A, "loser IS DISTINCT FROM h_loser")
    add("和了局：自摸或荣和", A, "is_tsumo IS DISTINCT FROM h_tsumo")
    add("和了局：四家点数变动合计 = hora 各行变动之和", A, "delta0 != d0 OR delta1 != d1 OR delta2 != d2 OR delta3 != d3")
    add("双响的第二个和了者：hora 里的供托为 0", "n_agari = 2", "second_sticks_nonzero != 0")
    B = "result_kind NOT IN ('agari', 'none')"
    add("小局表的流局在 ryuukyoku 里没有对应", B, "r_kind IS NULL")
    add("流局：种类", B, "result_kind != r_kind")
    add("流局：局数 round_no", B, "round_no != r_round")
    add("流局：亲家", B, "dealer != r_dealer")
    add("流局：本场", B, "honba != r_honba")
    add("流局：供托（起始供托 + 本局立直成立数 = ryuukyoku 里的供托）", B, "sticks + n_riichi != r_sticks")
    add("流局：四家点数变动", B, "delta0 != rd0 OR delta1 != rd1 OR delta2 != rd2 OR delta3 != rd3")
    add("流局：亮牌者（tenpai_mask）", B, "tenpai_mask != r_tmask")
    add("没有任何结果标签的小局", "TRUE", "result_kind = 'none'")
    add("和了局同时在 ryuukyoku 里有记录", A, "r_kind IS NOT NULL")
    add("流局同时在 hora 里有记录", B, "n_h IS NOT NULL")
    add("结果标签里的点数 = 起始点数 − 1000 × 立直成立",
        "result_kind != 'none'",
        "pre0 != pts0 - 1000 * (CASE WHEN list_contains(riichi_seats, 0) THEN 1 ELSE 0 END) "
        "OR pre1 != pts1 - 1000 * (CASE WHEN list_contains(riichi_seats, 1) THEN 1 ELSE 0 END) "
        "OR pre2 != pts2 - 1000 * (CASE WHEN list_contains(riichi_seats, 2) THEN 1 ELSE 0 END) "
        "OR pre3 != pts3 - 1000 * (CASE WHEN list_contains(riichi_seats, 3) THEN 1 ELSE 0 END)")
    add("起始点数之和 + 1000 × 起始供托 = 100000", "TRUE", "pts0 + pts1 + pts2 + pts3 + 1000 * sticks != 100000")
    add("亲家 = 局数 mod 4", "TRUE", "dealer != round_no % 4")
    add("同一局内立直座位没有重复", "TRUE", "len(list_distinct(riichi_seats)) != len(riichi_seats)")
    # hora、ryuukyoku 里有而小局表里没有的小局
    n_h_only = con.execute(f"SELECT count(*) FROM hs ANTI JOIN {K} k USING (game_id, kyoku)").fetchone()[0]
    n_h_all = con.execute("SELECT count(*) FROM hs").fetchone()[0]
    out["hora 的小局在小局表里没有对应"] = (int(n_h_all), int(n_h_only))
    n_r_only = con.execute(f"SELECT count(*) FROM rs ANTI JOIN {K} k USING (game_id, kyoku)").fetchone()[0]
    n_r_all = con.execute("SELECT count(*) FROM rs").fetchone()[0]
    out["ryuukyoku 的小局在小局表里没有对应"] = (int(n_r_all), int(n_r_only))
    # 对局级
    con.execute(f"""CREATE OR REPLACE TEMP TABLE kg AS
      SELECT game_id, count(*) AS n, max(kyoku) AS mk, min(kyoku) AS mnk, sum(CASE WHEN has_owari THEN 1 ELSE 0 END) AS n_owari,
             max(CASE WHEN has_owari THEN kyoku END) AS owari_k, max(rule_type) AS rt, min(rule_type) AS rt2
      FROM {K} GROUP BY 1""")
    n_g, b_g = con.execute(f"""SELECT count(*), coalesce(sum(CASE WHEN kg.game_id IS NULL OR kg.n != g.n_kyoku OR kg.mk != kg.n - 1 OR kg.mnk != 0
                                      OR kg.n_owari != 1 OR kg.owari_k != kg.mk OR kg.rt != g.rule_type OR kg.rt != kg.rt2 THEN 1 ELSE 0 END), 0)
                               FROM {G} g LEFT JOIN kg USING (game_id)""").fetchone()
    out["对局级：games 的每个对局在小局表里局数相符、局序号连续、恰有一个 owari 且在最后一局、规则类型相符"] = (int(n_g), int(b_g))
    n_kg_only = con.execute(f"SELECT count(*) FROM kg ANTI JOIN {G} g USING (game_id)").fetchone()[0]
    out["小局表里有而 games 里没有的对局"] = (int(con.execute("SELECT count(*) FROM kg").fetchone()[0]), int(n_kg_only))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--years", default="2009-2024")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-"))
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='4GB'")
    os.makedirs(a.out_dir, exist_ok=True)
    totals: "OrderedDict[str, list[int]]" = OrderedDict()
    per_year = []
    t0 = time.time()
    print(f"kyoku reconcile start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    for y in range(lo, hi + 1):
        res = checks_for_year(con, a.catalog, y)
        for name, (n, b) in res.items():
            t = totals.setdefault(name, [0, 0])
            t[0] += n
            t[1] += b
            per_year.append((y, name, n, b))
        bad = sum(b for n, b in res.values())
        print(f"[{y}] checks done, violations={bad} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.out_dir, "kyoku_reconcile.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check", "rows_checked", "rows_violating"])
        for name, (n, b) in totals.items():
            w.writerow([name, n, b])
    with open(os.path.join(a.out_dir, "kyoku_reconcile_by_year.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["year", "check", "rows_checked", "rows_violating"])
        w.writerows(per_year)
    print("检查项 | 检查行数 | 不符行数")
    for name, (n, b) in totals.items():
        print(f"{name} | {n} | {b}")
    print(f"TOTAL violations={sum(b for n, b in totals.values())} elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
