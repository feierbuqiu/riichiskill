"""CORE-2 第四部分的补充：早期规则的证据与分界日期。只读小局表，逐年用 DuckDB 数。

一、听牌止：南四局与西场里，亲家荒牌（或流し满贯）听牌、荣升一位且点数 >= 30000 时，下一局是否继续。按对局开局的年月数“继续/结束”，
    并给出继续的最晚开局时间与结束的最早开局时间（对局编号前十位 = 年月日时，日本时间）。
二、和了止（亲家和了后是一位且 >= 30000）与途中流局：同样数继续/结束，说明这两条在各个时期都一样。
三、西四局之后：西四局轮庄后没人达到 30000 时是否继续（继续的对局，开局时间）。
用法：python -I -B 42_transition_era_evidence.py --catalog <目录> --out-dir <结果目录>
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import duckdb

BASE = """
WITH k AS (
  SELECT game_id, kyoku, round_no, dealer, result_kind, tenpai_mask, winner_mask,
         list_value(pts0 + delta0 - 1000 * (list_contains(riichi_seats, 0))::INTEGER,
                    pts1 + delta1 - 1000 * (list_contains(riichi_seats, 1))::INTEGER,
                    pts2 + delta2 - 1000 * (list_contains(riichi_seats, 2))::INTEGER,
                    pts3 + delta3 - 1000 * (list_contains(riichi_seats, 3))::INTEGER) AS a,
         lead(kyoku) OVER (PARTITION BY game_id ORDER BY kyoku) IS NOT NULL AS cont
  FROM read_parquet('{path}')),
c AS (
  SELECT *, list_position(a, list_max(a)) - 1 AS top, list_max(a) AS topv,
         ((tenpai_mask >> dealer) & 1) = 1 AS dealer_tenpai, ((winner_mask >> dealer) & 1) = 1 AS dealer_won
  FROM k)
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    con = duckdb.connect()
    con.execute("PRAGMA threads=2")
    con.execute("PRAGMA memory_limit='3GB'")
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()
    # 键：(情形, 年月或时期) -> {继续: 数量, 结束: 数量, 继续最晚开局, 结束最早开局}
    agg = defaultdict(lambda: {"cont": 0, "end": 0, "cont_last": "", "end_first": "~"})

    def add(case, ym, cont, n, tmin, tmax):
        d = agg[(case, ym)]
        if cont:
            d["cont"] += n
            d["cont_last"] = max(d["cont_last"], tmax)
        else:
            d["end"] += n
            d["end_first"] = min(d["end_first"], tmin)

    for y in range(2009, 2025):
        path = os.path.join(a.catalog, "kyoku", f"{y}.parquet")
        sql_head = BASE.format(path=path)
        ym_expr = "substr(game_id, 1, 6)" if y <= 2010 else "'2011-2024'"
        queries = {
            "听牌止：南四或西场，亲家荒牌听牌、是一位且 >= 30000": "round_no >= 7 AND result_kind IN ('exhaust', 'nm') AND dealer_tenpai AND top = dealer AND topv >= 30000",
            "和了止：南四或西场，亲家和了、是一位且 >= 30000": "round_no >= 7 AND result_kind = 'agari' AND dealer_won AND top = dealer AND topv >= 30000",
            "途中流局：南四或西场，亲家是一位且 >= 30000": "round_no >= 7 AND result_kind IN ('yao9', 'kaze4', 'reach4', 'ron3', 'kan4') AND top = dealer AND topv >= 30000",
            "西四局轮庄后没人达到 30000": "round_no = 11 AND NOT (result_kind = 'agari' AND dealer_won) AND NOT (result_kind IN ('exhaust', 'nm') AND dealer_tenpai) "
                                          "AND result_kind IN ('agari', 'exhaust', 'nm') AND topv < 30000",
        }
        for case, cond in queries.items():
            rows = con.execute(sql_head + f"""SELECT {ym_expr} AS ym, cont, count(*), min(substr(game_id, 1, 10)), max(substr(game_id, 1, 10))
                                             FROM c WHERE {cond} GROUP BY 1, 2""").fetchall()
            for ym, cont, n, tmin, tmax in rows:
                add(case, ym, bool(cont), int(n), tmin, tmax)
        # 西四局之后还有小局（round_no >= 12）的对局
        rows = con.execute(f"""SELECT game_id, max(round_no) FROM read_parquet('{path}') GROUP BY 1 HAVING max(round_no) >= 12""").fetchall()
        for gid, mr in rows:
            add("西四局之后仍有小局的对局（局数 round_no 的最大值见例子）", gid[:6], True, 1, gid[:10], gid[:10])
            agg[("西四局之后仍有小局的对局（局数 round_no 的最大值见例子）", gid[:6])]["example"] = f"{gid} 最大 round_no={mr}"
        print(f"[{y}] done ({time.time() - t0:.0f}s)", flush=True)

    out = os.path.join(a.out_dir, "transition_era_evidence.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["情形", "对局开局的年月", "下一局继续的小局数", "对局结束的小局数", "继续的对局里最晚的开局时间(年月日时)", "结束的对局里最早的开局时间(年月日时)", "例子"])
        for (case, ym), d in sorted(agg.items()):
            w.writerow([case, ym, d["cont"], d["end"], d["cont_last"], "" if d["end_first"] == "~" else d["end_first"], d.get("example", "")])
    # 屏幕上只列前后几行
    print("情形 | 年月 | 继续 | 结束 | 继续最晚 | 结束最早")
    for (case, ym), d in sorted(agg.items()):
        if case.startswith("听牌止") and not ("201004" <= ym <= "201007" or ym == "2011-2024"):
            continue
        if case.startswith("西四局轮庄") and not (ym <= "200910" or ym == "2011-2024"):
            continue
        print(f"{case} | {ym} | {d['cont']} | {d['end']} | {d['cont_last']} | {'' if d['end_first'] == '~' else d['end_first']} {d.get('example', '')}")
    print(f"elapsed={time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
