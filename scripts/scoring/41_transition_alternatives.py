"""CORE-2 第四部分的补充：终局与连庄规则逐条换成备选规则，全量核对里会有多少小局与牌谱不一致。

对每个备选规则各跑一遍 40_check_transition.py（只改这一条，其余与采用的规则相同），把不一致的小局数与主要类型汇总成一张表。
采用的规则本身的结果见 transition_by_year.csv（2,325,476 局、24,844,908 小局里 1 个不一致）。
用法：python -I -B 41_transition_alternatives.py --catalog <目录> --out-dir <结果目录> [--procs 5] [--only 名字,名字]
"""
import argparse
import csv
import os
import subprocess
import sys
import time

ALTS = [
    ("no_era", "不按开局时间取早期规则，全部对局用现行规则", ["--no-era"]),
    ("bust_below_1", "恰好 0 点也算飞（低于 100 点即结束）", ["--rules=bust_below=1"]),
    ("west_end_any_hand", "西场：亲家连庄时只要有人达到 30000 就结束", ["--rules=west_end_on_any_hand=true"]),
    ("sticks_count_for_target", "判断“达到 30000”时，一位先加上场上剩余供托", ["--rules=count_leftover_sticks_for_target=true"]),
    ("stop_on_abortive", "南四与西场：途中流局时亲家是一位并达到 30000 也结束", ["--rules=stop_applies_to_abortive=true"]),
    ("no_tenpai_stop", "没有听牌止（亲家荒牌听牌且是一位并达到 30000 时仍连庄）", ["--rules=tenpai_stop=false"]),
    ("no_agari_stop", "没有和了止（亲家和了且是一位并达到 30000 时仍连庄）", ["--rules=agari_stop=false"]),
    ("west4_end_on_renchan", "西四局亲家连庄也结束", ["--rules=west4_end_even_if_renchan=true"]),
    ("target_30100", "达到线是严格大于 30000（30100 起）", ["--rules=target=30100"]),
    ("target_29900", "达到线是 29900", ["--rules=target=29900"]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sub = os.path.join(a.out_dir, "transition_alternatives")
    os.makedirs(sub, exist_ok=True)
    only = set(filter(None, a.only.split(",")))
    t0 = time.time()
    print(f"transition alternatives start {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    summary = []
    for tag, desc, extra in ALTS:
        if only and tag not in only:
            continue
        t1 = time.time()
        cmd = [sys.executable, "-I", "-B", os.path.join(here, "40_check_transition.py"), "--catalog", a.catalog,
               "--out-dir", sub, "--procs", str(a.procs), "--tag", tag] + extra
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if p.returncode != 0:
            print(f"[{tag}] FAILED rc={p.returncode}\n{p.stderr[-2000:]}", flush=True)
            continue
        with open(os.path.join(sub, f"{tag}_by_year.csv"), encoding="utf-8") as f:
            rows = list(csv.reader(f))
        total = dict(zip(rows[0], rows[-1]))
        classes = []
        with open(os.path.join(sub, f"{tag}_mismatch_classes.csv"), encoding="utf-8") as f:
            for r in list(csv.reader(f))[1:]:
                classes.append((int(r[4]), "/".join(x for x in r[:4] if x)))
        classes.sort(reverse=True)
        top = "；".join(f"{n} 次 {name}" for n, name in classes[:3])
        summary.append((tag, desc, int(total["hands"]), int(total["violations"]), len(classes), top))
        print(f"[{tag}] violations={total['violations']} classes={len(classes)} ({time.time() - t1:.0f}s) {top}", flush=True)
    with open(os.path.join(a.out_dir, "transition_alternatives.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["编号", "备选规则（其余规则同采用的规则）", "核对的小局数", "不一致的小局数", "不一致类型数", "最多的三类"])
        w.writerows(summary)
    print(f"elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
