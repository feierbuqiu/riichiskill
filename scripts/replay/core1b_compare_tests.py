"""CORE-1b 第 8 步：比较改动前后的 pytest 结果（junit XML），逐个测试列出“原来通过、改后不通过”的，并按模块汇总。

用法：python scripts/replay/core1b_compare_tests.py [--before ~/riichiskill/runs/core1b/tests_baseline] [--after .../tests_after]
                                                  [--extra-after DIR ...] [--out results/core1b]
输入：两个目录里每个模块一个 <模块>.xml（core1b_run_tests.sh 的输出）。--extra-after 给出补跑结果目录（同名模块的结果覆盖 --after 里的）。
输出：results/core1b/step8_test_comparison.csv（每个测试一行：模块、测试名、改前、改后、改后的简短原因）与
      results/core1b/step8_test_summary.csv（每个模块一行：改前后的通过、失败、跳过个数，新增测试个数）。
"""
import argparse
import csv
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict


def read_dir(d):
    """返回 {模块: {测试 id: (状态, 简短原因)}}；模块名取文件名（ms_replay 等）。"""
    out = {}
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".xml"):
            continue
        mod = fn[:-4]
        tree = ET.parse(os.path.join(d, fn))
        res = {}
        for tc in tree.iter("testcase"):
            tid = f"{tc.get('classname')}::{tc.get('name')}"
            st, why = "passed", ""
            for ch in tc:
                if ch.tag in ("failure", "error"):
                    st = "failed" if ch.tag == "failure" else "error"
                    msg = (ch.get("message") or "").strip().replace("\n", " ")
                    why = msg[:200]
                elif ch.tag == "skipped":
                    st = "skipped"
                    why = (ch.get("message") or "").strip().replace("\n", " ")[:120]
            res[tid] = (st, why)
        out[mod] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    home = os.path.expanduser("~/riichiskill/runs/core1b")
    ap.add_argument("--before", default=f"{home}/tests_baseline")
    ap.add_argument("--after", default=f"{home}/tests_after")
    ap.add_argument("--extra-after", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = a.out or os.path.join(root, "results", "core1b")
    os.makedirs(out_dir, exist_ok=True)
    before = read_dir(a.before)
    after = read_dir(a.after)
    for d in a.extra_after:
        after.update(read_dir(d))
    rows, summ = [], []
    broke = []
    for mod in sorted(set(before) | set(after)):
        b, f = before.get(mod, {}), after.get(mod, {})
        cnt_b, cnt_a = defaultdict(int), defaultdict(int)
        for st, _ in b.values():
            cnt_b[st] += 1
        for st, _ in f.values():
            cnt_a[st] += 1
        new = [t for t in f if t not in b]
        old_pass_now_fail = [t for t in b if b[t][0] == "passed" and f.get(t, ("missing", ""))[0] in ("failed", "error", "missing")]
        old_pass_now_pass = sum(1 for t in b if b[t][0] == "passed" and f.get(t, ("", ""))[0] == "passed")
        new_pass = sum(1 for t in new if f[t][0] == "passed")
        new_fail = sum(1 for t in new if f[t][0] in ("failed", "error"))
        summ.append([mod, cnt_b["passed"], cnt_b["failed"] + cnt_b["error"], cnt_b["skipped"],
                     cnt_a["passed"], cnt_a["failed"] + cnt_a["error"], cnt_a["skipped"], len(new), new_pass, new_fail,
                     old_pass_now_pass, len(old_pass_now_fail)])
        for t in sorted(set(b) | set(f)):
            sb, wb = b.get(t, ("absent", ""))
            sf, wf = f.get(t, ("absent", ""))
            if sb != sf or sf in ("failed", "error"):
                rows.append([mod, t, sb, sf, (wf or wb)])
        for t in old_pass_now_fail:
            broke.append((mod, t, f.get(t, ("missing", ""))[1]))
    with open(os.path.join(out_dir, "step8_test_comparison.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["module", "test", "before", "after", "reason_after"])
        w.writerows(rows)
    with open(os.path.join(out_dir, "step8_test_summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["module", "before_passed", "before_failed", "before_skipped", "after_passed", "after_failed",
                    "after_skipped", "new_tests", "new_passed", "new_failed", "old_passed_still_passed", "old_passed_now_failed"])
        w.writerows(summ)
        tot = [sum(r[i] for r in summ) for i in range(1, 12)]
        w.writerow(["TOTAL"] + tot)
    print("module, before(p/f/s), after(p/f/s), new tests (pass/fail), old-passed->failed")
    for r in summ:
        print(f"{r[0]:14s} before {r[1]}/{r[2]}/{r[3]}  after {r[4]}/{r[5]}/{r[6]}  new {r[7]} ({r[8]}/{r[9]})  broke {r[11]}")
    tot = [sum(r[i] for r in summ) for i in range(1, 12)]
    print(f"TOTAL          before {tot[0]}/{tot[1]}/{tot[2]}  after {tot[3]}/{tot[4]}/{tot[5]}  new {tot[6]} ({tot[7]}/{tot[8]})  broke {tot[10]}")
    print()
    print("old-passed -> now-failed tests:")
    for mod, t, why in broke:
        print(f"  [{mod}] {t} :: {why}")


if __name__ == "__main__":
    sys.exit(main())
