"""MS-4 检验汇总：读 results/ms4/*_<后缀>.csv（30_stats.py 的输出），按 VAL-3a 事先定好的报警标准逐项判断，
写 results/ms4/checks_<后缀>.csv（每项一行：范围、检验、项目、值、标准、状态）与 checks_summary_<后缀>.csv（范围 × 检验 的报警个数），并打印报警明细。

报警标准（与 scripts/luck2/90_summary.py 开头相同，只多一条方差比的检查）：
  C0 方差比：某一类修正项扣掉之后的方差比不得高于 1 + 3 倍刀切标准误（植入“摸牌项符号取反”时摸牌项的方差比会升到 2 以上）；
  C1 格子零均值（每格至少 200 个节点，平均顺位尺度，实际结果）：任一节点种类 × 角色的 最大|z| > 4；格子数 ≥ 50 时还要求
      |z|>3 占比 ≤ 2%，且 z 标准差在 [0.85, 1.15] 内或与零假设孪生的 z 标准差相差不超过 0.15；
  C2 对局级按起家座位：配牌、指示牌、摸牌、里宝、节点四类合计 各 4 个座位的 |z| 任一 > 3.5；
  C3 按局序 × 座位（16 局序 × 4 座位，每格至少 100 个小局）：任一格 |z| > 4，或汇总的 z 标准差不在 [0.75, 1.25]；
  C4 类别间相关（10 对）：任一对 |z| > 3.3；
  C5 相邻摸牌节点修正项乘积：|z| > 3。
C1 另按庄家第一摸的两个时期（e0 转换工具指定牌、e1 真实摸牌）分别判断（zero_mean_cells_by_era_<后缀>.csv）。
用法（run.sh 32_checks.py ...）：--suffix A0 [--out-suffix A0] [--sub plants]
"""
import argparse
import csv

import numpy as np

from riichiskill.ms.luck import common as C


def load_csv(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def check_variance(rows):
    out = []
    for r in rows or []:
        ratio, se = fnum(r["方差比(β=1)"]), fnum(r["刀切SE"])
        bad = ratio > 1 + 3 * se
        out.append([r["范围"], "C0 方差比", f"{r['计分']}/{r['类别']}", f"{ratio:.5f}", f"≤ 1 + 3·SE = {1 + 3 * se:.5f}", "报警" if bad else "通过"])
    return out


def check_cells(rows):
    """按范围分组；rows 的“范围”可含“ / e0 …”“ / e1 …”后缀。"""
    out = []
    by = {}
    for r in rows or []:
        if r["格子最小节点数"] != "200" or r["标量"] != "平均顺位尺度":
            continue
        by.setdefault((r["范围"], r["节点种类"], r["角色"]), {})[r["来源"]] = r
    for (scope, kind, role), d in by.items():
        v = d.get("实际")
        if v is None or int(float(v["格子数"])) == 0:
            continue
        sim = d.get("零假设孪生")
        cells, zmax, share, zstd = int(float(v["格子数"])), fnum(v["最大|z|"]), fnum(v["|z|>3占比"]), fnum(v["z标准差"])
        item = f"{kind}/{role}（{cells} 格，{int(float(v['节点数']))} 节点）"
        bad = []
        if zmax > 4.0:
            bad.append(f"最大|z| {zmax:.2f} > 4")
        if cells >= 50:
            if share > 0.02:
                bad.append(f"|z|>3 占比 {share:.3f} > 2%")
            if not (0.85 <= zstd <= 1.15) and (sim is None or abs(zstd - fnum(sim["z标准差"])) > 0.15):
                bad.append(f"z 标准差 {zstd:.3f} 不在 [0.85, 1.15]" + (f"（孪生 {fnum(sim['z标准差']):.3f}）" if sim else ""))
        out.append([scope, "C1 格子零均值", item, f"最大|z| {zmax:.2f}，|z|>3 占比 {share:.3f}，z 标准差 {zstd:.3f}", "；".join(bad) if bad else "最大|z|≤4，占比≤2%，标准差在区间内或与孪生一致",
                    "报警" if bad else "通过"])
    return out


def check_seat(rows):
    out = []
    for r in rows or []:
        if not r["起家座位"].startswith("座位"):
            continue
        z = fnum(r["z"])
        out.append([r["范围"], "C2 起家座位", f"{r['类别']}/{r['起家座位']}", f"z = {z:+.2f}", "|z| ≤ 3.5", "报警" if abs(z) > 3.5 else "通过"])
    return out


def check_round(rows):
    out = []
    zmax = {}
    for r in rows or []:
        if r["局序"] == "汇总":
            std = fnum(r["标准误"])
            out.append([r["范围"], "C3 局序×座位", f"{r['类别']}：z 标准差（{r['小局数']} 格）", f"{std:.3f}", "[0.75, 1.25]", "报警" if not (0.75 <= std <= 1.25) else "通过"])
            continue
        z = fnum(r["z"])
        k = (r["范围"], r["类别"])
        zmax[k] = max(zmax.get(k, 0.0), abs(z)) if z == z else zmax.get(k, 0.0)
    for (scope, cat), m in zmax.items():
        out.append([scope, "C3 局序×座位", f"{cat}：最大|z|", f"{m:.2f}", "≤ 4", "报警" if m > 4 else "通过"])
    return out


def check_corr(rows):
    out = []
    for r in rows or []:
        z = fnum(r["z"])
        out.append([r["范围"], "C4 类别间相关", f"{r['类别1']}–{r['类别2']}", f"相关 {fnum(r['相关系数']):+.4f}，z = {z:+.2f}", "|z| ≤ 3.3", "报警" if abs(z) > 3.3 else "通过"])
    return out


def check_adj(rows):
    out = []
    for r in rows or []:
        z = fnum(r["z"])
        out.append([r["范围"], "C5 相邻摸牌乘积", f"{r['相邻摸牌节点对数']} 对", f"乘积均值 {fnum(r['乘积均值']):.3e}，z = {z:+.2f}", "|z| ≤ 3", "报警" if abs(z) > 3 else "通过"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="A0")
    ap.add_argument("--out-suffix", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--sub", default="", help="results/ms4/<子目录>（植入错误对照用 plants）")
    a = ap.parse_args()
    suf = a.suffix
    R = C.RESULTS / a.sub if a.sub else C.RESULTS
    rows = []
    rows += check_variance(load_csv(R / f"var_ratio_{suf}.csv"))
    rows += check_cells(load_csv(R / f"zero_mean_cells_{suf}.csv"))
    rows += check_cells(load_csv(R / f"zero_mean_cells_by_era_{suf}.csv"))
    rows += check_seat(load_csv(R / f"game_level_by_seat_{suf}.csv"))
    rows += check_round(load_csv(R / f"game_level_by_round_{suf}.csv"))
    rows += check_corr(load_csv(R / f"category_corr_{suf}.csv"))
    rows += check_adj(load_csv(R / f"adjacent_draw_{suf}.csv"))
    outs = a.out_suffix or suf
    with open(R / f"checks_{outs}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["范围", "检验", "项目", "值", "标准", "状态"])
        w.writerows(rows)
    summ = {}
    for r in rows:
        k = (r[0], r[1])
        s = summ.setdefault(k, [0, 0])
        s[0] += 1
        s[1] += int(r[5] == "报警")
    with open(R / f"checks_summary_{outs}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["范围", "检验", "项目数", "报警数"])
        for (scope, chk), (n, b) in summ.items():
            w.writerow([scope, chk, n, b])
    alarms = [r for r in rows if r[5] == "报警"]
    print(f"后缀 {suf}：共 {len(rows)} 项，报警 {len(alarms)} 项")
    if not a.quiet:
        for (scope, chk), (n, b) in summ.items():
            print(f"  {scope} | {chk} | {n} 项 | 报警 {b}")
        for r in alarms:
            print("  报警：", " | ".join(str(x) for x in r))
    C.note(f"32_checks {suf}: 共 {len(rows)} 项，报警 {len(alarms)} 项", progress=False)


if __name__ == "__main__":
    main()
