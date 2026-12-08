"""MS-5 第二步：B 通道（玉之间旧格式）的方差比（按年份与合计、三种计分、各类各组分别）、零均值检验、格子检验。读 10_apply.py 的 B 通道分片（标签 B5），
系数用 A 通道上估好的 coef_A.json 原样套用（不在 B 上调任何东西；在 B 上重估的系数只作漂移检查，不进任何表的主结果）。

输出（results/ms5/step2/）
  b_var_ratio.csv   方差比：范围（合计、各年、各档）× 计分 × 做法（事先定的、A 估出的系数三个变体、重估的下限）
  b_class_ratio.csv 各类各组分别：只用该类 / 起家 + 该类 / 逐类累加
  b_coef_refit.csv  在 B 合计上重估的系数与 A 上的系数的比较（漂移检查）
  b_zero_mean.csv、b_zero_mean_summary.csv、b_cells.csv、b_adjacent.csv、b_counts.csv
"""
import csv
import json
import os
import sys
import time

import numpy as np

from riichiskill.ms.luck import b5analysis as AN
from riichiskill.ms.luck import b5common as C
from riichiskill.ms.luck import b5stats as S
from riichiskill.ms.luck import b5tests as T

TAG = os.environ.get("MS5_B_TAG", "B5")                     # 试跑时用小试验分片的标签（T1），正式运行是 B5
OUT = C.results_dir("step2" if TAG == "B5" else f"step2_{TAG}")
SCORINGS = ("jade", "throne", "rank")
MAIN_VARIANT = "C"
CLS6 = T.CLS6


def write_csv(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def year_counts(years):
    """各年的对局数（只读分片里的 games）与各档对局数。"""
    out = {}
    for y in years:
        n = 0
        nt = {1: 0, 2: 0, 3: 0}
        for t in AN.B_TIERS:
            for f in S.shard_files(TAG, f"B-jade-{y}-{t}"):
                k = len(np.load(f, allow_pickle=False)["games"])
                n += k
                nt[int(t[1])] += k
        out[y] = (n, nt)
    return out


def note_multi(txt: str):
    C.note("\n" + txt)


def write_progress(var_rows, class_rows, refit_rows, zsum, zrows, partial: str = ""):
    """第二步的表出来就写进 progress/MS-5.txt。var_rows 的列：范围、计分、对局数、原始标准差、(事先定, 标准误)、(第 1 组也取 1)、(A)、(B)、(C)、(B 合计重估)。"""
    tag = f"（{partial}）" if partial else ""
    lines = [f"【第二步·B 通道（玉之间旧格式，结果量 = 截断成绩）方差比{tag}：修正后 ÷ 原始；括号内为 100 块刀切标准误；系数 = A 通道上估好的，原样套用】",
             "  范围                    计分          对局数      原始标准差   事先定的做法      估出的系数 A     估出的系数 B     估出的系数 C（主）  标准差之比 √(C)"]
    for r in var_rows:
        lines.append(f"  {r[0]:<20s}  {r[1]:<8s}  {r[2]:>10,d}  {r[3]:>8.2f}   {r[4]:.4f} ({r[5]:.4f})  {r[8]:.4f} ({r[9]:.4f})  {r[10]:.4f} ({r[11]:.4f})  {r[12]:.4f} ({r[13]:.4f})     {np.sqrt(r[12]):.4f}")
    note_multi("\n".join(lines))
    lines = ["【第二步·各类各组的方差比（B 合计，玉之间规则；系数 = A 上的变体 C；“逐类累加”依次加：配牌0、指示牌0、摸牌0、配牌1、指示牌1、摸牌1，0 = 南四局之前，1 = 南四局及以后）】"]
    for r in class_rows:
        if r[0] == T.scope_zh("B_total") and r[1] == C.SCORING_ZH["jade"]:
            inc = "" if r[5] == "" else f"  比上一步 {r[5]:+.4f}"
            lines.append(f"  {r[2]:<28s}  {r[3]:.4f} ({r[4]:.4f}){inc}")
    note_multi("\n".join(lines))
    lines = ["【第二步·B 合计上重估的系数与 A 上的系数（漂移检查，不进主结果；差的 z）】"]
    for sc_ in (C.SCORING_ZH["jade"],):
        xs = [r for r in refit_rows if r[0] == sc_]
        lines.append(f"  {sc_}：" + "；".join(f"{r[1]} A {r[2]:.3f} (B 重估 {r[4]:.3f}, z {r[6]:+.1f})" for r in xs))
    note_multi("\n".join(lines))
    lines = ["【第二步·零均值检验 z 的汇总（B 通道；块刀切；孪生 = 零假设对照）】", "  来源        座位                          量的类型                             行数   |z|>3 比例   最大|z|   z 的标准差"]
    for r in zsum:
        lines.append(f"  {r[0]:<8s}  {r[1]:<32s}  {r[2]:<34s}  {r[3]:>4d}   {r[4]:.3f}      {r[5]:.2f}     {r[6]:.3f}")
    note_multi("\n".join(lines))
    lines = ["【第二步·零均值检验按范围汇总（B 通道，分座位的行；含分年份与分档）】",
             "  来源        范围                                              行数   最大|z|   |z|>2 比例   |z|>3 比例   z 的标准差"]
    for r in T.zscope_summary(zrows):
        lines.append(f"  {r[0]:<8s}  {r[1]:<44s}  {r[2]:>4d}   {r[3]:.2f}      {r[4]:.3f}       {r[5]:.3f}       {r[6]:.3f}")
    note_multi("\n".join(lines))


def class_coef(beta: dict, cls: str, with_start: bool) -> dict:
    a = {}
    if with_start:
        a["start"] = beta["start"]
    for c in T.CLS_COLS[cls]:
        a[c] = beta[c]
    return a


def main(progress_tables: bool = True):
    t0 = time.time()
    sc = AN.start_constants()
    coefA = json.load(open(C.run_dir() / "coef_A.json", encoding="utf-8"))
    years = [y for y in C.B_YEARS if any(S.shard_files(TAG, f"B-jade-{y}-{t}") for t in AN.B_TIERS)]
    if not years:
        raise SystemExit("还没有 B 通道的分片")
    cnts = year_counts(years)
    totals = {"B_total": sum(v[0] for v in cnts.values())}
    for y in years:
        totals[f"B_{y}"] = cnts[y][0]
    for t in (1, 2, 3):
        totals[f"B_p{t}"] = sum(v[1][t] for v in cnts.values())
    C.note(f"31_b_stats: B 通道年份 {years}，对局数 {totals['B_total']:,}（第一档 {totals['B_p1']:,}、第二档 {totals['B_p2']:,}、第三档 {totals['B_p3']:,}）", progress=False)
    zm = T.ZeroMean(seat_scopes=("B_total",), skip=(), stats=T.B_STATS)
    var_rows, class_rows, refit_rows = [], [], []
    cells_parts, count_parts = [], []
    heads = {}
    for scoring in SCORINGS:
        w = C.SCORINGS[scoring]
        hp = C.HAS_PTS[scoring]
        moms = {k: S.MomAcc() for k in totals}
        off = {k: 0 for k in totals}
        for y in years:
            part = AN.b_part(y, tag=TAG, with_cells=(scoring == "jade"))
            Z = AN.z_columns(part, w, hp, sc)
            Zt = AN.z_columns(part, w, hp, sc, twin=True) if "clsT" in part else None
            masks = {"B_total": np.ones(len(part["games"]), bool), f"B_{y}": np.ones(len(part["games"]), bool)}
            for t in (1, 2, 3):
                masks[f"B_p{t}"] = part["tier"] == t
            for k, m in masks.items():
                nm = int(m.sum())
                if nm == 0:
                    continue
                blk = S.block_ids(nm, off[k], totals[k])
                off[k] += nm
                moms[k].add(Z[m], blk)
                zm.add(scoring, "actual", k, Z[m], blk)
                if Zt is not None:
                    zm.add(scoring, "twin", k, Zt[m], blk)
            if scoring == "jade":
                part.pop("cls", None)
                part.pop("clsT", None)
                cells_parts.append({k: part[k] for k in ("room", "year", "games", "cells", "adj", "cnt")})
            del Z, Zt, part
            C.note(f"31_b_stats {scoring} {y}: 完成，用时 {time.time() - t0:.0f} 秒", progress=False)
        # ------------------------------------------------------------------ 方差比
        naive = S.coef_dict(S.naive_coef(hp, False))
        naive_g1 = S.coef_dict(S.naive_coef(hp, True))
        cf = {v: coefA[scoring][v]["beta"] for v in ("A", "B", "C")}
        nF, S1F, S2F = moms["B_total"].tot()
        covF = S._cov(nF, S1F, S2F)
        sdY = float(np.sqrt(covF[S.CI["Y"], S.CI["Y"]]))
        M, names = S.tie_matrix("C", hp)
        th_B, se_B = S.theta_jk(moms["B_total"], "Y", M)
        beta_refit = S.coef_dict(M @ th_B)
        for k in totals:
            if totals[k] == 0:
                continue
            row = [T.scope_zh(k), C.SCORING_ZH[scoring], totals[k]]
            n_, S1_, S2_ = moms[k].tot()
            cov_ = S._cov(n_, S1_, S2_)
            row.append(float(np.sqrt(cov_[S.CI["Y"], S.CI["Y"]])))
            for a in (naive, naive_g1, cf["A"], cf["B"], cf["C"], beta_refit):
                r, s = S.ratio_u(moms[k], "Y", a)
                row += [r, s]
            var_rows.append(row)
            if k == "B_total":
                heads[scoring] = (S.ratio_u(moms[k], "Y", cf[MAIN_VARIANT]), S.ratio_u(moms[k], "Y", naive), sdY)
        # ------------------------------------------------------------------ 各类各组分别（合计与各年）
        for k in totals:
            if totals[k] == 0:
                continue
            b = cf[MAIN_VARIANT]
            r, s = S.ratio_u(moms[k], "Y", {"start": b["start"]})
            class_rows.append([T.scope_zh(k), C.SCORING_ZH[scoring], "起家项单独", r, s, ""])
            cum = {"start": b["start"]}
            prev = r
            for cls in ("deal0", "ind0", "draw0", "deal1", "ind1", "draw1"):
                r1, s1 = S.ratio_u(moms[k], "Y", class_coef(b, cls, False))
                r2, s2 = S.ratio_u(moms[k], "Y", class_coef(b, cls, True))
                cum.update(class_coef(b, cls, False))
                r3, s3 = S.ratio_u(moms[k], "Y", cum)
                class_rows.append([T.scope_zh(k), C.SCORING_ZH[scoring], f"{C.CLASS_ZH[cls]}：只用该类", r1, s1, ""])
                class_rows.append([T.scope_zh(k), C.SCORING_ZH[scoring], f"{C.CLASS_ZH[cls]}：起家 + 该类", r2, s2, ""])
                class_rows.append([T.scope_zh(k), C.SCORING_ZH[scoring], f"{C.CLASS_ZH[cls]}：逐类累加到这一类", r3, s3, r3 - prev])
                prev = r3
        # ------------------------------------------------------------------ 漂移检查：B 合计上重估的系数与 A 上的系数
        for nm, a, se in zip(names, th_B, se_B):
            thA = coefA[scoring]["C"]["theta"][coefA[scoring]["C"]["names"].index(nm)]
            seA = coefA[scoring]["C"]["se"][coefA[scoring]["C"]["names"].index(nm)]
            refit_rows.append([C.SCORING_ZH[scoring], nm, thA, seA, a, se, (a - thA) / np.hypot(se, seA)])
        del moms
    write_csv("b_var_ratio.csv", ["范围", "计分", "对局数", "原始成绩的标准差", "方差比：事先定的做法（系数 1，南四局及以后 0）", "标准误", "方差比：第 1 组也取 1", "标准误",
                                  "方差比：A 上估的系数 A（7 个）", "标准误", "方差比：A 上估的系数 B", "标准误", "方差比：A 上估的系数 C（13 个）", "标准误",
                                  "对照：在 B 合计上重估的系数 C（不是主结果）", "标准误"], var_rows)
    write_csv("b_class_ratio.csv", ["范围", "计分", "做法（系数 = A 上估的变体 %s）" % MAIN_VARIANT, "方差比", "标准误", "比上一步的增量"], class_rows)
    write_csv("b_coef_refit.csv", ["计分", "参数", "A 上的估计", "标准误", "B 合计上重估", "标准误", "差的 z"], refit_rows)
    zrows = zm.rows()
    write_csv("b_zero_mean.csv", ["范围", "计分", "量", "座位", "来源", "样本数", "均值", "块刀切标准误", "z"], zrows)
    write_csv("b_zero_mean_summary.csv", ["来源", "座位", "量的类型", "行数", "|z|>3 的比例", "最大 |z|", "z 的标准差"], T.z_summary(zrows))
    if cells_parts:
        for p in cells_parts:
            p["room"] = "jade"
        write_csv("b_cells.csv", ["范围", "组", "最小格子大小", "来源", "标量", "节点种类", "角色", "格子数", "节点数", "z 的均值", "z 的标准差", "|z|>3 的比例", "最大 |z|"],
                  [["玉之间旧格式合计"] + r[1:] for r in T.cell_rows(cells_parts) if r[0] == "玉之间 A"])
        write_csv("b_adjacent.csv", ["范围", "相邻对数", "相邻乘积的均值", "z"], [["玉之间旧格式合计"] + r[1:] for r in T.adj_rows(cells_parts) if r[0] == "玉之间 A"])
        write_csv("b_counts.csv", ["范围", "对局数", "类别", "组", "算进去的节点数", "因开杠略去的节点数"], [["玉之间旧格式合计"] + r[1:] for r in T.count_rows(cells_parts) if r[0] == "玉之间 A"])
    print("B 通道方差比（合计）：计分，A 上估的变体 %s，事先定的做法，原始标准差" % MAIN_VARIANT)
    for sc_name, ((r, s), (r0, s0), sd) in heads.items():
        print(f"  {C.SCORING_ZH[sc_name]:<10s} 变体{MAIN_VARIANT} {r:.4f}±{s:.4f}（标准差之比 {np.sqrt(r):.4f}）  事先定 {r0:.4f}±{s0:.4f}  原始标准差 {sd:.2f}")
    expected = 2_268_544
    partial = "" if totals["B_total"] >= expected else f"部分：已完成 {totals['B_total']:,} / {expected:,} 个对局（第一档 {totals['B_p1']:,}、第二档 {totals['B_p2']:,}、第三档 {totals['B_p3']:,}）"
    if progress_tables:
        write_progress(var_rows, class_rows, refit_rows, T.z_summary(zrows), zrows, partial=partial)
        head = "；".join(f"{C.SCORING_ZH[k]} 方差比 {r:.4f}，标准差降到原来的 {np.sqrt(r):.4f}" for k, ((r, s), (r0, s0), sd) in heads.items())
        C.note(f"头条一·玉之间单个半庄的起伏（结果量 = 截断成绩，修正后 ÷ 原始；B 通道{'（' + partial + '）' if partial else '全量'}）：{head}")
    C.note(f"31_b_stats 完成：表在 {OUT}，用时 {time.time() - t0:.0f} 秒", progress=False)
    return heads


if __name__ == "__main__":
    sys.exit(0 if main(progress_tables="--no-progress-tables" not in sys.argv) else 1)
