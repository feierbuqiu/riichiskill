"""IND-4 第一步（检验 B）：向前看。账号在截断点 N（只用前 N 个半庄）的窗口后验（整段、最近 500、最近 1000），对其后紧接着 K 个半庄的修正后平均（王座之间 K = 100；玉之间 K = 25 个抽到的半庄为主，另给 K = 100）。
截断点格子、结果、账号折沿用 IND-1 / IND-3 检验 5（p_fwd.py）；窗口后验没有漂移项，预测标准差 = √(后验方差 + s²/K)；先验取平滑表（prod）。
  并排比较：只留前 N 个半庄都有技术分的账号（王座之间 N ≤ 1000；玉之间 N ≤ 195 个抽到的）；预测者 = 只用成绩记录、加技术分、加合成分 S、只用打法 S₀（同一批行）。
  S₀ 的全部账号检验：全部账号；预测者 = 只用成绩记录、S₀；短记录与长记录（王座之间 N ≥ 1500、玉之间抽样 N ≥ 260）分开合并。
通过线事先写定（同拆半检验）：合并行的名义 80%、95% 覆盖与名义相差不超过 3 个百分点；斜率的 95% 区间含 1。
用法：v7_run.sh v7_33_test_forward.py [throne] [jade]
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import p_fwd as FW
from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_tests as PT
from riichiskill.ms.ind import w_pop as PP

B = 200
SEED = 20261218
KLIST = {"throne": (100,), "jade": (25, 100)}
WLAB = PT.WLAB


def run_four(P, room, co, K, Wb, rng, csv, summ):
    rec = P["rec"]
    names = list(PT.NAMES)
    cols = {}
    for lab, N, r in FW.fwd_cells(rec, room, co, K, P, True):
        col = cols.setdefault(PT.cover_key(room, lab, N), PT.Collector(names, B, calib=True))      # 原覆盖档与新档（扩展技术分才有的更长记录）分开合并
        col.start_cell()
        col.add(r, Wb)
        col.end_cell(dict(N=N, w=r["w"], n_acc=int(len(r["aidx"]))))
    lines, calL = [], []
    cols = dict(sorted(cols.items(), key=lambda kv: (PT.PS.LABELS.index(kv[0].partition("+")[0]), "+" in kv[0])))
    for ck, col in cols.items():
        lab, _, cov = ck.partition("+")
        summ.append(dict(room=room, test=f"fwd_four_K{K}", mode="prod", window=lab, cover=cov or "orig", **PT.pooled_summary(col, names)))
        lines += PT.pooled_table(col, names, PT.wlab(ck))
        PT.cell_csv(csv, room, f"fwd_four_K{K}", "forward", "prod", ck, col, names)
        cal = col.calibration(Wb, rng)
        calL += PT.cal_lines(cal, names, PT.wlab(ck))
    return lines, calL, cols


def run_s0_all(P, room, co, K, Wb, rng, csv, summ):
    rec = P["rec"]
    names = ["results", "S0"]
    cols = {}
    for lab, N, r in FW.fwd_cells(rec, room, co, K, P, False):
        cls = "long" if N >= FW.LONG_N[room] else "short"
        col = cols.setdefault((lab, cls), PT.Collector(names, B, calib=True))
        col.start_cell()
        col.add(r, Wb)
        col.end_cell(dict(N=N, w=r["w"], n_acc=int(len(r["aidx"]))))
    L, C = [], []
    for (lab, cls), col in sorted(cols.items(), key=lambda kv: (PT.PS.LABELS.index(kv[0][0]), kv[0][1] != "short")):
        wl = f"{WLAB[lab]}，{'长记录' if cls == 'long' else '短记录'}"
        summ.append(dict(room=room, test=f"fwd_s0all_K{K}", mode="prod", window=lab, cls=cls, **PT.pooled_summary(col, names)))
        L += PT.pooled_table(col, names, wl)
        PT.cell_csv(csv, room, f"fwd_s0all_{cls}_K{K}", "forward", "prod", lab, col, names)
        for c in col.cells:
            mt = c["meta"]
            r0, r1 = c["res"]["results"], c["res"]["S0"]
            dd, rr = c["pair"].diff("results", "S0"), c["pair"].ratio("S0", "results")
            L.append(f"| {wl}：N = {mt['N']}（w = {mt['w']}；账号 {mt['n_acc']:,}） | 只用成绩记录 / S₀ | {r0['n']:,.0f} | {r0['cov80']:.1%} / {r1['cov80']:.1%} | {r0['cov95']:.1%} / {r1['cov95']:.1%} | "
                     f"{r0['slope']:.2f} [{r0['slope_lo']:.2f}, {r0['slope_hi']:.2f}] / {r1['slope']:.2f} [{r1['slope_lo']:.2f}, {r1['slope_hi']:.2f}] | {'是' if r0['ok'] else '否'} / {'是' if r1['ok'] else '否'} | | {PT.f3(rr)} | {PT.f3(dd, 2)} |")
        C += PT.cal_lines(col.calibration(Wb, rng), names, wl)
    return L, C


def main():
    t0 = time.time()
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    for room in rooms:
        P = PT.load_context(room)
        rec = P["rec"]
        Wb = PP.weight_matrix(rec, B, SEED)[:, 3:]
        rng = np.random.default_rng(SEED)
        co = FW.clean_co(room, FW.load_co(room), rec.bad_acc)
        unit = "抽到的半庄" if room == "jade" else "半庄"
        P4.note(f"[v7_33] {room}：账号 {rec.n_acc:,}；向前看的行 {len(co['N']):,}；不进检验的账号 {int(rec.bad_acc.sum())} {P4.rss_mb()}", progress=False)
        csv, summ = [], []
        for K in KLIST[room]:
            lines, calL, cols = run_four(P, room, co, K, Wb, rng, csv, summ)
            xt = P4.ext_title(room)
            cover_txt = (f"被检验账号 = 前 N 个半庄都有技术分的账号（原覆盖 N ≤ {P4.TECH_MAX_ORIG[room]}；扩展覆盖到 N = {P4.TECH_MAX[room]}，新档与原覆盖档分开合并，新档的合并行窗口列写“，新档”）"
                         if xt else f"被检验账号 = 前 N 个半庄都有技术分的账号（N ≤ {P4.TECH_MAX[room]}）")
            head = (f"截断点 = IND-1 的截断点格子（单位 = {unit}），只用前 N 个半庄给窗口后验，结果 = 其后紧接着 {K} 个{unit}的修正后平均；窗口后验没有漂移项，预测标准差 = √(后验方差 + s²/K)；"
                    f"{cover_txt}；预测者同一批行；先验 = 平滑表（prod）；窗口 = 整段、最近 500、最近 1000（窗口短于记录时 N ≥ 窗口 + {FW.NEED_E}）；"
                    f"账号重抽样 {B} 次；通过 = 合并行的 80%、95% 覆盖与名义相差不超过 3 个百分点且斜率的 95% 区间含 1；均方误差差 > 0 表示本行比只用成绩记录更准。")
            P4.block(f"第一步 检验B 并排 {P4.ROOM_NAME[room]}{xt} 向前看 K = {K}", [head] + PT.HEAD + lines)
            P4.block(f"第一步 检验B 并排 {P4.ROOM_NAME[room]}{xt} 向前看 K = {K}：逐格（S 对技术分）", PT.per_cell_lines(cols))
            P4.block(f"第一步 检验B 并排 {P4.ROOM_NAME[room]}{xt} 向前看 K = {K}：两人比较的校准", ["每格内随机配对（只取预测较高的一方在前）；预测 = 各预测者自己的后验。"] + PT.CAL_HEAD + calL)
            L, C = run_s0_all(P, room, co, K, Wb, rng, csv, summ)
            P4.block(f"第一步 检验B S₀ 全部账号 {P4.ROOM_NAME[room]}{xt} 向前看 K = {K}", [
                f"被检验账号 = 全部账号（含没有技术分的）；预测者 = 只用成绩记录、S₀；短记录 = N < {FW.LONG_N[room]}，长记录 = N ≥ {FW.LONG_N[room]}（单位 = {unit}）；先验 = 平滑表（prod）；每个合并行之后列出各格。"]
                     + PT.HEAD + L + ([""] + ["两人比较的校准"] + PT.CAL_HEAD + C if C else []))
            print(room, f"K={K} 完成", round(time.time() - t0), "秒", P4.rss_mb(), flush=True)
        P4.write_csv(P4.results_dir() / f"test_forward_{room}{P4.ext_tag(room)}.csv", csv)
        (P4.run_dir("step1") / f"summary_forward_{room}{P4.ext_tag(room)}.json").write_text(json.dumps(summ, ensure_ascii=False), encoding="utf-8")
        del P, Wb
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
