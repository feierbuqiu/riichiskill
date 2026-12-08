"""IND-4 第一步（检验 A）：合成分 S、S₀ 的拆半检验，与只用成绩记录、加技术分并排。
一半给后验（得分 + 该半的技术分 / 合成分），另一半的得分平均当结果，再对调（王座之间按序号单双分半为主、另加按打牌日单双分半；玉之间按打牌日单双分半）。
  并排比较（四个预测者同一批行）：被检验账号 = 打满 N 个半庄且前 N 个都有技术分；先验 = 该格在这批账号里另一折的逐格值（cell，主）与平滑表（prod，副）；
  S₀ 的“全部账号”检验：被检验账号 = 打满 N 个半庄的全部账号（含没有技术分的），预测者 = 只用成绩记录、S₀；短记录与长记录（王座之间 N ≥ 1500、玉之间抽样 N ≥ 260）分开合并。
通过线事先写定（与 IND-3 检验 4 相同）：合并行的名义 80%、95% 覆盖与名义相差不超过 3 个百分点；斜率的 95% 区间含 1；两人比较的校准每档差在 2 个标准误内。
用法：v7_run.sh v7_32_test_split.py [throne] [jade]
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_pop as PS
from riichiskill.ms.ind import p_syn as SY
from riichiskill.ms.ind import p_tests as PT
from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_pop as PP
from riichiskill.ms.ind import w_tech as TE
from riichiskill.ms.ind import w_tests as TT

B = 200
SEED = 20261217
WLAB = {"whole": "整段", "w1000": "最近1000", "w500": "最近500"}
LONG_N = {"throne": 1500, "jade": 260}               # 长记录的起点（王座之间完整半庄数；玉之间抽到的半庄数）


def run_four(P: dict, room: str, split: str, mode: str, Wb, rng, csv: list, summ: list):
    """四个预测者并排（有技术分的账号）；每种窗口一个合并行。返回 (表, 校准表)。"""
    rec = P["rec"]
    names = list(PT.NAMES)
    lines, cal_lines_ = [], []
    cols = {}
    for lab in PS.LABELS:
        if lab not in P["spS"].series or lab not in P["tp"].series:
            continue
        cc_ = {}                                           # 合并行的键 → 收集器：原覆盖的记录长度档与新档（扩展技术分才有的更长记录）分开合并
        for (N, w) in P["spS"].series[lab]:
            if (N, w) not in [tuple(k) for k in P["tp"].series[lab]]:
                continue
            ids, rows = PT.split_rows(rec, room, lab, N, w, split, P, mode, True)
            if not rows:
                continue
            col = cc_.setdefault(PT.cover_key(room, lab, N), PT.Collector(names, B, calib=(mode == "cell")))
            col.start_cell()
            for r in rows:
                col.add(r, Wb)
            col.end_cell(dict(N=N, w=w, n_acc=int(len(rows[0]["aidx"]))))
        for ck, col in sorted(cc_.items(), key=lambda kv: "+" in kv[0]):
            if not col.cells:
                continue
            cols[ck] = col
            cov = ck.partition("+")[2] or "orig"
            summ.append(dict(room=room, test="split_four", split=split, mode=mode, window=lab, cover=cov, **PT.pooled_summary(col, names)))
            lines += PT.pooled_table(col, names, PT.wlab(ck))
            PT.cell_csv(csv, room, "split_four", split, mode, ck, col, names)
            if mode == "cell":
                cal = col.calibration(Wb, rng)
                cal_lines_ += PT.cal_lines(cal, names, PT.wlab(ck))
                for n, cc in cal.items():
                    for c in cc:
                        shown = c["n_pairs"] >= 300 if c["high_gap"] else c["n_pairs"] > 300
                        csv.append(dict(room=room, test="split_four_calib", split=split, mode=mode, window=lab, cover=cov, predictor=n, n_pairs=c["n_pairs"], bin_lo=c["lo"], bin_hi=c["hi"],
                                        pred=c["pred"] if shown else None, actual=c["actual"] if shown else None, gap=c["gap"] if shown else None, gap_se=c["gap_se"] if shown else None))
    return lines, cal_lines_, cols


def run_s0_all(P: dict, room: str, split: str, mode: str, Wb, rng, csv: list, summ: list):
    """S₀ 的全部账号检验：每种窗口、每种记录长度类（短 / 长）一个合并行；每格也列出。"""
    rec = P["rec"]
    names = ["results", "S0"]
    out = []
    for lab in PS.LABELS:
        if lab not in P["spS0"].series:
            continue
        for cls, test in (("short", lambda N: N < LONG_N[room]), ("long", lambda N: N >= LONG_N[room])):
            col = PT.Collector(names, B, calib=(mode == "cell"))
            for (N, w) in P["spS0"].series[lab]:
                if not test(N):
                    continue
                ids, rows = PT.split_rows(rec, room, lab, N, w, split, P, mode, False)
                if not rows:
                    continue
                col.start_cell()
                for r in rows:
                    col.add(r, Wb)
                col.end_cell(dict(N=N, w=w, n_acc=int(len(rows[0]["aidx"]))))
            if not col.cells:
                continue
            PT.cell_csv(csv, room, f"split_s0all_{cls}", split, mode, lab, col, names)
            cal = col.calibration(Wb, rng) if mode == "cell" else {}
            out.append((lab, cls, col, cal))
            summ.append(dict(room=room, test="split_s0all", split=split, mode=mode, window=lab, cls=cls, **PT.pooled_summary(col, names)))
    return out


def s0_lines(res: list, room: str) -> tuple[list, list]:
    L, C = [], []
    for lab, cls, col, cal in res:
        wl = f"{WLAB[lab]}，{'长记录' if cls == 'long' else '短记录'}"
        L += PT.pooled_table(col, ["results", "S0"], wl)
        for c in col.cells:
            mt = c["meta"]
            r0, r1 = c["res"]["results"], c["res"]["S0"]
            dd, rr = c["pair"].diff("results", "S0"), c["pair"].ratio("S0", "results")
            L.append(f"| {wl}：N = {mt['N']}（w = {mt['w']}；账号 {mt['n_acc']:,}） | 只用成绩记录 / S₀ | {r0['n']:,.0f} | {r0['cov80']:.1%} / {r1['cov80']:.1%} | {r0['cov95']:.1%} / {r1['cov95']:.1%} | "
                     f"{r0['slope']:.2f} [{r0['slope_lo']:.2f}, {r0['slope_hi']:.2f}] / {r1['slope']:.2f} [{r1['slope_lo']:.2f}, {r1['slope_hi']:.2f}] | {'是' if r0['ok'] else '否'} / {'是' if r1['ok'] else '否'} | | {PT.f3(rr)} | {PT.f3(dd, 2)} |")
        if cal:
            C += PT.cal_lines(cal, ["results", "S0"], wl)
    return L, C


def main():
    t0 = time.time()
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    for room in rooms:
        P = PT.load_context(room)
        rec = P["rec"]
        Wm = PP.weight_matrix(rec, B, SEED)
        Wb = Wm[:, 3:]
        splits = ("par", "day") if room == "throne" else ("day",)
        P["spS0t"] = PT.restricted_family(rec, P["spS"], P["coefS0"], P["gm"], P["pop_all"], Wm[:, :3], splits)
        rng = np.random.default_rng(SEED)
        csv, summ = [], []
        P4.note(f"[v7_32] {room}：账号 {rec.n_acc:,} {P4.rss_mb()}（{time.time() - t0:.0f} 秒）", progress=False)
        for split in splits:
            sname = {"par": "序号单双", "day": "打牌日单双"}[split]
            prim = (split == "par") if room == "throne" else True
            for mode in ("cell", "prod", "prod0"):
                lines, calL, cols = run_four(P, room, split, mode, Wb, rng, csv, summ)
                mname = {"cell": "先验 = 该格在被检验账号里另一折的逐格值（cell）",
                         "prod": "先验 = 平滑表（prod：S 的 V 取全部账号的 V 乘 r_V，r_S、r_C 等取可评价账号的比值）",
                         "prod0": "先验 = 平滑表（prod0：V 取全部账号，不乘 r_V；只为对照）"}[mode]
                tag = "主" if (prim and mode == "cell") else "副"
                xt = P4.ext_title(room)
                xnote = (f"扩展覆盖：技术分覆盖到 N = {P4.TECH_MAX[room]}；原覆盖档（N ≤ {P4.TECH_MAX_ORIG[room]}）与新档分开合并（新档的合并行窗口列写“，新档”），系数与人群表都按扩展覆盖重估；" if xt else "")
                P4.block(f"第一步 检验A 并排 {P4.ROOM_NAME[room]}{xt} 拆半（{sname}；{mname}）[{tag}]", [
                    xnote + f"被检验账号 = 打满 N 个半庄且前 N 个都有技术分的账号；预测者同一批行：只用成绩记录、加技术分（IND-3 的二元正态，只用给定半的技术分）、加合成分 S、只用打法 S₀（S₀ 的先验在同一批有技术分的账号里估）；"
                    f"{'给定半 = 序号偶数 / 奇数的半庄' if split == 'par' else '给定半 = 偶数打牌日 / 奇数打牌日的半庄'}，结果 = 另一半的得分平均；预测标准差含结果半的噪声；账号重抽样 {B} 次；"
                    "通过 = 合并行的 80%、95% 覆盖与名义相差不超过 3 个百分点且斜率的 95% 区间含 1；均方误差差 > 0 表示本行比只用成绩记录更准；各格逐行见 results/ind4/test_split_*.csv。"] + PT.HEAD + lines)
                if mode == "cell":
                    P4.block(f"第一步 检验A 并排 {P4.ROOM_NAME[room]}{xt} 拆半（{sname}）：两人比较的校准", [
                        "每格内随机配对（只取预测较高的一方在前），预测 = 各预测者自己的后验；档内预测与实际的差在 2 个标准误内算通过。"] + PT.CAL_HEAD + calL)
                    P4.block(f"第一步 检验A 并排 {P4.ROOM_NAME[room]}{xt} 拆半（{sname}）：逐格（S 对技术分）", PT.per_cell_lines(cols))
                if mode == "prod0":
                    print(room, split, mode, "完成", round(time.time() - t0), "秒", P4.rss_mb(), flush=True)
                    continue
                res = run_s0_all(P, room, split, mode, Wb, rng, csv, summ)
                L, C = s0_lines(res, room)
                P4.block(f"第一步 检验A S₀ 全部账号 {P4.ROOM_NAME[room]}{xt} 拆半（{sname}；{mname}）", [
                    f"被检验账号 = 打满 N 个半庄的全部账号（含没有技术分的）；预测者 = 只用成绩记录、S₀（先验均取 S₀ 在全部账号里的{'逐格值' if mode == 'cell' else '平滑表'}）；短记录 = N < {LONG_N[room]}，长记录 = N ≥ {LONG_N[room]}"
                    f"{'（玉之间单位 = 抽到的半庄）' if room == 'jade' else ''}；每个合并行之后列出各格（格内账号少，区间宽）。"] + PT.HEAD + L +
                    ([""] + ["两人比较的校准"] + PT.CAL_HEAD + C if C else []))
                print(room, split, mode, "完成", round(time.time() - t0), "秒", P4.rss_mb(), flush=True)
        P4.write_csv(P4.results_dir() / f"test_split_{room}{P4.ext_tag(room)}.csv", csv)
        (P4.run_dir("step1") / f"summary_split_{room}{P4.ext_tag(room)}.json").write_text(json.dumps(summ, ensure_ascii=False), encoding="utf-8")
        del P, Wm, Wb
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
