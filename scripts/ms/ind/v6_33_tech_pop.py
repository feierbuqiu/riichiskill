"""IND-3 第二步（技术分版）：有技术分的账号的人群量（逐格 + 各档合并）。输出 ~/riichiskill/ms/runs/ind3/pop/tech_<房间>.json、results/ind3/tech_cells_<房间>.csv 与 progress 的表。
用法：v6_run.sh v6_33_tech_pop.py [throne] [jade]（不写房间名 = 两个房间；IND-FINAL 只重算玉之间）。"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_pop as PP
from riichiskill.ms.ind import w_post as PO
from riichiskill.ms.ind import w_tech as TE
from riichiskill.ms.ind import w_tests as TT
from riichiskill.ms.ind.w_rec import Rec

B = 300
WLAB = {"whole": "整段", "w1000": "最近1000", "w500": "最近500", "w200": "最近200"}


def f2(v, d=1):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    t0 = time.time()
    lines_all = {}
    for room in [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]:
        rec = Rec(room, with_tech=True)
        pop = TT.load_pop(room, "" if room == "throne" else "main")
        Wm = PP.weight_matrix(rec, B, 20261209)
        d = TE.build_tech(rec, pop, Wm)
        (WP.RUN / "pop" / f"tech_{room}.json").write_text(json.dumps(d), encoding="utf-8")
        tp = TE.TechPop(d, pop)
        s2f = TT.s2_params(room)
        rows, lines = [], []
        lines.append("| 窗口 | N | 账号 | μ | V | μ_T | V_T | C_LT | 相关 ρ | σ_t²（账号内技术分方差） | 技术分噪声比值 | V ÷ 全体平滑 V | r_T = V_T ÷ V | r_C = C_LT ÷ V |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for lab, lst in tp.series.items():
            for j, (N, w) in enumerate(lst):
                c = tp.cells[(N, w)]
                Vall = pop.lookup(lab, N, "V_day", "all")
                rho = c['rho']['all']
                lines.append(f"| {WLAB[lab]}（{w}） | {N} | {c['n_acc']:,} | {f2(c['mu']['all'], 2)} | {f2(c['V_day']['all'])} [{f2(c['V_day']['lo'])}, {f2(c['V_day']['hi'])}] | {f2(c['muT']['all'], 2)} | "
                             f"{f2(c['V_T']['all'], 1)} [{f2(c['V_T']['lo'])}, {f2(c['V_T']['hi'])}] | {f2(c['C_LT']['all'])} [{f2(c['C_LT']['lo'])}, {f2(c['C_LT']['hi'])}] | {f2(rho, 2)} | "
                             f"{f2(c.get('sigt2', {}).get('all', np.nan), 0)} | {f2(c['ratio_t']['all'], 2) if 'ratio_t' in c else '—'} | {f2(c['V_day']['all'] / Vall, 2)} | {f2(c['rT']['all'], 2)} | {f2(c['rC']['all'], 2)} |")
                rows.append(dict(room=room, window=lab, N=N, w=w, n_acc=c["n_acc"], mu=c["mu"]["all"], V=c["V_day"]["all"], V_lo=c["V_day"]["lo"], V_hi=c["V_day"]["hi"], muT=c["muT"]["all"],
                                 V_T=c["V_T"]["all"], V_T_lo=c["V_T"]["lo"], V_T_hi=c["V_T"]["hi"], C_LT=c["C_LT"]["all"], C_LT_lo=c["C_LT"]["lo"], C_LT_hi=c["C_LT"]["hi"], rho=rho,
                                 sigt2=c.get("sigt2", {}).get("all", np.nan), s2=c.get("s2", {}).get("all", np.nan), ratio_t=c["ratio_t"]["all"] if "ratio_t" in c else np.nan))
        WP.write_csv(WP.results_dir() / f"tech_cells_{room}.csv", rows)
        lines_all[room] = lines
        # 合并因子
        pl = d["pooled"]
        l2 = ["| 窗口 | 因子 | 各档逐格值 | 合并后 [95%] | 折 0 / 折 1 |", "|---|---|---|---|---|"]
        for lab in pl:
            for key, nm in (("rT", "r_T = V_T ÷ V"), ("rC", "r_C = C_LT ÷ V")):
                p_ = pl[lab][key]
                l2.append(f"| {WLAB[lab]} | {nm} | " + " / ".join(f"{z:.2f}" for z in p_["per_cell"]) + f"（N = {'、'.join(map(str, p_['bins']))}） | {p_['all']:.2f} [{p_['lo']:.2f}, {p_['hi']:.2f}] | {p_['f0']:.2f} / {p_['f1']:.2f} |")
            dm = pl[lab]["dmu"]
            l2.append(f"| {WLAB[lab]} | 可评价账号的 μ 减全体平滑 μ | " + " / ".join(f"{z:+.2f}" for z in dm["all"]) + f"（N = {'、'.join(map(str, dm['bins']))}） | — | — |")
            l2.append(f"| {WLAB[lab]} | μ_T / σ_t² | — | {pl[lab]['muT']['all']:+.2f} / {pl[lab]['sigt2']['all']:.0f} | — |")
        # 后验标准差缩小（公式，整段窗口，s² = IND-1 参数）
        l3 = ["| 窗口 | N | n | 后验标准差 不带技术分 | 带技术分（整窗口技术分） | 比值 | R 不带 → 带 | 一个账号的技术分每高 1 个人群标准差，窗口水平均值高 |", "|---|---|---|---|---|---|---|---|"]
        for lab, lst in tp.series.items():
            for (N, w) in lst:
                pr = tp.prior(lab, N, "all", "prod")
                s2 = s2f["all"]
                nv = s2 / w
                d0 = np.sqrt(pr["V"] * nv / (pr["V"] + nv))
                _, d1 = PO.post_tech(pr["mu"], w, pr["muT"], w, pr["mu"], pr["V"], pr["muT"], pr["VT"], pr["C"], s2, pr["sigt2"])
                R0 = pr["V"] / (pr["V"] + nv)
                R1 = 1 - float(d1) ** 2 / pr["V"]
                sl = pr["C"] / pr["VT"] * np.sqrt(pr["VT"])
                l3.append(f"| {WLAB[lab]}（{w}） | {N} | {w} | {d0:.3f} | {float(d1):.3f} | {float(d1) / d0:.3f} | {R0:.3f} → {R1:.3f} | {sl:.2f} |")
        WP.block(f"第二步 技术分版 {WP.ROOM_NAME[room]}：有技术分的账号的逐格人群量", [
            f"可评价的账号 = 打满 N 个半庄且前 N 个半庄都有技术分；技术分减去另一折同组（评分网络组）账号的窗口平均；C_LT = 一半的得分与另一半的技术分的协方差（对调后取平均，不重叠的半庄，无噪声）；技术分噪声比值 = 两半技术分之差的方差 ÷ σ_t²(1/n₁ + 1/n₂)。"] + lines)
        WP.block(f"第二步 技术分版 {WP.ROOM_NAME[room]}：各档合并的比值（评价用：V_T = r_T·V_全体平滑，C_LT = r_C·V_全体平滑；检验用：该档可评价账号的逐格值）", l2)
        WP.block(f"第二步 技术分版 {WP.ROOM_NAME[room]}：后验标准差缩小（公式；整窗口技术分；s² 取 IND-1 参数）", l3)
        print(room, "完成", round(time.time() - t0), "秒", flush=True)
        del rec, Wm


if __name__ == "__main__":
    main()
