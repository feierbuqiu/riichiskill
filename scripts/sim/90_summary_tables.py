"""SIM-1：从 results/sim/ 下的汇总表里抽出报告用的紧凑表，打印到屏幕（不写文件）。

用法: 90_summary_tables.py <表名> [--sd 0.02] [--use first]
表名: e1 e2 e2c e3 e4 e5 e6 e7 e7r e8 var
"""
import argparse
import pathlib

import numpy as np

from riichiskill.sim import calibrate
from tabutil import Table

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "sim"
GROUPS = [("全部", "全部"), ("打满", "全部"), ("掉段出局", "全部"), ("自愿停手", "全部"),
          ("掉段出局", "1-50"), ("掉段出局", "51-200"), ("打满", "1-50"), ("全部", "1-50")]


def sel(t, **kw):
    m = np.ones(len(t), bool)
    for k, v in kw.items():
        m &= (t[k] == v)
    return t.where(m)


def line(cells, w=9):
    return " | ".join(str(c)[:w].ljust(w) if i else str(c).ljust(14) for i, c in enumerate(cells))


def f(x, d=4):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{d}f}"


def g(x, d=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


VARIANT = "base"
TAG = ""
SDS = calibrate.RANK_SD_LEVELS


def e1(sd, use, tag=""):
    t = Table.read(RES / f"exp1_bias_{use}{tag}.csv")
    t = sel(t, sd=sd, variant=VARIANT)
    print(f"实验1 偏差(估计-真值) sd={sd} use={use}{tag}; 列: 均值raw c30 c45 c60 | 层级raw c45 | 对手项raw c45")
    for o, l in GROUPS:
        row = [f"{o}/{l}"]
        n = None
        for sc, col in (("raw", "bias_sample_mean"), ("c30", "bias_sample_mean"), ("c45", "bias_sample_mean"), ("c60", "bias_sample_mean"),
                        ("raw", "bias_hier"), ("c45", "bias_hier"), ("raw", "bias_opp_vs_level"), ("c45", "bias_opp_vs_level")):
            r = sel(t, score=sc, outcome=o, length=l)
            if len(r) == 0:
                row.append("-")
                continue
            if len(r) > 1:
                # 多个变体/世界行：按账号数加权
                w = r["n_accounts"]
                row.append(f(float((r[col] * w).sum() / w.sum())))
            else:
                row.append(f(float(r[col][0])))
            n = int(r["n_accounts"].sum())
        print(line(row + [f"n={n}"]))


def xsd(use, tag=""):
    """各档账号间标准差并排：实验 1 偏差、实验 2 覆盖率的代表性分组（score=raw 与 c45）。"""
    tb = Table.read(RES / f"exp1_bias_{use}{tag}.csv")
    tc = Table.read(RES / f"exp2_coverage_{use}{tag}.csv")
    print(f"并排 use={use}{tag}: 偏差(估计-真值)  列: 均值raw 均值c45 层级raw 层级c45 对手项raw | 覆盖 正态raw 正态c45 层级raw 层级c45 对手项raw 渐近CS raw EB-CS raw")
    for o, l in [("全部", "全部"), ("打满", "全部"), ("掉段出局", "全部"), ("自愿停手", "全部"), ("掉段出局", "1-50"), ("掉段出局", "51-200")]:
        print(f"-- {o}/{l}")
        for s_ in SDS:
            row = [f"sd{s_}"]
            n = None
            for sc, col in (("raw", "bias_sample_mean"), ("c45", "bias_sample_mean"), ("raw", "bias_hier"), ("c45", "bias_hier"), ("raw", "bias_opp_vs_level")):
                r = sel(tb, sd=s_, variant=VARIANT, score=sc, outcome=o, length=l)
                row.append(f(float(r[col][0])) if len(r) else "-")
                if len(r):
                    n = int(r["n_accounts"][0])
            for sc, col in (("raw", "cov_normal"), ("c45", "cov_normal"), ("raw", "cov_hier"), ("c45", "cov_hier"), ("raw", "cov_opp_vs_level"),
                            ("raw", "cov_asym_cs_end"), ("raw", "cov_eb_cs_end")):
                r = sel(tc, sd=s_, variant=VARIANT, score=sc, outcome=o, length=l)
                row.append(g(float(r[col][0])) if len(r) else "-")
            print(line(row + [f"n={n}"], 8))


def e2(sd, use, score, tag=""):
    t = sel(Table.read(RES / f"exp2_coverage_{use}{tag}.csv"), sd=sd, score=score, variant=VARIANT)
    print(f"实验2 覆盖率 sd={sd} use={use}{tag} score={score}; 列: 覆盖 正态 层级 对手项 渐近CS终点 EB-CS终点 | 曾不覆盖 渐近 EB | 宽度 正态 层级 渐近 EB")
    for o, l in GROUPS:
        r = sel(t, outcome=o, length=l)
        if len(r) == 0:
            continue
        w = r["n_accounts"]
        wm = lambda c: float((np.nan_to_num(r[c]) * w).sum() / w.sum())
        print(line([f"{o}/{l}", g(wm("cov_normal")), g(wm("cov_hier")), g(wm("cov_opp_vs_level")), g(wm("cov_asym_cs_end")),
                    g(wm("cov_eb_cs_end")), g(wm("ever_miss_asym_cs")), g(wm("ever_miss_eb_cs")), g(wm("width_normal")),
                    g(wm("width_hier")), g(wm("width_asym_cs")), g(wm("width_eb_cs")), f"n={int(w.sum())}"], 8))


def e3(sd):
    t = sel(Table.read(RES / "exp3_identities_null.csv"), rank_sd=sd)
    print(f"实验3a 恒等式(零假设, 停手规则) sd={sd}: 各统计量 z_pooled (均值/se); 世界z的sd")
    for lv in ("c30", "c45", "c60"):
        row = [lv]
        for st in ("S_all", "Q_all", "Sl_t1", "Sl_t2", "Sl_t3", "Ql_all", "slope", "S_full", "S_demoted", "S_voluntary"):
            r = sel(t, level=lv, statistic=st)
            if len(r):
                row.append(f"{st}:{float(r['z_pooled'][0]):+.2f}" if not st.startswith("S_") or st == "S_all" else f"{st}:{float(r['mean'][0]):+.2f}")
        print(line(row, 16))
    p = sel(Table.read(RES / "exp3_predictability_null.csv"), rank_sd=sd)
    print("实验3b 不可预测检验(零假设): level, R2_oos_mean, cluster_z_mean, cluster_z_sd, share_z>1.96")
    for i in range(len(p)):
        print(line([p["level"][i], f"{float(p['R2_oos_mean'][i]):.2e}", g(float(p["cluster_z_mean"][i]), 2), g(float(p["cluster_z_sd(expect ~1)"][i]), 2),
                    g(float(p["share_z_gt_1.96(expect<=0.025)"][i]), 3)], 12))
    m = Table.read(RES / "exp3_min_detectable_lambda.csv")
    print("实验3c 植入错误：功效>=80%的最小网格λ / 平均z=2.8处的λ(吸收的水平信号比例)")
    for s_ in SDS:
        for lv in ("c30", "c45", "c60"):
            row = [f"sd{s_} {lv}"]
            for te in ("slope", "Q_after_100", "predictability"):
                r = sel(m, rank_sd=s_, level=lv, test=te)
                if len(r):
                    row.append(f"{g(float(r['smallest_grid_lambda_with_power>=0.8'][0]),3)}/{g(float(r['lambda_at_mean_z_2.8'][0]),3)}({g(float(r['share_of_level_signal_absorbed_at_that_lambda'][0]),2)})")
            print(line(row, 22))


def e4(sd, use, n_min):
    t = Table.read(RES / f"exp4_top_inflation{TAG}.csv")
    t = sel(t, variant=VARIANT, rank_sd=sd, use=use, n_min_games=float(n_min))
    print(f"实验4 榜首虚高(真值-估计) sd={sd} use={use} n_min={n_min}; 列: raw前1% raw前10 | c45前1% c45前10 | c60前1% c60前10")
    names = []
    for e in t["estimator"]:
        if e not in names:
            names.append(e)
    for e in names:
        row = [e[:12]]
        for sc in ("raw", "c45", "c60"):
            for tg in ("前1%", "前10名"):
                r = sel(t, estimator=e, score=sc, top_group=tg)
                row.append(f(float(r["inflation(truth-estimate)"][0])) if len(r) else "-")
        print(line(row, 9))


def e5(sd):
    t = sel(Table.read(RES / "exp5_resolution.csv"), rank_sd=sd)
    print(f"实验5a 分得出高下的比例(z检验/区间不重叠/层级) sd={sd}; 列 raw c30 c45 c60 (z检验); 区间不重叠 raw c45; 层级 raw c45; 分开者中顺序正确 raw c45")
    for n in (200, 500, 1000, 2000, 5000):
        row = [f"N={n}"]
        for sc, col in (("raw", "sep_z"), ("c30", "sep_z"), ("c45", "sep_z"), ("c60", "sep_z"), ("raw", "sep_nonoverlap"), ("c45", "sep_nonoverlap"),
                        ("raw", "sep_hier"), ("c45", "sep_hier"), ("raw", "right_among_sep_z"), ("c45", "right_among_sep_z")):
            r = sel(t, score=sc, N=float(n))
            row.append(g(float(r[col][0])) if len(r) else "-")
        print(line(row, 8))
    h = sel(Table.read(RES / "exp5_games_needed.csv"), rank_sd=sd)
    print("实验5b 所需半庄数(期望z=1.96 / 功效80% / 功效95%) 列: raw c30 c45 c60")
    for gp in (0.02, 0.03, 0.05, 0.10):
        for col in ("games_needed_expected_z_1.96", "games_needed_power80", "games_needed_power95"):
            row = [f"gap{gp} {col[13:22]}"]
            for sc in ("raw", "c30", "c45", "c60"):
                r = sel(h, score=sc, gap_in_mean_rank=gp)
                row.append(f"{float(r[col][0]):.0f}" if len(r) else "-")
            print(line(row, 9))
    print("实验5c 不同账号间标准差下，N=1000 与 5000 时 raw / c45 分得出高下的比例")
    full = Table.read(RES / "exp5_resolution.csv")
    for s_ in SDS:
        row = [f"sd{s_}"]
        for n in (1000, 5000):
            for sc in ("raw", "c45"):
                r = sel(full, rank_sd=s_, score=sc, N=float(n))
                row.append(g(float(r["sep_z"][0])) if len(r) else "-")
        print(line(row, 8))


def e6(sd):
    t = sel(Table.read(RES / "exp6_reliability.csv"), rank_sd=sd)
    print(f"实验6 可靠度 sd={sd}; 列: raw分半SB raw真值 | c30真值 | c45分半SB c45真值 | c60真值 | raw理论")
    for n in (200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000):
        row = [f"N={n}"]
        for sc, col in (("raw", "rel_splithalf_SB"), ("raw", "rel_truth"), ("c30", "rel_truth"), ("c45", "rel_splithalf_SB"),
                        ("c45", "rel_truth"), ("c60", "rel_truth"), ("raw", "rel_theory")):
            r = sel(t, score=sc, N=float(n))
            row.append(g(float(r[col][0])) if len(r) else "-")
        print(line(row, 8))
    full = Table.read(RES / "exp6_reliability.csv")
    print("不同账号间标准差下的真值可靠度 (N=500/1000/2000/5000) raw | c45")
    for s_ in SDS:
        row = [f"sd{s_}"]
        for sc in ("raw", "c45"):
            for n in (500, 1000, 2000, 5000):
                r = sel(full, rank_sd=s_, score=sc, N=float(n))
                row.append(g(float(r["rel_truth"][0])) if len(r) else "-")
        print(line(row, 7))


def e7(sd=0.02):
    t = Table.read(RES / "exp7_race_grid.csv")
    print("实验7a 功效>=80%所需的最少参赛账号数(500/1000/2000/4000, 无则>4000); 列为前段场数 L=100/200/500/1000/2000 (M=L); 抽样功效")
    for s_ in SDS:
        for lv in ("c30", "c45", "c60"):
            row = [f"sd{s_} {lv}"]
            for L in (100, 200, 500, 1000, 2000):
                r = sel(t, rank_sd=s_, level=lv, L_front=float(L))
                ok = [int(n) for n, p in zip(r["n_part"], r["power_emp"]) if p >= 0.8]
                row.append("-" if len(r) == 0 else (str(min(ok)) if ok else ">4000"))
            print(line(row, 8))
    print(f"实验7b 改善(平方误差差,×1e-4)与区间(抽样2.5-97.5%), 占总误差的比例 sd={sd} c45 n=1000/4000")
    for L in (100, 200, 500, 1000, 2000):
        row = [f"L={L}"]
        for n in (1000, 4000):
            r = sel(t, rank_sd=sd, level="c45", L_front=float(L), n_part=float(n))
            row += [f"{float(r['imp_mean'][0])*1e4:.2f}[{float(r['imp_lo95_draws'][0])*1e4:.2f},{float(r['imp_hi95_draws'][0])*1e4:.2f}]",
                    g(float(r["rel_total"][0]), 3), g(float(r["power_emp"][0]), 2)]
        print(line(row, 17))
    print("实验7c 前段场数500、参赛1000、各档: 改善x1e-4 / 相对误差 / 功效 (各 sd 的 c30 c45 c60)")
    for s_ in SDS:
        row = [f"sd{s_}"]
        for lv in ("c30", "c45", "c60"):
            r = sel(t, rank_sd=s_, level=lv, L_front=500.0, n_part=1000.0)
            row.append("-" if len(r) == 0 else f"{float(r['imp_mean'][0])*1e4:.2f}/{float(r['rel_total'][0]):.3f}/{float(r['power_emp'][0]):.2f}")
        print(line(row, 17))


def e7r():
    t = Table.read(RES / "exp7_realistic.csv")
    cols = ["share_no_front", "share_no_later", "share_no_later_given_front", "mean_front_games", "corr_absent_true_luck",
            "corr_absent_y_minus_e", "absent_share_worst_luck_quartile", "absent_share_best_luck_quartile", "improvement", "improvement_z"]
    print("实验7d 规则世界里的参赛人群: " + " ".join(c[:14] for c in cols))
    for i in range(len(t)):
        print(line([f"sd{t['rank_sd'][i]} n{int(t['participants_nominal'][i])}"] + [g(float(t[c][i]), 3) if abs(float(t[c][i])) < 1 else f"{float(t[c][i]):.0f}" for c in cols], 8))


def e8(sd, use):
    t = sel(Table.read(RES / f"exp8_survivor_inflation{TAG}.csv"), variant=VARIANT, rank_sd=sd, use=use)
    print(f"实验8 幸存者榜单 sd={sd} use={use}: 门槛 | 占账号比例 | 平均虚高(真值-估计) raw均值 c45均值 层级raw 层级c45 含对手raw")
    for n in (1, 10, 30, 50, 100, 200, 500, 1000, 2000, 3000, 5000):
        row = [f"n>={n}"]
        sh = None
        for sc, est in (("raw", "样本均值"), ("c45", "样本均值"), ("raw", "层级后验均值"), ("c45", "层级后验均值"), ("raw", "含对手项水平")):
            r = sel(t, score=sc, estimator=est, n_min_games=float(n))
            if len(r):
                sh = float(r["share_of_all_accounts"][0])
                row.append(f(float(r["mean_inflation(truth-estimate)"][0])))
            else:
                row.append("-")
        row.insert(1, g(sh, 3) if sh is not None else "-")
        print(line(row, 8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what")
    ap.add_argument("--sd", type=float, default=calibrate.DEFAULT_RANK_SD)
    ap.add_argument("--use", default="first")
    ap.add_argument("--tag", default="")
    ap.add_argument("--score", default="raw")
    ap.add_argument("--variant", default="base")
    ap.add_argument("--nmin", type=int, default=500)
    a = ap.parse_args()
    global VARIANT, TAG
    VARIANT = a.variant
    TAG = a.tag
    if a.what == "xsd":
        xsd(a.use, a.tag)
    elif a.what == "e1":
        e1(a.sd, a.use, a.tag)
    elif a.what == "e2":
        e2(a.sd, a.use, a.score, a.tag)
    elif a.what == "e3":
        e3(a.sd)
    elif a.what == "e4":
        e4(a.sd, a.use, a.nmin)
    elif a.what == "e5":
        e5(a.sd)
    elif a.what == "e6":
        e6(a.sd)
    elif a.what == "e7":
        e7(a.sd)
    elif a.what == "e7r":
        e7r()
    elif a.what == "e8":
        e8(a.sd, a.use)


if __name__ == "__main__":
    main()
