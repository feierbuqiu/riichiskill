"""MS-4 第三步：账号层。只用账号编号，不碰 accounts.parquet；个别账号的数只在本进程内存里，写出的表每格附账号数，不足 20 个账号的格不输出。

用法（run.sh 50_account.py ...）：--tag A1 [--suffix A1] [--nboot 1000]
数据：corrections/<标签>_throne_<年>.parquet（2019–2024）⊕ 目录库 seats 表（game_id, seat → account_id, date, game_no, final_pts）。

输出（results/ms4/）：
  account_splithalf_<后缀>.csv   一、折半检验：王座之间至少 400 / 1,000 / 2,000 个半庄的账号（账号按时间排，单数场一半、双数场一半）。
                                  得分三种：平均顺位、王座之间规则得分（雀圣二）只修正名次部分、雀圣二名次部分加素点部分（有素点列时）。
                                  每行：两半原始相关、两半修正后相关、一半预测另一半的原始成绩（用原始 / 用修正后）、修正项两半相关与账号间超出抽样噪声的标准差；区间是账号自助法（1000 次，种子 5）。
  account_varratio_<后缀>.csv    一（续）、逐账号方差比（VAL-3a C6）：至少 500 / 1,000 / 2,000 / 4,000 个半庄的账号，按半庄数加权，账号重抽样区间与账号间 5%、95% 分位。
  account_spread_<后缀>.csv      二、真实差距方差 ÷ 单局方差 ρ（原始与修正后各一个数，账号重抽样区间）与 500 / 1,000 / 2,000 个半庄的可靠度 nρ/(1+nρ)；账号集合：至少 500（另给 1,000、2,000）个半庄。
  account_predict_<后缀>.csv     三、修正项能否被赛前信息预测：账号此前的平均得分对本期修正项之和的 z。
  account_counts_<后缀>.csv      各门槛的账号数、座位记录数，参照数对照（1,726 / 555 / 182 个账号；500 个半庄 1,354 个账号、ρ 5.91e-4、单局标准差 154.0）。
"""
import argparse
import csv

import numpy as np
import polars as pl

from riichiskill.ms.luck import accounts as AC
from riichiskill.ms.luck import common as C


def write(path, hdr, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    suf = a.suffix or a.tag
    log = lambda m: C.note(m, progress=False)  # noqa: E731
    df = AC.add_scores(AC.load_rows(a.tag))
    has_pts = "luck_pts" in df.columns
    if has_pts:
        df = df.with_columns((pl.col("luck_t1r") + pl.col("luck_pts")).alias("luck_t1"))
    log(f"50_account {a.tag}: {df.height} 个座位记录，{df['account_id'].n_unique()} 个账号（王座之间 2019–2024，保留的对局）")
    out = C.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    nb = a.nboot

    # ---- 账号数与参照数
    per = df.group_by("account_id").agg(pl.len().alias("n"))
    cnt_rows = []
    for lo, ref in ((400, 1726), (500, 1354), (1000, 555), (2000, 182)):
        n = int((per["n"] >= lo).sum())
        cnt_rows.append([f"至少 {lo} 个半庄的账号数", n, ref])
    t1 = df["t1_raw"].to_numpy()
    cnt_rows.append(["王座之间规则得分（雀圣二）单局标准差（全部座位记录）", float(t1.std()), 154.0])
    cnt_rows.append(["王座之间规则得分（雀圣二）全体均值（全部座位记录）", float(t1.mean()), -10.8])
    cnt_rows.append(["座位记录数（保留的对局，有账号编号）", df.height, ""])
    cnt_rows.append(["账号数（至少 1 个半庄）", int(per.height), ""])
    write(out / f"account_counts_{suf}.csv", ["量", "本任务（保留的对局）", "任务单参照数"], cnt_rows)

    # ---- 一、折半
    specs = [("平均顺位", "mr_raw", "mr_cor", "luck_mr"), ("王座之间规则得分（雀圣二）只修正名次部分", "t1_raw", "t1_cor1", "luck_t1r")]
    if has_pts:
        specs.append(("王座之间规则得分（雀圣二）名次部分加素点部分", "t1_raw", "t1_cor2", "luck_t1"))
    specs.append(("魂天规则", "t2_raw", "t2_cor", "luck_t2"))
    rows = []
    def tri(n):
        return [n, n + " 区间下", n + " 区间上"]
    hdr = (["得分", "门槛（至少多少个半庄）", "账号数", "账号半庄数中位数"] + tri("两半原始相关") + tri("两半修正后相关") + tri("两半相关：修正后减原始")
           + tri("一半的原始预测另一半的原始") + tri("一半的修正后预测另一半的原始") + tri("预测另一半的原始：修正后减原始")
           + tri("修正项两半相关") + tri("账号间修正项均值超出抽样噪声的标准差"))
    c6 = []
    for name, raw, cor, luck in specs:
        for r in AC.split_half(df, raw, cor, luck, nboot=nb):
            if "raw_corr" not in r:
                continue
            # VAL-3a 的 C6：至少 1000 个半庄时修正项两半相关的 95% 区间不含 0 → 报警；修正后预测另一半原始成绩的相关低于原始预测 → 报警
            c6.append([name, r["lo"], "修正项两半相关的 95% 区间含 0（只在至少 1000 个半庄时判定）", f"{r['luck_corr']:+.3f} [{r['luck_corr_lo']:+.3f}, {r['luck_corr_hi']:+.3f}]",
                       ("报警" if (r["lo"] == 1000 and (r["luck_corr_lo"] > 0 or r["luck_corr_hi"] < 0)) else ("通过" if r["lo"] == 1000 else "仅供参考"))])
            c6.append([name, r["lo"], "修正后预测另一半原始成绩的相关不低于原始预测", f"{r['pred_cor']:.3f} 对 {r['pred_raw']:.3f}", "报警" if r["pred_cor"] < r["pred_raw"] else "通过"])
            rows.append([name, r["lo"], r["n_acc"], r["median_games"], r["raw_corr"], r["raw_corr_lo"], r["raw_corr_hi"], r["cor_corr"], r["cor_corr_lo"], r["cor_corr_hi"],
                         r["cor_corr_diff"], r["cor_corr_diff_lo"], r["cor_corr_diff_hi"], r["pred_raw"], r["pred_raw_lo"], r["pred_raw_hi"], r["pred_cor"], r["pred_cor_lo"],
                         r["pred_cor_hi"], r["pred_diff"], r["pred_diff_lo"], r["pred_diff_hi"], r["luck_corr"], r["luck_corr_lo"], r["luck_corr_hi"], r["luck_excess_sd"],
                         r["luck_excess_sd_lo"], r["luck_excess_sd_hi"]])
            log(f"  折半 {name} ≥{r['lo']}（{r['n_acc']} 个账号）：两半相关 原始 {r['raw_corr']:.3f} → 修正后 {r['cor_corr']:.3f}；预测另一半原始：原始 {r['pred_raw']:.3f}，修正后 "
                f"{r['pred_cor']:.3f}（差 {r['pred_diff']:+.3f}）；修正项两半相关 {r['luck_corr']:+.3f}")
    write(out / f"account_splithalf_{suf}.csv", hdr, rows)
    write(out / f"account_c6_{suf}.csv", ["得分", "门槛（至少多少个半庄）", "判定项", "值", "状态"], c6)
    log(f"  C6：{sum(1 for r in c6 if r[4] == '报警')} 项报警（共 {sum(1 for r in c6 if r[4] != '仅供参考')} 项判定）")

    # ---- 一（续）、逐账号方差比（VAL-3a C6：逐账号算修正后方差 ÷ 原始方差，按半庄数加权）
    rows = []
    for name, raw, cor, _ in specs:
        for lo in (500, 1000, 2000, 4000):
            r = AC.per_account_ratio(df, raw, cor, lo, nboot=nb)
            if "mean" not in r:
                continue
            rows.append([name, lo, r["n_acc"], r["mean"], r["lo"], r["hi"], r["q05"], r["q95"]])
            log(f"  逐账号方差比 {name} ≥{lo}（{r['n_acc']} 个账号）：{r['mean']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]，账号间 5%–95% 分位 {r['q05']:.3f}–{r['q95']:.3f}")
    write(out / f"account_varratio_{suf}.csv", ["得分", "门槛（至少多少个半庄）", "账号数", "逐账号方差比（按半庄数加权）", "区间下", "区间上", "账号间 5% 分位", "账号间 95% 分位"], rows)

    # ---- 二、真实差距方差 ÷ 单局方差
    cols = [("王座之间规则得分（雀圣二）", ["t1_raw", "t1_cor1"] + (["t1_cor2"] if has_pts else [])), ("平均顺位", ["mr_raw", "mr_cor"]), ("魂天规则", ["t2_raw", "t2_cor"])]
    lab = {"t1_raw": "原始", "t1_cor1": "只修正名次部分", "t1_cor2": "名次部分加素点部分", "mr_raw": "原始", "mr_cor": "修正后", "t2_raw": "原始", "t2_cor": "修正后"}
    rows = []
    hdr = (["得分", "版本", "门槛（至少多少个半庄）", "账号数", "账号平均半庄数"] + tri("真实差距方差÷单局方差 ρ")
           + ["单局标准差（这些账号全部座位）", "单局方差（账号平均）", "账号均值的方差", "抽样噪声方差"]
           + tri("可靠度 500 个半庄") + tri("可靠度 1,000 个半庄") + tri("可靠度 2,000 个半庄"))
    for lo in (500, 1000, 2000):
        for name, cs in cols:
            for r in AC.spread_ratio(df, cs, lo=lo, nboot=nb):
                if "rho" not in r:
                    continue
                rows.append([name, lab[r["col"]], lo, r["n_acc"], r["mean_games"], r["rho"], r["rho_lo"], r["rho_hi"], r["single_sd"], r["mean_within_var"], r["var_means"], r["noise_var"],
                             r["rel_500"], r["rel_500_lo"], r["rel_500_hi"], r["rel_1000"], r["rel_1000_lo"], r["rel_1000_hi"], r["rel_2000"], r["rel_2000_lo"], r["rel_2000_hi"]])
                log(f"  真实差距 {name} {lab[r['col']]} ≥{lo}（{r['n_acc']} 个账号）：ρ = {r['rho']:.3e} [{r['rho_lo']:.3e}, {r['rho_hi']:.3e}]，单局标准差 {r['single_sd']:.4g}，"
                    f"可靠度 500/1000/2000 = {r['rel_500']:.3f}/{r['rel_1000']:.3f}/{r['rel_2000']:.3f}")
    write(out / f"account_spread_{suf}.csv", hdr, rows)

    # ---- 三、修正项能否被赛前信息预测
    settings = [("本期 2023–2024，此前 2019–2022（此前至少 300、本期至少 100 个半庄）", (2023, 2024), (2019, 2020, 2021, 2022), 300, 100),
                ("本期 2022–2024，此前 2019–2021（此前至少 200、本期至少 100 个半庄）", (2022, 2023, 2024), (2019, 2020, 2021), 200, 100)]
    pspecs = [("平均顺位（此前的平均顺位 → 本期名次修正项之和）", "mr_raw", "luck_mr"), ("雀圣二（此前的平均得分 → 本期名次修正项之和）", "t1_raw", "luck_t1r")]
    if has_pts:
        pspecs.append(("雀圣二（此前的平均得分 → 本期名次修正项加素点修正项之和）", "t1_raw", "luck_t1"))
        pspecs.append(("素点修正项（此前的平均得分 → 本期素点修正项之和，千点）", "t1_raw", "luck_pts"))
    rows = []
    for sname, cur, pri, mp, mc in settings:
        for pname, pcol, lcol in pspecs:
            r = AC.predictability(df, cur, pri, pcol, lcol, min_prior=mp, min_cur=mc, nboot=nb)
            if "z" not in r:
                continue
            rows.append([sname, pname, r["n_acc"], r["mean_games"], r["prior_sd"], r["z"], r["z_lo"], r["z_hi"], r["slope"]])
            log(f"  可预测性 {sname} {pname}：{r['n_acc']} 个账号，z = {r['z']:+.2f} [{r['z_lo']:+.2f}, {r['z_hi']:+.2f}]，斜率 {r['slope']:+.4g}")
    write(out / f"account_predict_{suf}.csv", ["时段与门槛", "量", "账号数", "本期账号平均半庄数", "此前平均得分的标准差（账号间）", "z", "区间下", "区间上", "斜率（每单位此前得分的每局修正项）"], rows)
    C.note(f"50_account {a.tag}: 完成，表在 {out}（account_*_{suf}.csv）", progress=False)


if __name__ == "__main__":
    main()
