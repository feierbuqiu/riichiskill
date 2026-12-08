# -*- coding: utf-8 -*-
"""IND-FINAL 交回：论文里每一个玉之间数字的旧值与新值并排 → results/ind_final/old_vs_new.csv（另有 old_vs_new_extra.csv：论文没写、但管线内部变了的量）。

三列数：
  paper_value         论文在这次重跑之前写的值（表 14、V、三档 s² 是总控 12-07 的“换算版”：results/ms_final/step5_jade_final_main.csv、jade_s2.csv；
                      表 13、表 11、§7.6、§7.7 的玉之间行论文自己写明是“截断成绩、重建之前算的”：= 旧管线的输出；§7.12 = results/final_report/audit_1207_lag.txt；决策分折合局数由换算版表 14 算出）；
                      论文没写、管线内部变了的量（old_vs_new_extra.csv）这一列为空；
  old_pipeline_value  IND-FINAL 之前的管线本身的输出（截断成绩口径，备份在 results/ind_backup_trunc/ 与 backup_pre_final_*/）；论文值本来就是旧管线输出的行，两列相同；
  new_value           IND-FINAL 重跑的输出（终局成绩口径，全部在新表上重新估计，没有换算）。
用法：python final_95_old_vs_new.py   （在 run_jade_final_rebuild.sh、jade_clean_oot_exam.py、audit_1207_lag.py、record_average_check.py、final_96_lag_decomp.py 都跑完之后）
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[3]
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
OLDR = PROJ / "results" / "ind_backup_trunc" / "results"
OUT = PROJ / "results" / "ind_final"
NEWR = PROJ / "results"

rows: list[dict] = []
extra: list[dict] = []


def add(rid, where, quantity, paper, old, new, note="", src="", sink=None):
    d = dict(id=rid, paper_location=where, quantity=quantity, paper_value=paper, old_pipeline_value=old, new_value=new, new_minus_paper="", new_minus_old_pipeline="", new_source=src, note=note)
    for key, ref in (("new_minus_paper", paper), ("new_minus_old_pipeline", old)):
        try:
            if ref not in ("", None) and new not in ("", None):
                d[key] = round(float(new) - float(ref), 6)
        except (TypeError, ValueError):
            pass
    (rows if sink is None else sink).append(d)


def add_same(rid, where, quantity, old, new, note="", src="", sink=None):
    """论文值本来就是旧管线的输出：两列相同。"""
    add(rid, where, quantity, old, old, new, note=note, src=src, sink=sink)


def add_x(rid, where, quantity, old, new, note="", src=""):
    """论文没写、管线内部变了的量：只有旧管线值与新值，写进 old_vs_new_extra.csv。"""
    add(rid, where, quantity, "", old, new, note=note, src=src, sink=extra)


def csv_rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x, nd=4):
    if x in ("", None):
        return ""
    try:
        return round(float(x), nd)
    except ValueError:
        return x


def ci(s: str):
    m = re.match(r"\[\s*([+-]?[\d.]+),\s*([+-]?[\d.]+)\s*\]", str(s))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


# ----------------------------------------------------------------------------------------------------------------------
# 1. 表 14 与 V：step5_jade_complete_main.csv（v7_70）在 N_complete = 1000
# ----------------------------------------------------------------------------------------------------------------------
def step5(path: Path) -> dict:
    out = {}
    for r in csv_rows(path):
        if r["N_complete"] in ("1000", "1000.0"):
            out[r["info"].split(".")[0].strip()] = r
    return out


S_PAPER = step5(PROJ / "results" / "ms_final" / "step5_jade_final_main.csv")
S_TRUNC = step5(OLDR / "ind4" / "step5_jade_complete_main.csv")
S_NEW = step5(NEWR / "ind4" / "step5_jade_complete_main.csv")
SRC14 = "results/ind4/step5_jade_complete_main.csv（v7_70；N_complete = 1000，抽样 130 个）"
T14 = (("1", "Raw record"), ("2a", "Corrected, old-format logs"), ("2b", "Corrected, complete information"), ("3b", "Corrected (complete) + decision score"), ("4b", "Corrected (complete) + composite S"))
for k, lab in T14:
    for col, nm, nd in (("R", "Reliability R", 4), ("avg_conf", "Average pairwise confidence", 4), ("share95", "Pairs >= 95% confident", 4), ("post_sd", "Posterior SD (rank points per game)", 3)):
        add(f"T14.{k}.{col}", "Table 14, Jade", f"{lab}: {nm}", fnum(S_PAPER[k][col], nd), fnum(S_TRUNC[k][col], nd), fnum(S_NEW[k][col], nd), src=SRC14)
for col, nm in (("V_smooth", "V (population variance of levels) at 1,000 complete half-games, smoothed"), ("V_lo", "V, 95% interval lower"), ("V_hi", "V, 95% interval upper")):
    add(f"V.{col}", "Table 14 / Section 7.8 (V at 1,000 complete half-games)", nm, fnum(S_PAPER["1"][col]), fnum(S_TRUNC["1"][col]), fnum(S_NEW["1"][col]), src=SRC14)

add("V.ratio_final_over_trunc", "Section 5 ('the variance of true levels is 1.101 times larger on the final-score scale (1.047 to 1.171)')", "V at 1,000 complete half-games, final-score scale over truncated-score scale",
    1.101, "", round(float(S_NEW["1"]["V_smooth"]) / float(S_TRUNC["1"]["V_smooth"]), 4),
    note="新值 = 新旧两次人群表各自重估的平滑 V 之比（没有换算系数）；论文的 1.101 [1.047, 1.171] 是分半协方差的实测换算系数", src=SRC14)

# 决策分折合的完整信息修正后半庄数：s2_full × (1/sd_3b² − 1/sd_2b²)
def equiv(S):
    s2f = float(S["2b"]["s2"])
    d = 1.0 / float(S["3b"]["post_sd"]) ** 2 - 1.0 / float(S["2b"]["post_sd"]) ** 2
    return s2f * d, d * float(S["2b"]["V_smooth"])


e_p, pp_p = equiv(S_PAPER)
e_t, pp_t = equiv(S_TRUNC)
e_n, pp_n = equiv(S_NEW)
add("EQ.games", "Section 7.8 ('about 1,180 complete-information corrected games')", "Decision score at 1,000 complete games, in complete-information corrected games = s2_full x (1/sd_3b^2 - 1/sd_2b^2)", round(e_p, 1), round(e_t, 1), round(e_n, 1),
    note="论文写“about 1,180”；换算版表 14 按这个公式得 1,185", src=SRC14)
add("EQ.prior_precisions", "Section 7.8 ('about three prior precisions in the Jade Room')", "Same extra precision in units of the prior precision 1/V", round(pp_p, 3), round(pp_t, 3), round(pp_n, 3), src=SRC14)

# ----------------------------------------------------------------------------------------------------------------------
# 2. 三档 s²
# ----------------------------------------------------------------------------------------------------------------------
ms = csv_rows(PROJ / "results" / "ms_final" / "jade_s2.csv")
ms_final = next(r for r in ms if r["set"].startswith("reconstructed final score"))
ms_comp = next(r for r in ms if r["set"].startswith("complete-log games"))
S2N = json.loads((RUNS / "ind1" / "s2_jade_final.json").read_text(encoding="utf-8"))
SRC_S2 = "runs/ind1/s2_jade_final.json（final_20_s2.py；同一估计量，见 results/ind_final/s2_jade_check_vs_ms_final.csv）"
paper_raw, paper_old, paper_full = float(ms_final["within_raw_true_acc100"]), float(ms_final["within_cor_blocks"]), float(ms_comp["within_true_final_minus_LA"])
tr_raw, tr_old, tr_full = 16837.0, 10536.0, 7458.0                                    # 旧管线写死的截断口径常数（w_paths.S2_JADE）
add("S2.raw", "Section 5 (within-account variances): Jade raw", "s^2 raw (true final score): within-account variance of yhat + mean vf", round(paper_raw, 2), tr_raw, round(S2N["raw"], 2), src=SRC_S2)
add("S2.raw.yhat", "Section 5: 'reconstructed final score 17,256'", "  of which within-account variance of yhat (accounts >= 100 games)", round(float(ms_final["within_raw_acc100"]), 2), "", round(S2N["raw_detail"]["within_yhat"], 2), src=SRC_S2)
add("S2.raw.vf", "Section 5: '+103 left in the last hand'", "  of which mean residual variance vf (accounts >= 100 games)", round(float(ms_final["mean_resid_var_acc100"]), 2), "", round(S2N["raw_detail"]["mean_vf_acc100"], 2), src=SRC_S2)
add("S2.old", "Section 5: Jade corrected from old-format logs", "s^2 corrected (old-format) = block estimator of yhat - L_final", round(paper_old, 2), tr_old, round(S2N["old"]["all"], 2), src=SRC_S2)
add("S2.full", "Section 5: Jade corrected with complete information", "s^2 corrected (complete information) = fin - LA on complete-log games", round(paper_full, 2), tr_full, round(S2N["full"], 2), src=SRC_S2)
add("S2.ratio_raw_old", "Section 7.9 ('divided by 1.68 with old-format logs')", "raw / old-format", round(paper_raw / paper_old, 3), round(tr_raw / tr_old, 3), round(S2N["raw"] / S2N["old"]["all"], 3), src=SRC_S2)
add("S2.ratio_raw_full", "Section 7.9 ('by 1.86 with complete logs')", "raw / complete", round(paper_raw / paper_full, 3), round(tr_raw / tr_full, 3), round(S2N["raw"] / S2N["full"], 3), src=SRC_S2)
cl = S2N.get("complete_log_games", {})
if cl:
    add("S2.complete_raw", "Section 5 ('on the same games the raw final score has within-account variance 17,372')", "raw (true final score) within-account variance on the complete-log games", round(float(ms_comp["within_true_final"]), 2), "", round(cl["within_true_final"], 2), src=SRC_S2)
    add("S2.ratio_full_over_raw", "Section 5 / Table 8-type row ('ratio of 0.537')", "complete-information corrected / raw, same complete-log games", round(paper_full / float(ms_comp["within_true_final"]), 4), "", round(S2N["full"] / cl["within_true_final"], 4), src=SRC_S2)
    add("S2.ratio_old_over_raw", "Section 5 ('a ratio of 0.606')", "old-format corrected / raw, same complete-log games", round(float(ms_comp["within_recon_final_minus_L_final"]) / float(ms_comp["within_true_final"]), 4), "",
        round(cl["within_recon_final_minus_L_final"] / cl["within_true_final"], 4), src=SRC_S2)
    add("S2.complete_old", "Section 7.9 ('10,526 against 9,334')", "old-format correction (yhat - L_final) on the complete-log games", round(float(ms_comp["within_recon_final_minus_L_final"]), 2), "", round(cl["within_recon_final_minus_L_final"], 2),
        note="同一批新格式对局（A 通道，fin 与 LA 都有）", src=SRC_S2)
    add("S2.complete_ratio", "Section 7.9 ('1.13 times')", "old-format / complete on the same games", round(float(ms_comp["within_recon_final_minus_L_final"]) / paper_full, 3), "", round(cl["within_recon_final_minus_L_final"] / S2N["full"], 3), src=SRC_S2)
    add("S2.complete_seats", "Section 5 ('41,497 complete-log Jade games (139,685 seats of 8,014 accounts)')", "complete-log seats", int(ms_comp["seats"]), "", cl["seats"], note="新表截到 2024-08-19、去掉无重建值的行后的座位数", src=SRC_S2)
    add("S2.complete_accounts", "Section 5", "complete-log accounts", int(ms_comp["accounts"]), "", cl["accounts"], src=SRC_S2)

# ----------------------------------------------------------------------------------------------------------------------
# 2b. 表 15（固定同一批人时达到平均把握 c 所需的半庄数）：N = ceil(s² · tan²((c − 1/2)π) / V)（scripts/closeout/fixed_population_table.py 同一公式）
#     论文列：论文表 15 印的数；旧管线列：旧 V（23.299）与旧三档 s²（16,837 / 10,536 / 7,458）；新值：新 V 与新三档 s²
# ----------------------------------------------------------------------------------------------------------------------
import math  # noqa: E402

CONF = (0.80, 0.85, 0.90, 0.95)
T15_PAPER = {"raw": (1282, 2607, 6410, 26977), "old": (764, 1554, 3820, 16076), "full": (690, 1402, 3447, 14505)}
T15_LAB = {"raw": "Jade raw", "old": "Jade corrected (old-format logs)", "full": "Jade corrected (complete logs)"}


def need(s2, V, c):
    return math.ceil(s2 * math.tan((c - 0.5) * math.pi) ** 2 / V - 1e-9)


V_pap, V_trc, V_new = 25.6526, float(S_TRUNC["1"]["V_smooth"]), float(S_NEW["1"]["V_smooth"])
S2_PAP = dict(raw=17359.5, old=10345.0, full=9333.7)                                   # fixed_population_table.py 里写的值（论文表 15 用）
S2_TRC = dict(raw=tr_raw, old=tr_old, full=tr_full)
S2_NEW = dict(raw=round(S2N["raw"], 1), old=round(S2N["old"]["all"], 1), full=round(S2N["full"], 1))
for key in ("raw", "old", "full"):
    chk = tuple(need(S2_PAP[key], V_pap, c) for c in CONF)
    if chk != T15_PAPER[key]:
        print(f"注意：论文表 15 的 {key} 列 {T15_PAPER[key]} 与同一公式的复算 {chk} 不一致")
    for i, c in enumerate(CONF):
        add(f"T15.{key}.{int(c * 100)}", "Table 15 (Jade columns): games per player needed in a fixed population", f"{T15_LAB[key]}: half-games for average pairwise confidence {int(c * 100)}%",
            T15_PAPER[key][i], need(S2_TRC[key], V_trc, c), need(S2_NEW[key], V_new, c), note=f"V = {V_new} 与 s² = {S2_NEW[key]}（新）；旧管线 V = {V_trc}、s² = {S2_TRC[key]}", src="公式见 scripts/closeout/fixed_population_table.py；输入来自上面的 V 与三档 s²")

# ----------------------------------------------------------------------------------------------------------------------
# 3. 跨期内部复考（jade_clean_oot_exam.py）：§7.6、表 13、§7.7、表 11
# ----------------------------------------------------------------------------------------------------------------------
def oot(base: Path) -> tuple[list, list, list, dict]:
    race = csv_rows(base / "jade_clean_oot_race.csv")
    pair = csv_rows(base / "jade_clean_oot_pair.csv")
    cal = csv_rows(base / "jade_clean_oot_calib.csv")
    summ = json.loads((base / "jade_clean_oot_summary.json").read_text(encoding="utf-8"))
    return race, pair, cal, summ


O_OLD = oot(OLDR / "sealed_ms")
O_NEW = oot(NEWR / "sealed_ms")
SRC_OOT = "results/sealed_ms/jade_clean_oot_{race,pair,calib}.csv、jade_clean_oot_summary.json（scripts/checks/jade_clean_oot_exam.py）"


def pick(rs, **kw):
    for r in rs:
        if all(str(r.get(k)) == str(v) for k, v in kw.items()):
            return r
    raise KeyError(kw)


for tgt, tag, lab in (("corrected_referee", "corr", "corrected results as target"), ("uncorrected_real", "raw", "raw (true final score) results as target")):
    po = pick(O_OLD[1], horizon="any_K20p", target=tgt, bin="pred_ge_0.70")
    pn = pick(O_NEW[1], horizon="any_K20p", target=tgt, bin="pred_ge_0.70")
    where = "Section 7.6 (Jade development re-examination, pairs with predicted confidence >= 0.70)"
    add_same(f"P76.{tag}.pred", where, f"Predicted probability, {lab}", fnum(po["pred_prob"]), fnum(pn["pred_prob"]), src=SRC_OOT)
    add_same(f"P76.{tag}.obs", where, f"Observed share of correct orderings, {lab}", fnum(po["actual_win"]), fnum(pn["actual_win"]), src=SRC_OOT)
    add_same(f"P76.{tag}.z", where, f"z of observed minus predicted (jackknife), {lab}", fnum(po["z"], 2), fnum(pn["z"], 2), src=SRC_OOT)
    add_same(f"P76.{tag}.pairs", where, f"Number of pairs, {lab}", po["n_pairs"], pn["n_pairs"], note="成对抽样随账号表变，对数不同", src=SRC_OOT)
try:
    pn = pick(O_NEW[1], horizon="any_K20p", target="reconstructed_yhat", bin="pred_ge_0.70")
    add_x("P76.yhat.ref", "(not in paper) 对照：把 yhat 平均本身当目标，噪声方差用 yhat 的账号内方差", "Predicted / observed / z of pairs >= 0.70, target = yhat mean", "",
          f"{pn['pred_prob']} / {pn['actual_win']} / z {pn['z']}", note="旧管线没有这个目标", src=SRC_OOT)
except KeyError:
    pass

r_old = pick(O_OLD[0], K_min=20, stratum="all", target="uncorrected_real")
r_new = pick(O_NEW[0], K_min=20, stratum="all", target="uncorrected_real")
w13 = "Table 13, Jade Jan-Aug 2024 raw target (development)"
add_same("T13.n_acc", w13, "Accounts", int(r_old["n_acc"]), int(r_new["n_acc"]), src=SRC_OOT)
add_same("T13.test_games", w13, "Test games (weights)", int(r_old["total_test_games"]), int(r_new["total_test_games"]), src=SRC_OOT)
for col, nm in (("wmse_raw_eb", "Raw posterior"), ("wmse_p1_cor", "Corrected record (part 1)"), ("wmse_p2_tech", "+ decision score"), ("wmse_p3_next", "Next level (part 3)")):
    add_same(f"T13.{col}", w13, f"Weighted MSE: {nm}", fnum(r_old[col], 2), fnum(r_new[col], 2), note="新值 = 对 yhat 的加权均方误差 + Σ 账号 vf̄ ÷ Σ 局数（真实终局成绩的残余，各预测者同加）；绝对水平随结果量变（终局成绩方差更大），比较看差值", src=SRC_OOT)
for col, nm in (("p1_vs_raweb", "Part 1 over raw posterior"), ("p3_vs_p1", "Part 3 over part 1")):
    lo_o, hi_o = ci(r_old["ci_" + col])
    lo_n, hi_n = ci(r_new["ci_" + col])
    add_same(f"T13.diff_{col}.est", w13, f"{nm}: improvement (baseline MSE minus method MSE)", fnum(r_old["diff_" + col], 2), fnum(r_new["diff_" + col], 2), src=SRC_OOT)
    add_same(f"T13.diff_{col}.lo", w13, f"{nm}: 95% interval lower", lo_o, lo_n, src=SRC_OOT)
    add_same(f"T13.diff_{col}.hi", w13, f"{nm}: 95% interval upper", hi_o, hi_n, src=SRC_OOT)
for col, nm in (("wcorr_raw_eb", "raw"), ("wcorr_p1_cor", "corrected record"), ("wcorr_p3_next", "full product")):
    add_same(f"S77.{col}", "Section 7.7 (weighted correlation with future results)", f"Weighted correlation, {nm}", fnum(r_old[col]), fnum(r_new[col]), note="新值的分母含真实终局成绩的残余方差", src=SRC_OOT)
add_x("S77.wcorr_p2_tech", "(Section 7.7 neighbour) + decision score", "Weighted correlation, + decision score", fnum(r_old["wcorr_p2_tech"]), fnum(r_new["wcorr_p2_tech"]), src=SRC_OOT)
u_old, u_new = O_OLD[3]["unpred"], O_NEW[3]["unpred"]
add_same("T11.seats", "Table 11, Jade Jan-Aug 2024 (development re-examination)", "Seats", u_old["n_seats"], u_new["n_seats"], src=SRC_OOT)
add_same("T11.r2", "Table 11", "Out-of-sample R^2", u_old["r2_oos"], u_new["r2_oos"], src=SRC_OOT)
add_same("T11.z", "Table 11", "Account-clustered z", u_old["cluster_z"], u_new["cluster_z"], src=SRC_OOT)
add_x("T11.n_acc", "Table 11 (neighbour)", "Accounts in the unpredictability test", u_old["n_acc"], u_new["n_acc"], src=SRC_OOT)
add("VR.clean24", "Table 8-type row: 'Jade, truncated / final score ... (1 Jan-19 Aug 2024)' variance ratio",
    "Var(corrected) / Var(raw) over 1 Jan-19 Aug 2024 test seats (raw = true final score: yhat variance + mean residual)", 0.5923, O_OLD[3].get("vr_clean24"), O_NEW[3].get("vr_clean24"),
    note="论文 0.5923 ± 0.0005 是 MS-FINAL 在全表上算的终局成绩口径；旧管线值 0.6224 是截断成绩口径；新值在 IND-FINAL 的表上（去掉 2,509 个无重建值的座位行）", src=SRC_OOT)
add_x("VR.clean24_vs_yhat", "(not in paper)", "Same ratio with the reconstructed score's own variance as denominator", "", O_NEW[3].get("vr_clean24_vs_yhat"), note="旧管线没有这个口径", src=SRC_OOT)

# 校准行（覆盖、斜率）：论文没写，但管线的覆盖、斜率变了
for hz in ("any_K20p", "fixed_K25", "fixed_K100"):
    for tgt in ("corrected_referee", "uncorrected_real"):
        for md in ("part1_cor", "part2_S", "part3_next"):
            try:
                co, cn = pick(O_OLD[2], horizon=hz, target=tgt, model=md), pick(O_NEW[2], horizon=hz, target=tgt, model=md)
            except KeyError:
                continue
            add_x(f"CAL.{hz}.{tgt}.{md}", "(not in paper) coverage / slope", f"{hz}, {tgt}, {md}: cov80 / cov95 / slope",
                  f"{co['cov80']} / {co['cov95']} / {co['slope']} {co['slope_ci']}", f"{cn['cov80']} / {cn['cov95']} / {cn['slope']} {cn['slope_ci']}", src=SRC_OOT)

# ----------------------------------------------------------------------------------------------------------------------
# 4. §7.12：audit_1207_lag.py 的玉之间输出
# ----------------------------------------------------------------------------------------------------------------------
def lag(path: Path) -> dict:
    t = path.read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"===== jade，前 (\d+) 个 → 其后 (\d+) 个，账号 ([\d,]+)；从第一个到最后一个半庄平均隔 (\d+) 天 =====\n(.*?)(?=\n=====|\nthrone|\Z)", t, re.S):
        N = int(m.group(1))
        body = m.group(5)
        a = re.search(r"后减前 ([+-][\d.]+)，标准误 ([\d.]+)", body)
        b = re.search(r"其后减估计 ([+-][\d.]+)，标准误 ([\d.]+)", body)
        out[N] = dict(days=int(m.group(4)), accounts=int(m.group(3).replace(",", "")), half=float(a.group(1)), half_se=float(a.group(2)), nxt=float(b.group(1)), nxt_se=float(b.group(2)))
    return out


LAG_OLD = lag(PROJ / "results" / "final_report" / "audit_1207_lag.txt")
lag_new_path = OUT / "audit_1207_lag_jade_final.txt"
LAG_NEW = lag(lag_new_path) if lag_new_path.exists() else {}
SRC_LAG = "results/ind_final/audit_1207_lag_jade_final.txt（scripts/checks/audit_1207_lag.py jade）"
for N in (100, 195, 390):
    if N in LAG_OLD:
        o, n = LAG_OLD[N], LAG_NEW.get(N, {})
        samp = "；每个截断点只随机抽 2,500 个账号，账号表变了抽到的是另一批人（见 lag_decomposition_final.csv）" if N != 390 else ""
        add_same(f"S712.half.{N}", "Section 7.12 ('second half minus first half +1.9 to +2.6 points over 520-856 days')", f"Second half minus first half of the first {N} games (corrected score)", o["half"], n.get("half", ""),
                 note="审计脚本的抽样值" + samp, src=SRC_LAG)
        add_same(f"S712.half_se.{N}", "Section 7.12", f"  standard error", o["half_se"], n.get("half_se", ""), src=SRC_LAG)
        add_same(f"S712.days.{N}", "Section 7.12 ('over 520-856 days')", f"Mean days from first to last game used (N = {N}, next 25)", o["days"], n.get("days", ""), src=SRC_LAG)
        add_same(f"S712.next.{N}", "Section 7.12 ('next 25 sampled games exceed the record-only estimate by about 2 points')", f"Next 25 games minus the product's part-1 estimate (N = {N})", o["nxt"], n.get("nxt", ""),
                 note="审计脚本的抽样值" + samp, src=SRC_LAG)
        add_same(f"S712.next_se.{N}", "Section 7.12", f"  standard error", o["nxt_se"], n.get("nxt_se", ""), src=SRC_LAG)

# 补充：把“口径”与“抽样”分开（final_96_lag_decomp.py）：全部符合条件的账号，不抽样
dec_path = OUT / "lag_decomposition_final.csv"
if dec_path.exists():
    dec = csv_rows(dec_path)
    for N in (100, 195, 390):
        a = next(r for r in dec if int(r["N"]) == N and r["version"].startswith("(4)"))
        b = next(r for r in dec if int(r["N"]) == N and r["version"].startswith("(5b)"))
        c_ = next(r for r in dec if int(r["N"]) == N and r["version"].startswith("(5a)"))
        add(f"S712.half_all.{N}", "(supplement to Section 7.12) second half minus first half, all accounts with N+25 games, no sampling",
            f"Second half minus first half of the first {N} games, every eligible account (old: truncated score, old table; new: final-scale corrected score, new table)", "", a["second_minus_first"], b["second_minus_first"],
            note=f"账号数 旧 {a['accounts']} / 新 {b['accounts']}；标准误 {a['se']} / {b['se']}；新表上用截断口径（y_trunc − L_trunc）= {c_['second_minus_first']}", src="results/ind_final/lag_decomposition_final.csv（final_96_lag_decomp.py）")

# ----------------------------------------------------------------------------------------------------------------------
# 5. 表与人群表的规模、决策开关（论文没写，但管线内部变了）
# ----------------------------------------------------------------------------------------------------------------------
bk = sorted(RUNS.glob("backup_pre_final_*"))[0]
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

old_t = pl.read_parquet(bk / "ind1" / "jade_games.parquet", columns=["acc"])
new_t = pl.read_parquet(RUNS / "ind1" / "jade_games.parquet", columns=["acc"])
add_x("TAB.rows", "(not in paper) IND-1 table", "Rows of ind1/jade_games.parquet", old_t.height, new_t.height, src="runs/ind1/jade_games.parquet")
add_x("TAB.accounts", "(not in paper) IND-1 table", "Accounts", old_t["acc"].n_unique(), new_t["acc"].n_unique(), src="runs/ind1/jade_games.parquet")
for fam in ("main",):
    po = json.loads((bk / "ind3" / "pop" / f"pop_jade_{fam}.json").read_text(encoding="utf-8"))
    pn = json.loads((RUNS / "ind3" / "pop" / f"pop_jade_{fam}.json").read_text(encoding="utf-8"))
    for lab, N in (("whole", 26), ("whole", 65), ("whole", 130), ("whole", 195), ("whole", 390), ("whole", 650)):
        for stat in ("V_day", "mu"):
            def look(d, st=stat, lb=lab, n=N):
                from riichiskill.ms.ind.w_pop import Pop
                return Pop(d).lookup(lb, n, st, "all")
            try:
                add_x(f"POP.{fam}.{lab}.{N}.{stat}", "(not in paper) population table pop_jade_main.json", f"{stat} (smoothed, all accounts) at N = {N} sampled games", fnum(look(po), 3), fnum(look(pn), 3),
                      src="runs/ind3/pop/pop_jade_main.json")
            except Exception:
                pass
# 决策分（逐手技术分）在人群表里的合并比值：rT = Var(T 的水平部分)/V，rC = Cov(T, 水平)/V；协方差 = rC × V（N = 130 个抽样半庄处的 V）
V130 = {"old": float(S_TRUNC["1"]["V_smooth"]), "new": float(S_NEW["1"]["V_smooth"])}
tq = {}
for lab, base in (("old", bk), ("new", RUNS)):
    tq[lab] = json.loads((base / "ind3" / "pop" / "tech_jade.json").read_text(encoding="utf-8"))["pooled"]["whole"]
for key, nm in (("rT", "rT = Var(decision-score level part) / V"), ("rC", "rC = Cov(decision score, level) / V")):
    add_x(f"TECH.{key}", "(not in paper) tech_jade.json pooled, whole window", nm, round(tq["old"][key]["all"], 4), round(tq["new"][key]["all"], 4), src="runs/ind3/pop/tech_jade.json")
cov_o, cov_n = tq["old"]["rC"]["all"] * V130["old"], tq["new"]["rC"]["all"] * V130["new"]
add_x("TECH.cov_N130", "(not in paper) Cov(decision score, level) at 130 sampled games = rC x V", "Covariance of the decision score with the true level", round(cov_o, 3), round(cov_n, 3),
      note=f"新 ÷ 旧 = {cov_n / cov_o:.4f}（论文换算用的实测斜率是 1.049）", src="runs/ind3/pop/tech_jade.json、pop_jade_main.json")
for fn in ("step1/decision.json", "step1/decision_ext.json", "step2/decision.json", "step2/decision_ext.json", "step3/decision.json"):
    po = json.loads((bk / "ind4" / fn).read_text(encoding="utf-8"))
    pn = json.loads((RUNS / "ind4" / fn).read_text(encoding="utf-8"))
    add_x(f"DEC.{fn}", "(not in paper) IND-4 decisions (Jade part)", fn, json.dumps(po.get("jade"), ensure_ascii=False)[:200], json.dumps(pn.get("jade"), ensure_ascii=False)[:200], src=f"runs/ind4/{fn}")

OUT.mkdir(parents=True, exist_ok=True)
cols = ["id", "paper_location", "quantity", "paper_value", "old_pipeline_value", "new_value", "new_minus_paper", "new_minus_old_pipeline", "new_source", "note"]
for name, rs in (("old_vs_new.csv", rows), ("old_vs_new_extra.csv", extra)):
    with open(OUT / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rs)
print(f"写出 {OUT / 'old_vs_new.csv'}：{len(rows)} 行；{OUT / 'old_vs_new_extra.csv'}：{len(extra)} 行")
for r in rows:
    print(f"{r['id']:28s} paper {str(r['paper_value']):>10s}  old {str(r['old_pipeline_value']):>10s}  new {str(r['new_value']):>10s}  {r['quantity'][:60]}")
