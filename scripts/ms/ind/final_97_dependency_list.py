# -*- coding: utf-8 -*-
"""IND-FINAL 交回：依赖清单（论文里每个玉之间产物 → 上游文件 → 是否依赖结果量 y（ŷ）、修正项 L、残余方差 vf → 重做 / 沿用 / 未重跑及理由）。
输出 results/ind_final/dependency_list.csv 与 dependency_list.md。
“现状”一列由 results/ind_final/throne_check.csv（逐文件的新旧校验和比较，final_90_throne_check.py）自动填：changed = 已被重写，unchanged = 与备份逐字节相同，new = 基线里没有的新文件。
用法：final_run.sh scripts/ms/ind/final_97_dependency_list.py（在 final_90_throne_check.py 之后）
"""
from __future__ import annotations

import csv
import fnmatch
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[3]
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
OUT = PROJ / "results" / "ind_final"

REDO, RESLICE, NEW, NOTRUN, INPUT, CODE = "重做", "沿用（按同一掩码重切）", "新增", "未重跑（过时）", "输入（只读）", "代码改动"

# (组, 产物（runs: = ~/riichiskill/ms/runs/ 下；proj: = 项目目录下；可含 * ）, 产生它的脚本, 论文里用在哪, 依赖 y(ŷ), 依赖 L, 依赖 vf, 处理, 理由与说明)
ROWS = [
    ("A 输入与对齐", "~/riichiskill/ms/runs/final/jade_final_rows.parquet", "MS-FINAL（不是本任务的产物）", "全部玉之间终局口径的数", "是（yf）", "是（L_final）", "是（vf）", INPUT,
     "重建的终局成绩 ŷ = yf、最后一局残余方差 vf、系数 1 的修正项 L_final，另有截断成绩 ytr 与旧修正项 L_trunc_C（只作对照）；9,237,444 行，无重复键。"),
    ("A 输入与对齐", "runs:ind1/jade_games.parquet", "final_10_build_table.py（取代 IND-1 原来的建表）", "玉之间一切账号层的数", "是（y = yf）", "是（L = L_final）", "是（新列 vf）", REDO,
     "按 IND-1 原次序重建 8,468,846 行 → 截到 2024-08-19、账号 ≥ 21 个半庄 → 与现行干净表逐列核对 → 并上终局成绩；新表 7,121,551 行、83,962 个账号（旧干净表 7,124,378 / 83,978；"
     "2,509 行无重建值、16 个账号因此不足 21 局）；旧的 y、L 作为 y_trunc、L_trunc 留在表里供对照。核对结果：results/ind_final/table_build_checks.json。"),
    ("A 输入与对齐", "runs:ind4/style_jade_NUM.npy", "（DEC-5 打法计数；本任务只重切）", "合成分 S、S₀ 的 26 项打法特征", "否", "否", "否", RESLICE,
     "打法计数只来自牌谱，与 y、L 无关；与表按行对齐，所以用同一个布尔掩码重切（旧文件在备份里）；独立核对：DEN 第 0 列逐行等于目录库的小局数 n_kyoku（新 100%，错开一行 11.6%）。"),
    ("A 输入与对齐", "runs:ind4/style_jade_DEN.npy", "同上", "同上", "否", "否", "否", RESLICE, "同上。"),
    ("A 输入与对齐", "runs:ind4/style_jade_meta.json", "同上", "同上", "否", "否", "否", RESLICE, "行数、账号数随新表更新。"),
    ("A 输入与对齐", "runs:ind4/ext/jade_tech_ext.npy", "（DEC 技术分；本任务只重切）", "决策分（逐手技术分）", "否", "否", "否", RESLICE,
     "技术分来自牌谱与评分网络，与 y、L 无关；按键从扩展技术分表重新推出后与现行文件逐元素相等（含 NaN 位置），再按掩码重切。"),
    ("A 输入与对齐", "runs:ind4/ext/jade_grp_ext.npy", "同上", "评分网络分组", "否", "否", "否", RESLICE, "同上。"),
    ("A 输入与对齐", "runs:ind4/consts_jade.npz", "final_10_build_table.py 调 PD.build_consts", "26 项打法特征的人群常数", "否", "否", "否", REDO,
     "只用打法计数算，但随账号集合变（新表少 16 个账号），所以在新行集上重算（便宜）。"),
    ("A 输入与对齐", "runs:ind1/v3/co_e4_jade.npz", "final_11_build_co.py", "IND-4 向前看回归的行表（结果 o25、o100）；“IND-1 做法 2、3b”对照行", "是（o25、o100 = ŷ − L_final 的后续平均）", "是", "否", REDO,
     "干净版重建里 m2 / m3 是占位（V_ref = 15 的经验贝叶斯，m3 = m2）；这里按新人群表交叉拟合重建，m3 仍 = m2（IND-1 原来的“带技术分”做法已不存在）。只有 a、N、bin、fold、rem、o25、o100、has3 进回归，m2/d2/m3/d3 只供对照两行。"),
    ("A 输入与对齐", "runs:ind1/s2_jade_final.json", "final_20_s2.py", "§5 三档账号内方差；表 14、表 15、§7.8 的噪声", "是", "是", "是（只加到原始档）", NEW,
     "三档 s² 在新表上重估，与 results/ms_final/jade_s2.csv 同一估计量（在未截断的表上复现 jade_s2.csv 的四个数，差 0.0000）；原始档 = ŷ 的账号内方差 + vf 平均，修正档 = ŷ − L_final（不加 vf）；原来写死的 16,837 / 10,536 / 7,458 只作为 legacy 对照留在文件里。"),
    ("B IND-3 人群表层", "runs:ind3/pop/pop_jade_*.json", "v6_20_population.py jade --force", "V（表 14、表 15、§7.8）、均值 μ、人群表平滑拟合", "是", "是", "否", REDO,
     "每格 V、μ 由修正后得分 ŷ − L_final 的账号层统计得到；泊松自助法种子照旧。"),
    ("B IND-3 人群表层", "runs:ind3/pop/tech_jade.json", "v6_33_tech_pop.py jade", "表 14 的“决策分”行", "是", "是", "否", REDO, "技术分与水平的合并比值 rT、rC 是相对 V（修正后得分的人群方差）定义的。"),
    ("B IND-3 人群表层", "runs:ind3/params_windows.json", "v6_50_build_params.py", "评价函数的人群参数、三档 s²", "是", "是", "是（s² 原始档）", REDO,
     "玉之间部分重写（s² 读 s2_jade_final.json，α、β 已去掉）；王座之间部分逐项相等（final_90_throne_check.py）。"),
    ("B IND-3 人群表层", "proj:results/ind3/pop_cells_jade_*.csv", "v6_21_pop_tables.py", "IND-3 报告表（人群逐格）", "是", "是", "否", REDO, "补跑；王座之间的同类文件逐字节相同。"),
    ("B IND-3 人群表层", "proj:results/ind3/tech_cells_jade.csv", "v6_33_tech_pop.py jade", "IND-3 报告表（技术分逐格）", "是", "是", "否", REDO, "同上。"),
    ("B IND-3 人群表层", "proj:results/ind3/step5_jade_complete_*.csv", "v6_60_tables.py", "IND-3 给总控的结论表（被 IND-4 的 step5 取代，论文不用）", "是", "是", "否", REDO, "补跑（12 秒，纯公式）；王座之间的 step5_throne.csv、反解表里王座之间的行逐字节相同。"),
    ("B IND-3 人群表层", "proj:results/ind3/test[345]_jade_*.csv", "v6_3x 系列检验", "IND-3 开发期检验 3、4、5（已被 IND-4 的 _ext 检验与跨期内部复考取代，论文不用）", "是", "是", "否", NOTRUN,
     "不在 run_jade_clean_rebuild.sh 的 14 步里，干净版重建也没有重跑；仍是截断成绩口径，不要引用。"),
    ("C IND-4 合成分与检验", "runs:ind4/syn_ext/coefs_jade_S.json", "v7_30_beta.py jade", "表 14 的“合成分 S”行（4b）", "是（岭回归的结果量 = 后续 K 个半庄的 ŷ − L_final 平均）", "是", "否", REDO,
     "系数在终局成绩上重估（岭回归、折交叉、种子照旧）；这是新表 4b 行与论文换算版差得最多的来源：rC 的平滑次数由旧的 0 次（常数 0.595）变成 2 次，N = 130 处 S 与水平的相关 0.904 → 0.922。"),
    ("C IND-4 合成分与检验", "runs:ind4/syn_ext/coefs_jade_S0.json", "同上", "只用打法的 S₀", "是", "是", "否", REDO, "同上。"),
    ("C IND-4 合成分与检验", "runs:ind4/syn_ext/syn_jade_*_S*.json", "v7_31_build_syn.py jade --force", "合成分 S、S₀ 的人群表（p = 0.13 / 0.115 / 0.165）", "是", "是", "否", REDO, "同上。"),
    ("C IND-4 合成分与检验", "runs:ind4/syn_ext/tech_jade.json", "v7_31b_build_tech.py jade --force", "扩展覆盖的技术分人群表（表 14 的 3b 行）", "是", "是", "否", REDO, "同 B。"),
    ("C IND-4 合成分与检验", "runs:ind4/step1/summary_*_jade_ext.json", "v7_32_test_split.py jade、v7_33_test_forward.py jade", "决策分 / 合成分的拆半与向前看校准检验", "是", "是", "否", REDO, "检验的结果量、先验、噪声都在终局口径上重算。"),
    ("C IND-4 合成分与检验", "proj:results/ind4/test_*_jade_ext.csv", "v7_32、v7_33、v7_40", "同上与“接下来水平”的检验表", "是", "是", "否", REDO, "同上。"),
    ("C IND-4 合成分与检验", "runs:ind4/step1/decision*.json", "v7_35_step1_summary.py jade", "S 对技术分的取舍", "是", "是", "否", REDO, "重跑后取舍与旧值相同（orig 通过、ext 不通过），两个房间合写的这两个文件逐字节相同。"),
    ("C IND-4 合成分与检验", "runs:ind4/step2/*jade*", "v7_40_next_level.py jade、v7_41_next_summary.py jade", "“接下来的水平”回归（K = 25 与 100）", "是", "是", "否", REDO, "回归系数在新行表（co_e4_jade.npz 重建）上重估。"),
    ("C IND-4 合成分与检验", "runs:ind4/step3/summary_vmode_jade.json", "v7_50_step3_vd_prior.py jade", "两段之差的人群方差 V_D、短窗口先验方差模式", "是", "是", "否", REDO, "重跑后模式仍为 b。"),
    ("C IND-4 合成分与检验", "proj:results/ind4/coefs_jade_*.csv", "v7_30_beta.py jade", "系数表", "是", "是", "否", REDO, "同上。"),
    ("C IND-4 合成分与检验", "proj:results/ind4/step3_vmode_jade.csv", "v7_50", "V_D 表", "是", "是", "否", REDO, "同上。"),
    ("C IND-4 合成分与检验", "runs:ind4/params_product.json", "v7_60_build_params.py", "成品参数（玉之间部分）", "是", "是", "是（s² 原始档）", REDO,
     "玉之间部分重写（α、β 已去掉，加 scale_note）；王座之间部分逐项相等。"),
    ("C IND-4 合成分与检验", "proj:results/ind4/step5_jade_complete_*.csv", "v7_70_tables.py", "表 14（N = 1,000）、V、§7.8 决策分折合局数、表 15 的 V", "是", "是", "是（通过 s² 原始档）", REDO, "新旧并排见 results/ind_final/old_vs_new.csv。"),
    ("C IND-4 合成分与检验", "proj:results/ind4/test_[fns]*_jade.csv", "较早的非 _ext 版 v7_32、v7_33、v7_40", "被 _ext 版取代的旧检验表（论文不用）", "是", "是", "否", NOTRUN, "不在 14 步里；仍是截断成绩口径，不要引用。"),
    ("D 检验与审计", "proj:results/sealed_ms/jade_clean_oot_*", "scripts/checks/jade_clean_oot_exam.py", "§7.6（成对）、表 13、§7.7、表 11、方差比", "是", "是", "是", REDO,
     "只用 ≤ 2024-08-19 的数据；对真实终局成绩的均方误差 = 对 ŷ 的均方误差 + Σ 账号 vf̄ ÷ Σ 局数（各预测者同加，差值不变）；覆盖率用精确的条件期望；成对的“实际”概率 Φ(Δŷ̄ / √(σe_a² + σe_b²))；另加目标 reconstructed_yhat 作对照。"),
    ("D 检验与审计", "proj:results/ind_final/audit_1207_lag_jade_final.txt", "scripts/checks/audit_1207_lag.py jade", "§7.12“记录平均 vs 现在的水平”", "是", "是", "否", REDO,
     "原文件 results/final_report/audit_1207_lag.txt 不动；新结果写在 results/ind_final/。审计脚本每个截断点只随机抽 2,500 个账号，账号表变了抽到的是另一批人，口径与抽样的分解见 lag_decomposition_final.csv。"),
    ("D 检验与审计", "proj:results/ind_final/record_average_check_jade_final.txt", "scripts/checks/record_average_check.py --jade-only", "§7.12（记录平均与水平差几分）", "是", "是", "否", REDO, "只算玉之间，表来自 runs/ind1/jade_games.parquet，s² 读 JSON。"),
    ("E 论文数的换算版（总控）", "results/ms_final/step5_jade_final_*.csv、jade_s2.csv", "scripts/final/jade_final_tables.py、jade_final_s2.py（总控）", "论文表 14、V、三档 s² 现行数字", "—", "—", "—", NOTRUN,
     "总控 12-07 的换算版（V × 1.101、协方差 × 1.049）；不改、不删；本任务的新值不由它换算，只在 old_vs_new.csv 里作 paper_value 对照。"),
    ("F 旧结构拟合", "runs:ind1/v2/*jade*、runs:ind1/v3/fits_jade_*.json、runs:ind1/v3/co_e[23]_jade.npz、runs:ind1/v3/co_[vz]*_jade.npz、runs:ind1/step2*_jade.json", "IND-1（v2、v3 系列）", "无（早期结构拟合，论文不用）", "是", "是", "否", NOTRUN,
     "被 IND-3 的人群表管线取代；只在 params_v4.json 与 IND-2 里作输入，“IND-1 做法 2、3b”对照行现在用人群表经验贝叶斯（co_e4_jade.npz 已重建，见 A 组）。仍是截断成绩口径，不要引用。"),
    ("F 旧结构拟合", "proj:results/ind1/*jade*、results/ind1/v*/*jade*", "IND-1", "无", "是", "是", "否", NOTRUN, "同上。"),
    ("F 旧结构拟合", "proj:results/ind2/*jade*", "IND-2（v5_* 系列：换算到完整记录、终局↔截断 α、β）", "无（被 IND-3 / IND-4 取代）", "是", "是", "否", NOTRUN,
     "ind2 运行目录已不存在，没法重跑；v5_50_build_params.py 里写死的常数（7,458 / 9,335 / 16,837 / β = 1.119）已换成读 s2_jade_final.json，并加了一道检查：结构参数没标明是终局口径就拒绝运行。"),
    ("G 代码改动", "src/riichiskill/ms/ind/w_paths.py", "—", "—", "—", "—", "—", CODE, "S2_JADE（写死的 16,837 / 10,536 / 7,458）改为按需读 s2_jade_final.json；ALPHA、BETA 去掉。"),
    ("G 代码改动", "src/riichiskill/ms/ind/w_tests.py、p_paths.py、p_eval.py、p_report_plain.py、w_rec.py", "—", "—", "—", "—", "—", CODE,
     "s2_params('jade') 读 JSON；p_eval 的 final_scale 块只在参数里有 alpha 时才算；w_rec 带 vf（原始档账号内方差 = ŷ 的样本方差 + 区间内 vf 平均）。"),
    ("G 代码改动", "scripts/ms/ind/v6_20_population.py、v6_33_tech_pop.py、v6_50_build_params.py、v6_51_subjects.py、v6_21_pop_tables.py、v6_60_tables.py、v7_60_build_params.py、v5_50_build_params.py", "—", "—", "—", "—", "—", CODE,
     "房间参数（只重算玉之间）、去掉 α/β 与写死的 s²、说明文字随口径更新。"),
    ("G 代码改动", "scripts/checks/jade_clean_oot_exam.py、record_average_check.py", "—", "—", "—", "—", "—", CODE, "终局口径与 vf；record_average_check 加 --jade-only。"),
    ("G 代码改动", "scripts/ms/ind/v5_40_fullinfo_variance.py、v5_52_entry_check.py、v6_90_notes.py", "—", "—", "—", "—", "—", NOTRUN,
     "仍含截断口径的说明文字或常数（v5_40 的 β = 1.119 文字、v5_52 的 y / 1.119、v6_90 的 IND-3 总结文字）；它们属 IND-2 / IND-3 的历史步骤，不在 15 步里，没有改也没有跑。"),
]


def load_check() -> list[dict]:
    p = OUT / "throne_check.csv"
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def status_of(pattern: str, chk: list[dict]) -> str:
    if pattern.startswith("runs:"):
        side, pats = "WSL runs", [pattern[5:]]
    elif pattern.startswith("proj:"):
        side, pats = "project results", [pattern[5:]]
    else:
        return ""
    found: dict[str, str] = {}
    for pat in pats:
        for sub in pat.split("、"):
            sub = sub.replace("runs:", "").replace("proj:", "").strip()
            hits = [r for r in chk if r["side"] == side and fnmatch.fnmatch(r["path"], sub)]
            for r in hits:
                found[r["path"]] = r["status"]
            if not hits:
                base = RUNS if side == "WSL runs" else PROJ
                for q in base.glob(sub):
                    bk = PROJ / "results" / "ind_backup_trunc" / q.relative_to(PROJ) if side == "project results" else None
                    found[str(q)] = "changed（旧版在 ind_backup_trunc）" if (bk is not None and bk.exists()) else "new"
    if not found:
        return "—"
    sts = list(found.values())
    return " / ".join(f"{u}×{sts.count(u)}" for u in sorted(set(sts)))


def main() -> None:
    chk = load_check()
    rows = []
    for i, r in enumerate(ROWS, 1):
        g, prod, script, use, dy, dl, dv, act, why = r
        rows.append(dict(no=i, group=g, product=prod, producer=script, paper_use=use, depends_on_y=dy, depends_on_L=dl, depends_on_vf=dv, action=act, reason=why, status_now=status_of(prod, chk)))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "dependency_list.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["# IND-FINAL 依赖清单（玉之间个人推断管线）", "",
         "每行：产物 → 产生它的脚本 → 论文里用在哪 → 是否依赖结果量 y（ŷ）、修正项 L、残余方差 vf → 处理（重做 / 沿用 / 新增 / 未重跑 / 代码改动）→ 理由 → 现状（逐文件校验和比较）。",
         "“runs:” = ~/riichiskill/ms/runs/；“proj:” = 项目目录。重做 = 在终局成绩的新表上重新估计，没有任何换算。", "",
         "| # | 组 | 产物 | 脚本 | 论文用处 | y | L | vf | 处理 | 理由 | 现状 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| " + " | ".join(str(r[k]).replace("|", "/") for k in ("no", "group", "product", "producer", "paper_use", "depends_on_y", "depends_on_L", "depends_on_vf", "action", "reason", "status_now")) + " |")
    (OUT / "dependency_list.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    from collections import Counter
    cnt = Counter(r["action"] for r in rows)
    print(f"写出 {OUT / 'dependency_list.csv'}（{len(rows)} 行）与 dependency_list.md；处理方式：{dict(cnt)}")
    for r in rows:
        print(f"{r['no']:>3} {r['action']:<10s} {r['status_now']:<40s} {r['product'][:90]}")


if __name__ == "__main__":
    sys.exit(main())
