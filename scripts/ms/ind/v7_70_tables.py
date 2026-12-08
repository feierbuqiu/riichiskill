"""IND-4 第五步：给负责人的结论表（四种信息并排与反解表）。

一、正算表：
  - 玉之间完整记录 N = 500、1,000、1,500、2,000、3,000（p = 主值 0.13 写进进度表，低值 0.115、高值 0.165 另存 CSV）；
  - 王座之间 N = 200、500、1,000、2,000、3,000；
  - 四种信息并排：只用成绩记录的原始成绩、只用修正后成绩记录（玉之间列旧格式与完整信息两档）、加技术分、加合成分 S（另列无技术分时的 S₀）；
  - 每格：后验标准差、看到真实差距的比例 R、随机两人比较的平均把握、把握 ≥ 80% / 90% / 95% 的账号对占比；
  - 每个数标明依据：直接检验过 / 由抽样档换算（÷ p）/ 超出人群表范围。
二、反解表：
  - 平均两人把握达到 80%、85%、90% 各需多少个完整半庄，四种信息并排，附 V 取 95% 区间两端时的敏感性范围。

全部为人群表公式，不含任何个别账号数据。输出 CSV 至 results/ind4/step5_*.csv，Markdown 表追加至 progress/IND-4.txt。
用法：v7_run.sh v7_70_tables.py
"""
import time

import numpy as np

from riichiskill.ms.ind import p_eval as PE
from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_pop as PS
from riichiskill.ms.ind import w_post as PO

JADE_N = [500, 1000, 1500, 2000, 3000]
THRONE_N = [200, 500, 1000, 2000, 3000]
TARGETS = (0.80, 0.85, 0.90)

_RG = np.linspace(0.0, 1.0, 4001)
_AC = np.array([PO.pair_stats_R(float(r))[0] for r in _RG])


def _basis_label(room: str, Nl: float, hi: float, has_tech: bool = False) -> str:
    if Nl > hi + 1e-6:
        return ("超出人群表范围（V 取最长档，不外推）" if room == "throne" else "超出人群表范围（抽样档换算 ÷ p，取最长档）")
    if room == "throne":
        return "直接检验过（王座之间拆半与向前看）"
    return "由抽样档换算（÷ p；玉之间拆半 + 王座之间抽稀检验）"


def _post_sd_for_info(prm: dict, room: str, fam_key: str, info_kind: str, N_complete: float, Nl: float, s2: float, V_override: float | None = None) -> tuple[float, float, str]:
    """返回 (post_sd, R, basis_label)。所有信息在同一人群方差 V 上可比（own_V=False）。"""
    pop = prm["fams"][fam_key]
    lo_p, hi_p = pop.range("whole")
    V = float(V_override) if V_override is not None else float(pop.lookup("whole", Nl, "V_day", "all"))
    s2_ref = PE._s2(prm, room, "old", "all")

    if info_kind == "results":
        nv = s2 / N_complete
        d = float(np.sqrt(V * nv / (V + nv)))
        R = float(V / (V + nv))
        return d, R, _basis_label(room, Nl, hi_p)

    if info_kind == "tech":
        tp = prm["tech"][room]
        hi_t = max(k[0] for k in tp.series["whole"])
        pr, _ = PE._tech_prior_clamped(tp, "whole", Nl, "all")
        # 在给定 V 上按合并比值 rT、rC 构造同一人群的二元先验
        pl = tp.d["pooled"]["whole"]
        VT = max(float(pl["rT"]["all"]) * V, 1e-6)
        C = float(PO.clip_corr(float(pl["rC"]["all"]) * V, V, VT))
        sigt2 = float(pr["sigt2"])
        cn = float(tp.rho_w) * np.sqrt(s2 * sigt2) / N_complete
        _, dt = PO.post_tech(0.0, N_complete, 0.0, N_complete, 0.0, V, 0.0, VT, C, s2, sigt2, cn)
        d = float(dt)
        R = float(max(0.0, min(1.0, 1.0 - d * d / V)))
        return d, R, _basis_label(room, Nl, min(hi_p, hi_t), has_tech=True)

    # S 或 S0
    sp: PS.SPop = prm["syn"][fam_key][info_kind]
    _, hi_s = sp.range("whole")
    pr = sp.prior("whole", Nl, "all", pop, "prod", own_V=False)
    # 若 V_override（区间端），按同一 rS、rC 缩放 VS、C
    rS = float(sp.lookup("whole", Nl, "rS", "all"))
    rC = float(sp.lookup("whole", Nl, "rC", "all"))
    VS = max(rS * V, 1e-6)
    C = float(PO.clip_corr(rC * V, V, VS))
    sig2 = float(pr["sig2"])
    rho_n = float(np.clip(pr["cxS"] / np.sqrt(max(s2_ref * sig2, 1e-12)), -0.95, 0.95))
    cn = rho_n * np.sqrt(s2 * sig2) / N_complete
    _, ds = PS.post_syn(0.0, N_complete, 0.0, sig2 / N_complete, 0.0, V, 0.0, VS, C, s2, cn)
    d = float(ds)
    R = float(max(0.0, min(1.0, 1.0 - d * d / V)))
    return d, R, _basis_label(room, Nl, min(hi_p, hi_s), has_tech=(info_kind == "S"))


def build_forward_rows(prm: dict, room: str, fam_key: str, pval: float | None, Ns: list[int], specs: list[tuple[str, str, float]]) -> list[dict]:
    """specs = [(展示名称, info_kind: results|tech|S|S0, s2), ...]"""
    pop = prm["fams"][fam_key]
    rows = []
    for Nc in Ns:
        Nl = Nc * pval if pval else float(Nc)
        V = float(pop.lookup("whole", Nl, "V_day", "all"))
        Vlo, Vhi = pop.lookup_ci("whole", Nl, "V_day")
        for label, kind, s2 in specs:
            d, R, basis = _post_sd_for_info(prm, room, fam_key, kind, float(Nc), Nl, s2)
            avg, sh = PO.pair_stats_R(R)
            _, R_lo, _ = _post_sd_for_info(prm, room, fam_key, kind, float(Nc), Nl, s2, V_override=float(Vlo))
            _, R_hi, _ = _post_sd_for_info(prm, room, fam_key, kind, float(Nc), Nl, s2, V_override=float(Vhi))
            rows.append(dict(
                room=room, family=fam_key, p=(pval if pval else ""),
                N_complete=Nc, N_lookup=round(Nl, 1), info=label, info_kind=kind,
                s2=round(s2, 1), V_smooth=round(V, 3), V_lo=round(float(Vlo), 3), V_hi=round(float(Vhi), 3),
                post_sd=round(d, 3), R=round(R, 4), avg_conf=round(avg, 4),
                share80=round(sh[0.8], 4), share90=round(sh[0.9], 4), share95=round(sh[0.95], 4),
                avg_conf_Vlo=round(PO.pair_stats_R(R_lo)[0], 4), avg_conf_Vhi=round(PO.pair_stats_R(R_hi)[0], 4),
                basis=basis,
            ))
    return rows


def solve_N_curve(prm: dict, room: str, fam_key: str, pval: float | None, kind: str, s2: float, targets: tuple[float, ...], vmode: str = "smooth") -> list[tuple[float, str]]:
    """一次计算 [lo_c, hi_c * 8] 网格上的平均两人把握曲线，同时反解全部 targets。
    若因长记录人群 V(N) 收窄导致曲线在最短档已达标但中段回落至 target 以下，标注稳态达标处并保留说明。"""
    pop = prm["fams"][fam_key]
    lo, hi = pop.range("whole")
    lo_c = (lo / pval) if pval else float(lo)
    hi_c = (hi / pval) if pval else float(hi)
    grid = np.geomspace(lo_c, hi_c * 8.0, 260)
    confs = np.empty(len(grid))
    for i, Nc in enumerate(grid):
        Nl = float(Nc * pval) if pval else float(Nc)
        if vmode == "smooth":
            Vv = float(pop.lookup("whole", Nl, "V_day", "all"))
        else:
            Vlo, Vhi = pop.lookup_ci("whole", Nl, "V_day")
            Vv = float(Vlo if vmode == "Vlo" else Vhi)
        _, R, _ = _post_sd_for_info(prm, room, fam_key, kind, float(Nc), Nl, s2, V_override=Vv)
        confs[i] = float(np.interp(R, _RG, _AC))

    out = []
    for target in targets:
        below = np.flatnonzero(confs < target)
        if len(below) == 0:
            out.append((float(lo_c), "表的最短档以下"))
            continue
        last_below = int(below[-1])
        if last_below == len(grid) - 1:
            # 末端未达标；看是否仅在短档曾达标
            if confs[0] >= target:
                out.append((float("inf"), f"短档曾达标，长档 V 收窄后 >{grid[-1]:,.0f}"))
            else:
                out.append((float("inf"), f"超出范围（>{grid[-1]:,.0f}）"))
            continue
        j = last_below + 1
        n = float(np.interp(target, [confs[j - 1], confs[j]], [grid[j - 1], grid[j]]))
        dipped = bool(confs[0] >= target)
        base = "超出人群表最长档（V 取最长档，不外推）" if n > hi_c else ("直接检验过" if pval is None else "由抽样档换算（÷ p）")
        tag = f"短档曾达标、中段随 V 收窄回落，稳态达标；{base}" if dipped else base
        out.append((n, tag))
    return out


def _fmt_table(rows: list[dict]) -> list[str]:
    L = ["| N（完整半庄） | 信息档位 | s² | V [95%] | 后验标准差 | 看到真实差距 R | 随机两人平均把握 | 把握 ≥ 80% | ≥ 90% | ≥ 95% | V 区间敏感性 | 依据 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(
            f"| {r['N_complete']:,} | {r['info']} | {r['s2']:,.0f} | {r['V_smooth']:.1f} [{r['V_lo']:.1f}, {r['V_hi']:.1f}] | "
            f"{r['post_sd']:.2f} | {r['R']:.1%} | {r['avg_conf']:.3f} | {100 * r['share80']:.0f}% | {100 * r['share90']:.0f}% | {100 * r['share95']:.0f}% | "
            f"{r['avg_conf_Vlo']:.3f}→{r['avg_conf_Vhi']:.3f} | {r['basis']} |"
        )
    return L


def _fmt_inv(x: float, tag: str, max_g: float) -> str:
    if not np.isfinite(x):
        return f">{max_g:,.0f}*" + ("†" if "短档曾达标" in tag else "")
    if tag == "表的最短档以下":
        return f"≤{x:,.0f}"
    star = "*" if "超出人群表" in tag else ""
    dag = "†" if "短档曾达标" in tag else ""
    return f"{x:,.0f}{star}{dag}"


def main():
    t0 = time.time()
    prm = PE.load_params()
    s2 = prm["raw"]["s2"]

    s2_j_raw = float(s2["jade"]["raw"])
    s2_j_old = float(s2["jade"]["old"]["all"])
    s2_j_full = float(s2["jade"]["full"])
    s2_t_raw = float(s2["throne"]["raw"]["all"])
    s2_t_cor = float(s2["throne"]["corrected"]["all"])

    jade_specs = [
        ("1. 只用原始成绩", "results", s2_j_raw),
        ("2a. 只用修正后成绩（旧格式）", "results", s2_j_old),
        ("2b. 只用修正后成绩（完整信息）", "results", s2_j_full),
        ("3a. 旧格式修正 + 逐手技术分", "tech", s2_j_old),
        ("3b. 完整信息修正 + 逐手技术分", "tech", s2_j_full),
        ("4a. 旧格式修正 + 合成分 S", "S", s2_j_old),
        ("4b. 完整信息修正 + 合成分 S", "S", s2_j_full),
        ("附. 旧格式修正 + 只用打法 S₀", "S0", s2_j_old),
    ]
    throne_specs = [
        ("1. 只用原始成绩", "results", s2_t_raw),
        ("2. 只用修正后成绩", "results", s2_t_cor),
        ("3. 修正后成绩 + 逐手技术分", "tech", s2_t_cor),
        ("4. 修正后成绩 + 合成分 S", "S", s2_t_cor),
        ("附. 修正后成绩 + 只用打法 S₀", "S0", s2_t_cor),
    ]

    # 一、玉之间完整记录（main 写入进度，low/high 另存 CSV）
    for pn, pv in P4.P_SETS.items():
        rows = build_forward_rows(prm, "jade", f"jade:{pn}", pv, JADE_N, jade_specs)
        P4.write_csv(P4.results_dir() / f"step5_jade_complete_{pn}.csv", rows)
        if pn == "main":
            P4.block(
                f"第五步 给负责人的结论表（一）：玉之间完整记录（p = {pv} 主值；p = 0.115 与 0.165 见 results/ind4/step5_jade_complete_{{low,high}}.csv）",
                [
                    f"评价对象 = 整段记录期间的平均水平；完整半庄数 N = 500、1,000、1,500、2,000、3,000（对应抽样档 N × p = {', '.join(str(round(n * pv)) for n in JADE_N)}，全部落在扩展覆盖后的技术分与合成分人群表范围 [26, 650] 内）。",
                    "同一 N 下各信息档位使用同一人群方差 V（全部账号平滑值），因此后验标准差与 R 可直接横向比较；技术分与合成分 S 在完整记录下覆盖全部 N 个半庄（噪声按完整半庄数 N 缩减）。",
                    "低值 p = 0.115 与高值 p = 0.165 的完整表已存为 results/ind4/step5_jade_complete_low.csv 与 step5_jade_complete_high.csv。",
                ] + _fmt_table(rows),
            )

    # 二、王座之间
    t_rows = build_forward_rows(prm, "throne", "throne", None, THRONE_N, throne_specs)
    P4.write_csv(P4.results_dir() / "step5_throne.csv", t_rows)
    P4.block(
        "第五步 给负责人的结论表（二）：王座之间（N = 200 到 3,000；四种信息并排）",
        [
            "王座之间记录为完整记录，N = 200、500、1,000、2,000、3,000 均落在扩展覆盖后的技术分与合成分人群表范围 [200, 3,000] 内（直接检验过）。",
            "同一 N 下各信息档位使用同一人群方差 V（全部账号平滑值）；另附只用打法特征 S₀（无技术分时的回退档）。",
        ] + _fmt_table(t_rows),
    )

    # 三、反解表
    inv_csv = []
    inv_lines = [
        "| 房间 / p | 信息档位 | 平均把握 80% 所需半庄 | 85% 所需半庄 | 90% 所需半庄 | V 取 95% 下限（需更多）80/85/90 | V 取 95% 上限（需更少）80/85/90 | 依据 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    cases = [
        ("玉之间 p = 0.13（主值）", "jade", "jade:main", 0.13, jade_specs, True),
        ("玉之间 p = 0.115（低值）", "jade", "jade:low", 0.115, jade_specs, False),
        ("玉之间 p = 0.165（高值）", "jade", "jade:high", 0.165, jade_specs, False),
        ("王座之间", "throne", "throne", None, throne_specs, True),
    ]
    for cname, room, fkey, pv, specs, show in cases:
        pop = prm["fams"][fkey]
        lo, hi = pop.range("whole")
        max_g = (hi / pv if pv else float(hi)) * 8.0
        for label, kind, s2v in specs:
            res_m = {vm: solve_N_curve(prm, room, fkey, pv, kind, s2v, TARGETS, vm) for vm in ("smooth", "Vlo", "Vhi")}
            for j, t in enumerate(TARGETS):
                inv_csv.append(dict(
                    case=cname, room=room, p=(pv if pv else ""), info=label, info_kind=kind, s2=round(s2v, 1),
                    target=t,
                    N_smooth=res_m["smooth"][j][0], flag_smooth=res_m["smooth"][j][1],
                    N_Vlo=res_m["Vlo"][j][0], N_Vhi=res_m["Vhi"][j][0],
                ))
            if show:
                sm_s = " | ".join(_fmt_inv(res_m["smooth"][j][0], res_m["smooth"][j][1], max_g) for j in range(3))
                lo_s = " / ".join(_fmt_inv(res_m["Vlo"][j][0], res_m["Vlo"][j][1], max_g) for j in range(3))
                hi_s = " / ".join(_fmt_inv(res_m["Vhi"][j][0], res_m["Vhi"][j][1], max_g) for j in range(3))
                b_s = "直接检验过" if pv is None else "由抽样档换算（÷ p）"
                inv_lines.append(f"| {cname} | {label} | {sm_s} | {lo_s} | {hi_s} | {b_s} |")

    P4.write_csv(P4.results_dir() / "step5_inverse.csv", inv_csv)
    P4.block(
        "第五步 给负责人的结论表（三）：反解——平均两人把握达到 80%、85%、90% 各需多少个完整半庄（整段记录）",
        [
            "每格 = 在该信息档位下使随机两人比较的平均把握稳定达到 ≥ 目标所需的最少完整半庄数（按人群表平滑 V 求解；右两列为 V 取 95% 区间低端、高端时的范围）。",
            "记号说明：≤数 表示在人群表最短档（玉之间 p = 0.13 对应 200 个完整半庄，王座之间 200 个半庄）起全程已达标；带 * 表示超出人群表最长档（玉之间 5,000、王座之间 3,000），V 取最长档的值、不外推；>数* 表示在最长档 8 倍内仍未达到；带 † 表示最短档因人群水平方差 V 较宽已曾达标，但中长记录人群因筛选效应 V 收窄导致平均把握回落，所列为长档稳态达标处。",
            "第一步取舍提示：在扩展覆盖全部合并行上，合成分 S 未通过事先写定的显著优于逐手技术分的检验线（主因玉之间长档持平），因此成品报告第二部分默认取逐手技术分并附 S 对照，第三部分向前看回归则主用 S（P2）。",
            "p = 0.115 与 p = 0.165 的完整反解表一并存放在 results/ind4/step5_inverse.csv。",
        ] + inv_lines,
    )
    print(f"第五步结论表完成（{time.time() - t0:.0f} 秒）", flush=True)


if __name__ == "__main__":
    main()
