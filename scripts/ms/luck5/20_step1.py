"""MS-5 第一步的汇总：A 通道装作旧格式的方差比、系数、与完整修正的比较（损失分解）、零均值检验、格子检验。读 10_apply.py 的 A 通道分片（标签 A5）。

输出（results/ms5/step1/）
  var_ratio.csv      方差比：范围 × 计分 × 做法（事先定的做法 / 估出的系数各变体 / 交叉验证）
  coef.csv           系数表（拟合变体 A、B、C，估计与块刀切标准误）
  ladder.csv         与 MS-4 完整修正（真实终局与截断成绩两个结果量）并排的损失分解，含两个可以事后算的植入错误
  zero_mean.csv      零均值检验：修正项合计的均值、标准误、z（全体、座位、年份、组、各类），实际与零假设孪生
  zero_mean_summary.csv  上表的 z 的汇总
  cells.csv          节点格子零均值检验（MS-4 的 C1 做法）；adjacent.csv 相邻摸牌乘积；counts.csv 节点个数
系数文件：~/riichiskill/ms/runs/ms5/coef_A.json（B 通道原样使用）
"""
import csv
import json
import sys
import time

import numpy as np

from riichiskill.ms.luck import b5analysis as AN
from riichiskill.ms.luck import b5common as C
from riichiskill.ms.luck import b5stats as S
from riichiskill.ms.luck import b5tests as T

OUT = C.results_dir("step1")
SCORINGS = ("jade", "throne", "rank")
G0 = T.G0
G1 = T.G1
AK = ["ak_draw0", "ak_draw1", "ak_ind"]


def write_csv(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def comb(*groups, neg=()):
    a = {}
    for g in groups:
        for c in g:
            a[c] = 1.0
    for c in neg:
        a[c] = -1.0
    return a


def write_progress(var_rows, coef_rows, ladder_rows, zsum, zrows):
    """第一步的表一出来就写进 progress/MS-5.txt（文字表）。"""
    main_scopes = ["王座之间 全部", "王座之间 指定牌时期", "王座之间 真实摸牌时期（装作旧格式）", "玉之间 A", "A 指定牌时期（估系数的范围）",
                   "A 指定牌时期 折 0 的对局（折 1 的网络评价）", "A 指定牌时期 折 1 的对局（折 0 的网络评价）"]
    lines = ["【第一步·方差比（修正后 ÷ 原始；结果量 = 截断成绩；装作旧格式；括号内为 100 块刀切标准误）】",
             "  范围                                        计分          对局数    事先定的做法      第 1 组也取 1     系数 A           系数 B           系数 C（13 个）   交叉验证(C)"]
    for r in var_rows:
        if r[0] in main_scopes:
            cv = "" if not np.isfinite(r[13]) else f"{r[13]:.4f}"
            lines.append(f"  {r[0]:<40s}  {r[1]:<8s}  {r[2]:>9,d}  {r[3]:.4f} ({r[4]:.4f})  {r[5]:.4f} ({r[6]:.4f})  {r[7]:.4f} ({r[8]:.4f})  {r[9]:.4f} ({r[10]:.4f})  {r[11]:.4f} ({r[12]:.4f})  {cv}")
    lines.append("  各年（系数 C）：")
    for r in var_rows:
        if (r[0].startswith("王座之间 20") or r[0].startswith("玉之间 A 20")):
            lines.append(f"    {r[0]:<16s}  {r[1]:<8s}  {r[2]:>9,d}  事先定 {r[3]:.4f}  系数 C {r[11]:.4f} ({r[12]:.4f})")
    note_multi("\n".join(lines))
    lines = ["【第一步·系数表（A 通道指定牌时期、装作旧格式；回归 截断成绩 ~ 各类修正项；括号内为块刀切标准误）】"]
    for scoring in ("玉之间规则", "王座之间规则", "平均顺位"):
        for var in ("C", "A", "B"):
            xs = [(r[2], r[3], r[4]) for r in coef_rows if r[0] == scoring and r[1] == var]
            lines.append(f"  {scoring}，变体 {var}：" + "；".join(f"{n} {a:.3f} ({b:.3f})" for n, a, b in xs))
    note_multi("\n".join(lines))
    lines = ["【第一步·与 MS-4 的完整修正并排（损失分解；方差比，括号内为标准误）】"]
    for r in ladder_rows:
        if r[0] in ("王座之间 全部", "玉之间 A"):
            d = "" if r[5] == "" else f"  相对完整修正（截断成绩）{r[5]:+.4f}"
            lines.append(f"  {r[0]:<12s} {r[1]:<8s} {r[2]:<66s} {r[3]:.4f} ({r[4]:.4f}){d}")
    note_multi("\n".join(lines))
    lines = ["【第一步·零均值检验 z 的汇总（块刀切；孪生 = 零假设对照）】", "  来源        座位                          量的类型                             行数   |z|>3 比例   最大|z|   z 的标准差"]
    for r in zsum:
        lines.append(f"  {r[0]:<8s}  {r[1]:<32s}  {r[2]:<34s}  {r[3]:>4d}   {r[4]:.3f}      {r[5]:.2f}     {r[6]:.3f}")
    note_multi("\n".join(lines))
    write_progress_zero(zrows)


def write_progress_zero(zrows):
    """分座位的零均值检验按范围汇总（含分年份）。"""
    lines = ["【第一步·零均值检验按范围汇总（分座位的行：配牌、指示牌、摸牌各类与各组合计；块刀切；含分年份）】",
             "  来源        范围                                  行数   最大|z|   |z|>2 比例   |z|>3 比例   z 的标准差"]
    for r in T.zscope_summary(zrows):
        lines.append(f"  {r[0]:<8s}  {r[1]:<34s}  {r[2]:>4d}   {r[3]:.2f}      {r[4]:.3f}       {r[5]:.3f}       {r[6]:.3f}")
    note_multi("\n".join(lines))


def note_multi(txt: str):
    C.note("\n" + txt)


def main(progress_tables: bool = True, zero_only: bool = False):
    t0 = time.time()
    sc = AN.start_constants()
    parts = {}
    for ry in C.A_ROOM_YEARS:
        p = AN.a_part(*ry)
        if p is None:
            raise SystemExit(f"缺少 {ry} 的分片（先跑 run_a5.sh）")
        parts[ry] = p
    ng_all = sum(len(p["games"]) for p in parts.values())
    C.note(f"20_step1 载入 A 通道 {len(parts)} 个（房间，年份）共 {ng_all:,} 个对局，用时 {time.time() - t0:.0f} 秒", progress=False)
    defs = T.scope_defs()
    totals = {k: sum(int(f(p).sum()) for p in parts.values()) for k, f in defs.items()}
    masks = {ry: {k: f(p) for k, f in defs.items()} for ry, p in parts.items()}
    coef_all = {}
    var_rows, coef_rows, ladder_rows = [], [], []
    zm = T.ZeroMean()
    for scoring in SCORINGS:
        w = C.SCORINGS[scoring]
        hp = C.HAS_PTS[scoring]
        moms = {k: S.MomAcc() for k in defs}
        off = {k: 0 for k in defs}
        for ry, p in parts.items():
            Z = AN.z_columns(p, w, hp, sc)
            Zt = AN.z_columns(p, w, hp, sc, twin=True) if "clsT" in p else None
            for k in defs:
                m = masks[ry][k]
                nm = int(m.sum())
                if nm == 0:
                    continue
                blk = S.block_ids(nm, off[k], totals[k])
                off[k] += nm
                moms[k].add(Z[m], blk)
                zm.add(scoring, "actual", k, Z[m], blk)
                if Zt is not None:
                    zm.add(scoring, "twin", k, Zt[m], blk)
            del Z, Zt
        C.note(f"20_step1 {scoring}: 矩累计完成，用时 {time.time() - t0:.0f} 秒", progress=False)
        # ---------------- 系数（在 A 指定牌时期合并范围上估）
        fits = {}
        for var in ("A", "B", "C"):
            M, names = S.tie_matrix(var, hp)
            th, se = S.theta_jk(moms["fit"], "Y", M)
            beta = M @ th
            fits[var] = dict(M=M, names=names, theta=th, se=se, beta=beta)
            for nm, a, b in zip(names, th, se):
                coef_rows.append([C.SCORING_ZH[scoring], var, nm, a, b])
        coef_all[scoring] = {v: dict(names=f["names"], theta=f["theta"].tolist(), se=f["se"].tolist(), beta=S.coef_dict(f["beta"])) for v, f in fits.items()}
        # ---------------- 交叉验证（估系数的范围按折号分两半，互相用对方估出的系数）
        cvr = {}
        for var in ("A", "B", "C"):
            M = fits[var]["M"]
            tot_num = tot_n = tot_s1 = 0.0
            for k in (0, 1):
                n0, S10, S20 = moms[f"fit_f{1 - k}"].tot()
                th = S.fit_theta(S._cov(n0, S10, S20), "Y", M)
                beta = M @ th
                u = np.zeros(S.D)
                u[S.CI["Y"]] = 1.0
                for r, b in zip(S.REG, beta):
                    u[S.CI[r]] -= b
                nk, S1k, S2k = moms[f"fit_f{k}"].tot()
                tot_n += nk
                tot_num += float(u @ S2k @ u)
                tot_s1 += float(u @ S1k)
            nF, S1F, S2F = moms["fit"].tot()
            covF = S._cov(nF, S1F, S2F)
            cvr[var] = (tot_num / tot_n - (tot_s1 / tot_n) ** 2) / covF[S.CI["Y"], S.CI["Y"]]
        # ---------------- 方差比表
        naive = S.naive_coef(hp, False)
        naive_g1 = S.naive_coef(hp, True)
        scope_list = (["fit", "fit_f0", "fit_f1", "throne", "throne_e0", "throne_e1", "jade"] + [f"throne_{y}" for y in range(2019, 2025)] + ["jade_2019", "jade_2020"])
        for k in scope_list:
            if totals[k] == 0:
                continue
            nm = T.scope_zh(k)
            if k == "fit_f0":
                nm = "A 指定牌时期 折 0 的对局（折 1 的网络评价）"
            elif k == "fit_f1":
                nm = "A 指定牌时期 折 1 的对局（折 0 的网络评价）"
            r0, s0 = S.ratio_u(moms[k], "Y", S.coef_dict(naive))
            r1, s1_ = S.ratio_u(moms[k], "Y", S.coef_dict(naive_g1))
            row = [nm, C.SCORING_ZH[scoring], totals[k], r0, s0, r1, s1_]
            for var in ("A", "B", "C"):
                r, s = S.ratio_u(moms[k], "Y", S.coef_dict(fits[var]["beta"]))
                row += [r, s]
            row += [cvr["C"] if k == "fit" else float("nan")]
            var_rows.append(row)
        # ---------------- 损失分解（β = 1，与 MS-4 的完整修正并排）
        FULL = comb(["start"], G0, G1, AK, ["ura"])
        for k in ("throne", "throne_e0", "jade"):
            rungs = [("MS-4 完整修正（结果量取真实终局成绩）", "Yf", FULL),
                     ("完整修正，结果量取截断成绩", "Y", FULL),
                     ("去掉开杠之后的节点", "Y", comb(["start"], G0, G1, ["ura"])),
                     ("再去掉里宝", "Y", comb(["start"], G0, G1)),
                     ("再去掉南四局及以后的节点（装作旧格式，系数全取 1）", "Y", comb(["start"], G0)),
                     ("装作旧格式，估出的系数（变体 C）", "Y", S.coef_dict(fits["C"]["beta"])),
                     ("单独去掉里宝（其余完整）", "Y", comb(["start"], G0, G1, AK)),
                     ("单独去掉南四局及以后的节点（其余完整，含开杠之后与里宝）", "Y", comb(["start"], G0, ["ak_draw0", "ak_ind"], ["ura"])),
                     ("南四局及以后不算，再去掉开杠之后的节点（里宝照算）", "Y", comb(["start"], G0, ["ura"])),
                     ("植入错误一：只算不是最后一个小局的节点（系数全取 1，其余照旧）", "Y", {"wrong": 1.0}),
                     ("植入错误二：摸牌项符号取反（起家、配牌、指示牌、摸牌，南四局之前）", "Y",
                      {**comb(["start"], T.CLS_COLS["deal0"], T.CLS_COLS["ind0"]), **{c: -1.0 for c in T.CLS_COLS["draw0"]}})]
            rs = []
            for lab, ycol, a in rungs:
                r, s = S.ratio_u(moms[k], ycol, a)
                rs.append((lab, r, s))
            base_trunc = rs[1][1]
            for i, (lab, r, s) in enumerate(rs):
                ladder_rows.append([T.scope_zh(k), C.SCORING_ZH[scoring], lab, r, s, "" if i == 0 else r - base_trunc])
        # 估出的系数在第 0 组摸牌上的符号检验：变体 C 的 draw0_R 与 draw0_P、deal0_R、ind0_R
        C.note(f"20_step1 {scoring}: 方差比表完成，用时 {time.time() - t0:.0f} 秒", progress=False)
        del moms
    write_csv("var_ratio.csv", ["范围", "计分", "对局数", "方差比：事先定的做法（系数 1，南四局及以后 0）", "标准误", "方差比：第 1 组也取 1", "标准误", "估出的系数 A（每类一个，7 个）", "标准误",
                                "估出的系数 B（每类名次一个加素点一个）", "标准误", "估出的系数 C（13 个全自由）", "标准误", "交叉验证（C，折号互估）"], var_rows)
    write_csv("coef.csv", ["计分", "变体", "参数", "估计", "块刀切标准误"], coef_rows)
    write_csv("ladder.csv", ["范围", "计分", "做法", "方差比", "标准误", "相对“完整修正，结果量取截断成绩”的差"], ladder_rows)
    zrows = zm.rows()
    write_csv("zero_mean.csv", ["范围", "计分", "量", "座位", "来源", "样本数", "均值", "块刀切标准误", "z"], zrows)
    write_csv("zero_mean_summary.csv", ["来源", "座位", "量的类型", "行数", "|z|>3 的比例", "最大 |z|", "z 的标准差"], T.z_summary(zrows))
    plist = list(parts.values())
    write_csv("cells.csv", ["范围", "组", "最小格子大小", "来源", "标量", "节点种类", "角色", "格子数", "节点数", "z 的均值", "z 的标准差", "|z|>3 的比例", "最大 |z|"], T.cell_rows(plist))
    write_csv("adjacent.csv", ["范围", "相邻对数", "相邻乘积的均值", "z"], T.adj_rows(plist))
    write_csv("counts.csv", ["范围", "对局数", "类别", "组", "算进去的节点数", "因开杠略去的节点数"], T.count_rows(plist))
    with open(C.run_dir() / "coef_A.json", "w", encoding="utf-8") as f:
        json.dump(coef_all, f, ensure_ascii=False, indent=1)
    C.note(f"20_step1 表已写入 {OUT}，用时 {time.time() - t0:.0f} 秒", progress=False)
    if progress_tables:
        write_progress(var_rows, coef_rows, ladder_rows, T.z_summary(zrows), zrows)
    elif zero_only:
        write_progress_zero(zrows)
    # 标准输出一份摘要
    print("方差比")
    for r in var_rows:
        print(f"  {r[0]:<40s}{r[1]:<10s} n={r[2]:>9d} 事先定 {r[3]:.4f}±{r[4]:.4f}  第1组也取1 {r[5]:.4f}  A {r[7]:.4f}  B {r[9]:.4f}  C {r[11]:.4f}±{r[12]:.4f}  CV {r[13]:.4f}")
    print("损失分解")
    for r in ladder_rows:
        if r[0] in ("王座之间 全部", "玉之间 A"):
            print(f"  {r[0]:<12s}{r[1]:<10s}{r[2]:<60s} {r[3]:.4f}±{r[4]:.4f}")
    print("零均值检验 z 的汇总")
    for r in T.z_summary(zrows):
        print("  ", r)
    return parts, sc, coef_all


if __name__ == "__main__":
    sys.exit(0 if main(progress_tables="--no-progress-tables" not in sys.argv and "--zero-only" not in sys.argv, zero_only="--zero-only" in sys.argv) else 1)
