"""IND-4 第二步：预计接下来的水平（向前看回归）与 IND-1 做法 2、3b 的并排检验。

行 = IND-1 的截断点格子里的 (账号, 截断点 N)（王座之间 N = 200…3000 每 200，K = 100；玉之间抽样 N = 100…650，K = 25 与 100 个抽到的半庄）；
特征只用前 N 个半庄：窗口水平的后验均值（P0 只用成绩记录、P1 加打法 S₀、P2 加合成分 S，整段窗口；“r”版再加“最近 W 个的后验均值 − 整段的后验均值”），
或原始特征（R0：整段得分平均；R1：加 S₀ 的窗口平均；R2：加 S 的窗口平均）。结果 = 其后紧接着 K 个半庄的修正后平均。
回归：系数随记录长度变（u = log N 的多项式），各截断点内去均值后合并估，残差方差沿 u 平滑；折 f 的账号用折 1 − f 的账号估的回归（p_next.py）。
IND-1 做法 2、3b = slope.collect 的批量后验（玉之间 IND-1d 的过渡做法 v3/co_e4_jade.npz；王座之间 params_v4.json 现算并带做法 3b，v7_40a 缓存）。
检验（通过线事先写定，同第一步）：合并行的 80%、95% 覆盖与名义相差不超过 3 个百分点；斜率的 95% 区间含 1；两人比较的校准在 2 个标准误内；与 IND-1 的配对均方误差差（账号重抽样 200 次）。
用法：v7_run.sh v7_40_next_level.py [throne] [jade]
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import p_fwd as FW
from riichiskill.ms.ind import p_next as PN
from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_tests as PT
from riichiskill.ms.ind import w_pop as PP

B = 200
SEED = 20261219
KLIST = {"throne": (100,), "jade": (25, 100)}
LABS = ("whole", "w1000", "w500")
WLAB = PT.WLAB
CNX = {"ind1_2": "IND-1 做法 2", "ind1_3b": "IND-1 做法 3b", "reg_P0": "回归 P0（成绩的后验均值）", "reg_P1": "回归 P1（加 S₀ 的后验均值）", "reg_P2": "回归 P2（加 S 的后验均值）", "reg_P2t": "回归 P2t（加技术分的后验均值）", "reg_P3": "回归 P3（S₀ 整段 + 早期技术分段的 S）",
       "reg_R0": "回归 R0（原始：得分平均）", "reg_R1": "回归 R1（原始：加 S₀）", "reg_R2": "回归 R2（原始：加 S）", "reg_prod": "回归（成品取法：有 S 用 P2；记录长于技术分段且早期有技术分用 P3；否则 P1）",
       }
for _rr in ("500", "1000"):
    for _b in ("P0", "P1"):
        CNX[f"reg_{_b}r{_rr}"] = f"回归 {_b} + 最近 {_rr} 个的后验均值 − 整段"
PT.CN.update(CNX)

HEAD = ["| 行集 | 预测者 | 行数 | 80% 覆盖 | 95% 覆盖 | 斜率 [95%] | 通过 | 预测对象的后验标准差（平均） | 标准差比值（对 IND-1 做法 2） | 均方误差差（IND-1 做法 2 − 本行）[95%] | 均方误差差（IND-1 做法 3b − 本行）[95%] |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]


def build_rows(room, K, rec, P, co):
    """co 的每一行（IND-1 的 (账号, 截断点)）配上各预测者的特征与后验；缺的是 nan。"""
    n = len(co["N"])
    key = co["a"].astype(np.int64) * 100000 + co["N"].astype(np.int64)
    order = np.argsort(key)
    ks = key[order]

    def locate(a, N):
        kk = a.astype(np.int64) * 100000 + int(N)
        j = np.searchsorted(ks, kk)
        assert (ks[np.minimum(j, n - 1)] == kk).all()
        return order[j]

    R = dict(a=co["a"], N=co["N"].astype(float), band=co["band"], fold=rec.fold[co["a"]], o=co[f"o{K}"].astype(float))
    s2f = P["s2f"]
    R["s2"] = np.where(R["fold"] == 0, s2f["1"], s2f["0"])
    R["m2"], R["d2"], R["n2"] = co["m2"], co["d2"], (1.0 + co["f"]) * co["s2T2"] / K
    R["m3"], R["d3"], R["n3"], R["has3"] = co["m3"], co["d3"], (1.0 + co["f"]) * co["s2T3"] / K, co["has3"] == 1
    nan = lambda: np.full(n, np.nan)
    for lab in LABS:
        for c in ("mres", "dres", "mS0", "dS0"):
            R[f"{c}_{lab}"] = nan()
    for c in ("mS_whole", "dS_whole", "xraw", "S0raw", "Sraw", "mS_early", "mT_whole", "dT_whole"):
        R[c] = nan()
    for tech_eval in (False, True):
        for lab, N, r in FW.fwd_cells(rec, room, co, K, P, tech_eval, LABS):
            j = locate(r["aidx"], N)
            if not tech_eval:
                R[f"mres_{lab}"][j], R[f"dres_{lab}"][j] = r["m"]["results"], r["d"]["results"]
                R[f"mS0_{lab}"][j], R[f"dS0_{lab}"][j] = r["m"]["S0"], r["d"]["S0"]
                if lab == "whole":
                    R["xraw"][j], R["S0raw"][j] = r["raw"]["x"], r["raw"]["S0"]
            elif lab == "whole":
                R["mS_whole"][j], R["dS_whole"][j], R["Sraw"][j] = r["m"]["S"], r["d"]["S"], r["raw"]["S"]
                R["mT_whole"][j], R["dT_whole"][j] = r["m"]["tech"], r["d"]["tech"]
    E = P4.TECH_MAX[room]                                   # 技术分覆盖的前 E 个半庄：早期技术分段的 S 后验（只用前 E 个半庄，窗口 = 这一段整段）
    if E < float(np.nanmax(R["N"])):                        # 扩展覆盖已覆盖到最长截断点时没有“记录长于技术分段”的行
        acc_e = np.flatnonzero((rec.G >= E) & (rec.cnt_tech >= E))
        r_e = FW.fwd_group(rec, room, "whole", E, acc_e, P, K, True)
        if r_e is not None:
            me = np.full(rec.n_acc, np.nan)
            me[r_e["aidx"]] = r_e["m"]["S"]
            R["mS_early"] = np.where(R["N"] > E, me[R["a"]], np.nan)
    for lab in ("w1000", "w500"):
        R[f"rres_{lab}"] = R[f"mres_{lab}"] - R["mres_whole"]
        R[f"rS0_{lab}"] = R[f"mS0_{lab}"] - R["mS0_whole"]
    return R


VARS = {"P0": ["mres_whole"], "P1": ["mS0_whole"], "P2": ["mS_whole"], "P2t": ["mT_whole"], "P3": ["mS0_whole", "mS_early"], "R0": ["xraw"], "R1": ["xraw", "S0raw"], "R2": ["xraw", "Sraw"]}


def fit_variant(R, cols, K, s2f, lo, hi):
    X = np.column_stack([R[c] for c in cols])
    s2K = {0: s2f["1"] / K, 1: s2f["0"] / K}
    return PN.crossfit(R["N"], X, R["o"], R["fold"], s2K, lo, hi)


def make_rows(R, sel, preds, ref_noise):
    """一个截断点格子（行掩码 sel）里各预测者的 (m, d, noise)。preds[name] = dict(m, d)（回归：d = 对真实水平的预测标准差）；IND-1 另带噪声。"""
    rows = dict(aidx=R["a"][sel], y=R["o"][sel], m={}, d={}, noise={})
    for nm, p in preds.items():
        rows["m"][nm], rows["d"][nm] = p["m"][sel], p["d"][sel]
        rows["noise"][nm] = p["noise"][sel] if "noise" in p else ref_noise[sel]
    return rows


def run_set(R, mask, preds, names, Wb, ref_noise, by_class=None):
    """mask 内按截断点 N 分格，一个 Collector（可选 by_class：函数 N → 类名，再按类各一个）。返回 {类名: Collector}。"""
    cols = {}
    for N in np.unique(R["N"][mask]):
        sel = mask & (R["N"] == N)
        if sel.sum() < 40:
            continue
        cl = ["all"] + ([by_class(N)] if by_class else [])
        rows = make_rows(R, sel, {n: preds[n] for n in names}, ref_noise)
        for c in cl:
            col = cols.setdefault(c, PT.Collector(names, B, calib=True))
            col.start_cell()
            col.add(rows, Wb)
            col.end_cell(dict(N=int(N), w=int(N), n_acc=int(sel.sum())))
    return cols


def tab(col, names, ref, label):
    pooled = col.pooled()
    pr = col.pair
    L = []
    for n in names:
        p = pooled[n]
        sd = pr.sd(n)[0]
        r2 = "—" if n == ref else PT.f3(pr.ratio(n, ref))
        d2 = "—" if n == ref else PT.f3(pr.diff(ref, n), 2)
        d3 = PT.f3(pr.diff("ind1_3b", n), 2) if ("ind1_3b" in names and n != "ind1_3b") else "—"
        L.append(f"| {label} | {CNX[n]} | {p['n']:,.0f} | {p['cov80']:.1%} | {p['cov95']:.1%} | {PT.f3((p['slope'], p['slope_lo'], p['slope_hi']))} | {'是' if p['ok'] else '否'} | {sd:.3f} | {r2} | {d2} | {d3} |")
    return L


def summ(col, names, ref):
    pooled = col.pooled()
    pr = col.pair
    out = {}
    for n in names:
        p = pooled[n]
        out[n] = dict(n=float(p["n"]), cov80=p["cov80"], cov95=p["cov95"], slope=[p["slope"], p["slope_lo"], p["slope_hi"]], ok=bool(p["ok"]), sd=pr.sd(n)[0], mse=list(pr.mse(n)))
        if n != ref:
            out[n]["diff_ref"] = list(pr.diff(ref, n))
            out[n]["ratio_ref"] = list(pr.ratio(n, ref))
        if "ind1_3b" in names and n != "ind1_3b":
            out[n]["diff_3b"] = list(pr.diff("ind1_3b", n))
    return out


def main():
    t0 = time.time()
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    for room in rooms:
        P = PT.load_context(room)
        rec = P["rec"]
        Wb = PP.weight_matrix(rec, B, SEED)[:, 3:]
        rng = np.random.default_rng(SEED)
        co = FW.clean_co(room, np.load(P4.RUN / "co_throne_v4_tech.npz") if room == "throne" else FW.load_co(room), rec.bad_acc)
        co = {k: np.asarray(v) for k, v in co.items()}
        unit = "抽到的半庄" if room == "jade" else "半庄"
        P4.note(f"[v7_40] {room}：账号 {rec.n_acc:,}；IND-1 行 {len(co['N']):,} {P4.rss_mb()}", progress=False)
        summary, params_out, csv = [], {}, []
        for K in KLIST[room]:
            R = build_rows(room, K, rec, P, co)
            good = np.isfinite(R["o"]) & np.isfinite(R["mres_whole"]) & np.isfinite(R["mS0_whole"]) & np.isfinite(R["m2"]) & np.isfinite(R["m3"])
            lo, hi = float(R["N"][good].min()), float(R["N"][good].max())
            s2f = P["s2f"]
            preds = {"ind1_2": dict(m=R["m2"], d=R["d2"], noise=R["n2"]), "ind1_3b": dict(m=R["m3"], d=R["d3"], noise=R["n3"])}
            fits = {}
            for nm, cols in VARS.items():
                m, sr, sl, pars = fit_variant(R, cols, K, s2f, lo, hi)
                preds[f"reg_{nm}"] = dict(m=m, d=sl)
                fits[nm] = dict(cols=cols, pars=pars)
            # 最近 − 整段 的版本（N ≥ 窗口 + 20 的行）
            for wl, rr in (("w500", "500"), ("w1000", "1000")):
                for base, key in (("P0", "rres"), ("P1", "rS0")):
                    cols = VARS[base] + [f"{key}_{wl}"]
                    m, sr, sl, pars = fit_variant(R, cols, K, s2f, lo, hi)
                    preds[f"reg_{base}r{rr}"] = dict(m=m, d=sl)
                    fits[f"{base}r{rr}"] = dict(cols=cols, pars=pars)
            hasS = np.isfinite(R["mS_whole"])
            hasE = np.isfinite(R["mS_early"]) & np.isfinite(preds["reg_P3"]["m"]) & ~hasS
            noiseK = R["s2"] / K
            long_n = FW.LONG_N[room]
            cls = lambda N: "long" if N >= long_n else "short"
            lines = []
            res_all = {}
            # (B) 有 S 的行（技术分齐全）：先做，因为成品取 S（P2）还是只用技术分（P2t）由这里的配对检验定
            maskB = good & np.isfinite(preds["reg_P0"]["m"]) & np.isfinite(preds["reg_P1"]["m"]) & hasS & np.isfinite(preds["reg_P2"]["m"]) & np.isfinite(preds["reg_P2t"]["m"]) & np.isfinite(preds["reg_R2"]["m"])
            namesB = ["ind1_2", "ind1_3b", "reg_P0", "reg_P1", "reg_P2", "reg_P2t", "reg_R0", "reg_R1", "reg_R2"]
            ext_on = bool(P4.ext_tag(room))
            clsB = (lambda N: "orig" if N <= P4.TECH_MAX_ORIG[room] else "ext") if ext_on else None      # 扩展覆盖：原覆盖档（N ≤ 原表覆盖长度）与新档分开合并
            colsB = run_set(R, maskB, preds, namesB, Wb, noiseK, clsB)
            # 规则（第二步“用更准的”）：向前看回归里，同一批行（有 S 的全部行，原覆盖档与新档合在一起）上均方误差差（P2t − P2）的 95% 区间下端 > 0 才用 S（P2），否则用技术分（P2t）；
            # 原覆盖档与新档各自的行只列出来作参考（新档只有 1,820 行、几百个账号，单独看区间很宽）；没有扩展覆盖时（原覆盖的第一遍）沿用第一步的取舍
            dB = {c: col.pair.diff("reg_P2t", "reg_P2") for c, col in colsB.items()}
            if ext_on:
                use_S_next = bool(dB["all"][1] > 0)
            else:
                use_S_next = P4.use_S(room)
            nmT = "reg_P2" if use_S_next else "reg_P2t"
            prod_m = np.where(hasS, preds[nmT]["m"], np.where(hasE, preds["reg_P3"]["m"], preds["reg_P1"]["m"]))
            prod_d = np.where(hasS, preds[nmT]["d"], np.where(hasE, preds["reg_P3"]["d"], preds["reg_P1"]["d"]))
            preds["reg_prod"] = dict(m=prod_m, d=prod_d)
            linesB = []
            for c, col in colsB.items():
                labB = "有 S 的行（前 N 个半庄技术分齐全）" + {"all": "", "orig": f"，原覆盖档（N ≤ {P4.TECH_MAX_ORIG[room]}）", "ext": "，新档"}[c]
                linesB += tab(col, namesB, "ind1_2", labB)
                linesB.append(f"| {labB} | 回归 P2（S）对 P2t（技术分）：均方误差差（P2t − P2，> 0 表示 S 更准） | | | | | | | | {PT.f3(dB[c], 2)} | |")
                summary.append(dict(room=room, K=K, rowset=("B_tech" if not ext_on else f"B_{c}"), n_cells=len(col.cells), pred=summ(col, namesB, "ind1_2"), p2t_minus_p2=list(dB[c])))
                PT.cell_csv(csv, room, f"next_K{K}_B", "forward", "prod", c, col, namesB)
            calB = colsB["all"].calibration(Wb, rng) if "all" in colsB else {}
            # (A) 全部行
            maskA = good & np.isfinite(preds["reg_P0"]["m"]) & np.isfinite(preds["reg_P1"]["m"]) & np.isfinite(prod_m)
            namesA = ["ind1_2", "ind1_3b", "reg_P0", "reg_P1", "reg_prod", "reg_R0", "reg_R1"]
            colsA = run_set(R, maskA, preds, namesA, Wb, noiseK, cls)
            for c, col in colsA.items():
                wl = {"all": "全部行", "short": f"全部行，短记录（N < {long_n}）", "long": f"全部行，长记录（N ≥ {long_n}）"}[c]
                lines += tab(col, namesA, "ind1_2", wl)
                summary.append(dict(room=room, K=K, rowset=f"A_{c}", n_cells=len(col.cells), **{"pred": summ(col, namesA, "ind1_2")}))
                PT.cell_csv(csv, room, f"next_K{K}_A", "forward", "prod", c, col, namesA)
            calA = colsA["all"].calibration(Wb, rng)
            lines += linesB
            # (D) 记录长于技术分段、早期技术分齐全的行：P3 对 IND-1 做法 3b
            maskD = maskA & hasE
            namesD = ["ind1_2", "ind1_3b", "reg_P0", "reg_P1", "reg_P3"]
            colsD = run_set(R, maskD, preds, namesD, Wb, noiseK, cls)
            for c, col in colsD.items():
                lab = "记录长于技术分段、早期技术分齐全的行" + {"all": "", "short": "，短记录", "long": "，长记录"}[c]
                lines += tab(col, namesD, "ind1_2", lab)
                summary.append(dict(room=room, K=K, rowset=f"D_{c}", n_cells=len(col.cells), pred=summ(col, namesD, "ind1_2")))
                PT.cell_csv(csv, room, f"next_K{K}_D", "forward", "prod", c, col, namesD)
            calD = colsD["all"].calibration(Wb, rng) if "all" in colsD else {}
            # (C) 最近 − 整段 的版本
            linesC, calC = [], {}
            for wl, rr in (("w500", "500"), ("w1000", "1000")):
                maskC = maskA & np.isfinite(preds[f"reg_P0r{rr}"]["m"]) & np.isfinite(preds[f"reg_P1r{rr}"]["m"])
                namesC = ["ind1_2", "ind1_3b", "reg_P0", f"reg_P0r{rr}", "reg_P1", f"reg_P1r{rr}"]
                colsC = run_set(R, maskC, preds, namesC, Wb, noiseK, cls)
                for c, col in colsC.items():
                    lab = f"最近 {rr} 个（等价）的版本，" + {"all": "全部行", "short": "短记录", "long": "长记录"}[c]
                    linesC += tab(col, namesC, "ind1_2", lab)
                    gain = {b: list(col.pair.diff(f"reg_{b}", f"reg_{b}r{rr}")) for b in ("P0", "P1")}          # 均方误差差（不加 − 加“最近 − 整段”）：> 0 表示加了更准
                    summary.append(dict(room=room, K=K, rowset=f"C_{rr}_{c}", n_cells=len(col.cells), pred=summ(col, namesC, "ind1_2"), rec_gain=gain))
                    if c == "all":
                        calC[rr] = (col.calibration(Wb, rng), namesC)
            hd = (f"行 = IND-1 截断点格子里前 N 个半庄的账号（单位 = {unit}），结果 = 其后紧接着 {K} 个{unit}的修正后平均；回归两折交叉、系数随记录长度变（u = log N 的多项式，次数留一格交叉验证选）；"
                  f"预测对象的后验标准差 = √(残差方差 − s²/K)；IND-1 做法的预测标准差 = √(后验方差 + (1+f)·s²/K)；均方误差差 > 0 表示本行比参照更准（账号重抽样 {B} 次的 95% 区间）；"
                  f"通过 = 合并行的 80%、95% 覆盖与名义相差不超过 3 个百分点且斜率的 95% 区间含 1。")
            xt = P4.ext_title(room)
            if xt:
                hd += (f"扩展覆盖：技术分覆盖到 N = {P4.TECH_MAX[room]}，“有 S 的行”分原覆盖档（N ≤ {P4.TECH_MAX_ORIG[room]}）与新档两类；成品取法在技术分齐全的整段窗口用 "
                       + ("S（P2）：有 S 的全部行上均方误差差（P2t − P2）的 95% 区间下端 > 0（原覆盖档与新档各自的行列在表里作参考）。" if use_S_next else "技术分（P2t）：有 S 的全部行上均方误差差（P2t − P2）的 95% 区间下端没有 > 0。"))
                if use_S_next and not all(dB[c][1] > 0 for c in ("orig", "ext") if c in dB):
                    hd += "说明：这条规则的第一版是原覆盖档与新档各自的下端都 > 0；新档单独的区间含 0（新档只有 1,820 行），按第一版会取技术分（P2t）；看到新档的区间之后改成在全部行上判定。两版用到的数都在表里。"
            P4.block(f"第二步 预计接下来的水平 {P4.ROOM_NAME[room]}{xt} K = {K}：并排检验", [hd] + HEAD + lines)
            P4.block(f"第二步 预计接下来的水平 {P4.ROOM_NAME[room]}{xt} K = {K}：最近 − 整段 版本", HEAD + linesC)
            L = []
            for nm_, cal, names_ in [("全部行", calA, namesA), ("有 S 的行", calB, namesB), ("早期有技术分的长记录行", calD, namesD)] + [(f"最近 {rr} 的版本", c_[0], c_[1]) for rr, c_ in calC.items()]:
                L += PT.cal_lines(cal, names_, nm_)
            P4.block(f"第二步 预计接下来的水平 {P4.ROOM_NAME[room]}{xt} K = {K}：两人比较的校准", ["每格内随机配对（只取预测较高的一方在前）；预测 = 各预测者自己的后验。"] + PT.CAL_HEAD + L)
            params_out[str(K)] = dict(lo=lo, hi=hi, use_S_next=bool(use_S_next), s2K={"0": s2f["0"] / K, "1": s2f["1"] / K, "all": s2f["all"] / K}, fits={nm: dict(cols=v["cols"], by_fold={str(f): par for f, par in v["pars"].items()}) for nm, v in fits.items()})
            print(room, f"K={K} 完成", round(time.time() - t0), "秒", P4.rss_mb(), flush=True)
            del R
        tg = P4.ext_tag(room)
        P4.write_csv(P4.results_dir() / f"test_next_{room}{tg}.csv", csv)
        (P4.run_dir("step2") / f"summary_next_{room}{tg}.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        (P4.run_dir("step2") / f"next_fits_{room}{tg}.json").write_text(json.dumps(params_out, ensure_ascii=False), encoding="utf-8")
        del P, Wb
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
