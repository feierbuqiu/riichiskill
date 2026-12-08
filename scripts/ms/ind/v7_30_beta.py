"""IND-4 第一步：合成分的系数。每个房间、每个变体（S = 技术分 + 打法特征；S₀ = 只用打法特征）：
  向前看的岭回归（前 N 个半庄的特征 → 其后每个半庄修正后得分的平均，权重 = 其后半庄数），系数按“窗口长度档”逐档估，以及“全体”估（各档的行叠在一起）；
  各按三种账号集估：全部账号、折 0 的账号、折 1 的账号（折 f 的账号评价时用折 1 − f 的系数）。
  “哪种稳”的判定（事先写定）：按账号折交叉（折 f 的账号用折 1 − f 估的系数预测），逐档比较预测的可预测方差 V（DEC-5 的统计量，账号泊松重抽样 300 次的成对差区间）；
  逐档估的系数只有在“至少一半的档上 V 比全体系数高且区间不含 0，并且没有一档比全体系数低且区间不含 0”时才用，否则用全体系数（更稳）。
输出 ~/riichiskill/ms/runs/ind4/syn/coefs_<房间>_<变体>.json、results/ind4/coefs_*.csv 与进度表。
用法：v7_run.sh v7_30_beta.py [throne] [jade]
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_syn as SY
from riichiskill.ms.ind import p_util as U

B = 300
BINS = {"throne": [200, 500, 1000, 1500, 2000, 3000], "jade": [26, 39, 65, 130, 195, 260, 390, 650]}
SEED = 20261215


def tau2_of(v, s2, N):
    v = np.asarray(v, np.float64)
    return (v + np.sqrt(v ** 2 + 4.0 * v * s2 / N)) / 2.0


def fit_set(rec, gm, variant, bins, log):
    """三种账号集 × (逐档, 全体) 的系数。"""
    fits = {}
    rows = {}
    for N in bins:
        rows[N] = SY.training_rows(rec, N, variant, gm)
        log(f"    {variant} N={N}：回归行 {len(rows[N]['y']):,} 个账号")
    for fk in ("all", "0", "1"):
        fits[fk] = {}
        sel = {N: (np.ones(len(rows[N]["ids"]), bool) if fk == "all" else rec.fold[rows[N]["ids"]] == int(fk)) for N in bins}
        for N in bins:
            r, m = rows[N], sel[N]
            if m.sum() < 60:
                continue
            pen = SY.pen_vec(variant, r["F"].shape[1])
            ft = SY.fit_beta(r["F"][m], r["y"][m], r["w"][m], pen, seed=SEED + N)
            fits[fk][str(N)] = dict(coef=[float(x) for x in ft["coef"]], mu=[float(x) for x in ft["mu"]], lam=ft["lam"], n=ft["n"])
        Fs = np.concatenate([rows[N]["F"][sel[N]] for N in bins if sel[N].sum() >= 60])
        ys = np.concatenate([rows[N]["y"][sel[N]] for N in bins if sel[N].sum() >= 60])
        ws = np.concatenate([rows[N]["w"][sel[N]] for N in bins if sel[N].sum() >= 60])
        gs = np.concatenate([rows[N]["ids"][sel[N]] for N in bins if sel[N].sum() >= 60])
        pen = SY.pen_vec(variant, Fs.shape[1])
        ft = SY.fit_beta(Fs, ys, ws, pen, seed=SEED + 99, groups=gs)
        fits[fk]["global"] = dict(coef=[float(x) for x in ft["coef"]], mu=[float(x) for x in ft["mu"]], lam=ft["lam"], n=ft["n"])
    return fits, rows


def crossfit_compare(rec, rows, fits, variant, bins, s2):
    """逐档：按折交叉的预测（折 f 的账号用折 1 − f 估的系数），逐档系数 vs 全体系数的 V、占真实差距的比例与成对差。"""
    out = []
    for N in bins:
        r = rows[N]
        if str(N) not in fits["0"] or str(N) not in fits["1"]:
            continue
        fold = rec.fold[r["ids"]]
        pb = np.zeros(len(r["y"]))
        pg = np.zeros(len(r["y"]))
        for f in (0, 1):
            m = fold == f
            c_b = fits[str(1 - f)][str(N)]
            c_g = fits[str(1 - f)]["global"]
            pb[m] = (r["F"][m] - np.asarray(c_b["mu"])) @ np.asarray(c_b["coef"])
            pg[m] = (r["F"][m] - np.asarray(c_g["mu"])) @ np.asarray(c_g["coef"])
        y, w = r["y"], r["w"]
        W = U.poisson_weights(len(y), B, SEED + N)
        recx = rec.seg(r["ids"], 0, N)["x"]
        v_rec = U.v_cols(recx, y, w, W)
        v_b, v_g = U.v_cols(pb, y, w, W), U.v_cols(pg, y, w, W)
        t2 = tau2_of(v_rec, s2, N)
        d = dict(N=N, n=len(y), later=int(w.sum()), tau2=float(t2[0]), V_rec=U.ci(v_rec), V_bin=U.ci(v_b), V_glob=U.ci(v_g), dV=U.ci(v_b - v_g),
                 share_bin=U.ci(v_b / t2), share_glob=U.ci(v_g / t2), slope_bin=U.ci(U.slope_cols(pb, y, w, W)), slope_glob=U.ci(U.slope_cols(pg, y, w, W)))
        if variant == "S":
            tech = r["F"][:, 0]
            v_t = U.v_cols(tech, y, w, W)
            d["V_tech"] = U.ci(v_t)
            d["share_tech"] = U.ci(v_t / t2)
            d["ratio_glob"] = U.ci(v_g / v_t)
            d["ratio_bin"] = U.ci(v_b / v_t)
        out.append(d)
    return out


def decide(cmp_rows) -> str:
    better = sum(1 for d in cmp_rows if d["dV"][1] > 0)
    worse = sum(1 for d in cmp_rows if d["dV"][2] < 0)
    need = int(np.ceil(len(cmp_rows) / 2))
    return "bin" if (better >= need and worse == 0) else "global"


def main():
    t0 = time.time()
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    log = lambda s: P4.note("[v7_30] " + s, progress=False)
    for room in rooms:
        outdir = P4.syn_dir(room)                      # 扩展技术分就绪 → syn_ext（扩展覆盖的系数）；否则 syn
        rec = SY.PRec(room, with_tech=True)
        gm = SY.group_offsets(rec)
        log(f"{room}：账号 {rec.n_acc:,}，半庄 {rec.n_row:,}，组偏移 {gm}，技术分来源 {rec.tech_source}，S 的记录长度档最长 {P4.TECH_MAX[room]} {P4.rss_mb()}")
        a, z = rec.start, rec.start + rec.G
        s2_acc = (rec.cs2[z] - rec.cs2[a] - (rec.cs0[z] - rec.cs0[a]) ** 2 / rec.G) / np.maximum(rec.G - 1.0, 1.0)
        for variant in ("S", "S0"):
            bins = [N for N in BINS[room] if variant == "S0" or N <= P4.TECH_MAX[room]]
            fits, rows = fit_set(rec, gm, variant, bins, log)
            s2 = float(s2_acc[rec.G >= min(bins) + 1].mean())
            cmp_rows = crossfit_compare(rec, rows, fits, variant, bins, s2)
            mode = decide(cmp_rows)
            d = dict(room=room, variant=variant, bins=bins, mode=mode, fits=fits, group_offsets={str(k): v for k, v in gm.items()}, s2=s2,
                     features=(["tech"] if variant == "S" else []) + [f"z{j}" for j in range(26)], created=time.strftime("%Y-%m-%d %H:%M:%S"))
            (outdir / f"coefs_{room}_{variant}.json").write_text(json.dumps(d), encoding="utf-8")
            hd = ["| N | 账号 | V 只用成绩记录 | " + ("V 只用技术分 | " if variant == "S" else "") + "V 逐档系数 [95%] | V 全体系数 [95%] | 差（逐档 − 全体）[95%] | 占真实差距 逐档 / 全体 | 斜率 逐档 / 全体 |" + (" 对技术分的 V 之比 逐档 / 全体 |" if variant == "S" else ""),
                  "|---|---|---|" + ("---|" if variant == "S" else "") + "---|---|---|---|---|" + ("---|" if variant == "S" else "")]
            fv = lambda t, dd=2: f"{t[0]:.{dd}f} [{t[1]:.{dd}f}, {t[2]:.{dd}f}]"
            for x in cmp_rows:
                hd.append(f"| {x['N']} | {x['n']:,} | {x['V_rec'][0]:.2f} | " + (f"{x['V_tech'][0]:.2f} | " if variant == "S" else "") + f"{fv(x['V_bin'])} | {fv(x['V_glob'])} | {fv(x['dV'])} | "
                          f"{x['share_bin'][0]:.1%} / {x['share_glob'][0]:.1%} | {x['slope_bin'][0]:.2f} / {x['slope_glob'][0]:.2f} |"
                          + (f" {x['ratio_bin'][0]:.3f} / {x['ratio_glob'][0]:.3f} [{x['ratio_glob'][1]:.3f}, {x['ratio_glob'][2]:.3f}] |" if variant == "S" else ""))
            hd.append(f"判定：逐档系数在 {sum(1 for x in cmp_rows if x['dV'][1] > 0)} 档上显著更好、在 {sum(1 for x in cmp_rows if x['dV'][2] < 0)} 档上显著更差（共 {len(cmp_rows)} 档）→ 用 {'逐档系数' if mode == 'bin' else '全体系数（各档的行叠在一起估）'}。")
            P4.block(f"第一步 合成分的系数 {P4.ROOM_NAME[room]} {'S（技术分 + 打法）' if variant == 'S' else 'S₀（只用打法）'}：逐档系数与全体系数按折交叉的比较", [
                f"每档：账号打满 N+1 个半庄{'且前 N 个都有技术分' if variant == 'S' else ''}；特征只用前 N 个半庄（两半平均的 z 与技术分）；结果 = 其后每个半庄修正后得分的平均，权重 = 其后半庄数；"
                f"折 f 的账号用折 1 − f 估的系数预测；V = 可预测部分的方差；占真实差距 = V ÷ τ²（τ² 由只用成绩记录的 V 反推，s² = {s2:.0f}）；账号重抽样 {B} 次。"] + hd)
            rowsv = []
            for fk in ("all",):
                for key, f in fits[fk].items():
                    names = d["features"]
                    for nm, cf in zip(names, f["coef"]):
                        rowsv.append(dict(room=room, variant=variant, key=key, feature=nm, coef=cf, n_acc=f["n"], lam=f["lam"]))
            P4.write_csv(P4.results_dir() / f"coefs_{room}_{variant}.csv", rowsv)
            del rows, fits
            log(f"{room} {variant} 完成：mode = {mode}（{time.time() - t0:.0f} 秒）{P4.rss_mb()}")
        del rec
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
