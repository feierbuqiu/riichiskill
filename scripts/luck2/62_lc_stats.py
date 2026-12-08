"""VAL-3a 学习曲线的统计：每个模型在 main 评价期（2023–2024）上的摸牌项方差比（β = 1，不做缩放，各点之间可直接比较）与外推。

用法：run.sh 62_lc_stats.py [--set main] [--data-tags LC_d125,LC_d250,LC_d500,L3:LC_L3] [--size-tags LC_small,LC_d250,LC_large] [--extra-tags L2s:LC_L2s]
输入：corr/<标签>_<集合>_eval_<年>.npz（51_apply3.py 的输出）、nets/<标签>/<集合>/draw_curve.json（41_train3.py 的输出：参数量、训练样本数、验证 R2）。
输出：results/luck_big/LC/learning_curve_<集合>.csv 与 learning_curve_extrapolation_<集合>.csv，并打印。
外推只给数字：对“数据量”与“可训练参数量”（候选头；类别分支冻结，不计）的对数做最小二乘直线（全部点；最后两点的斜率），报告数据加倍、
可训练参数量乘 4 时摸牌项方差比的变化量。--extra-tags 给的网络只作对照行（系列“对照”），不参与外推。
"""
import argparse
import csv
import json

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2 import stats as S


def curve_info(tag: str, set_name: str) -> dict:
    p = C.run_dir("nets", tag, set_name) / "draw_curve.json"
    with open(p, encoding="utf-8") as f:
        j = json.load(f)
    if "val_gain" in j["curve"][0] and (j.get("select") == "gain" or j.get("loss") == "direct"):
        best = max(j["curve"], key=lambda r: r["val_gain"])
    else:
        best = min(j["curve"], key=lambda r: r["val_mse"])
    return dict(params=j["params"], params_trainable=j.get("params_trainable", j["params"]), n_train=j["n_train"], epochs=len(j["curve"]),
                best_epoch=best["epoch"], val_r2=best["val_r2"], train_seconds=j["train_seconds"], frac=j.get("frac", 1.0), size=j.get("size", ""),
                val_gain=best.get("val_gain"))


def draw_ratio(tag: str, set_name: str, years: list, eval_tag: str | None = None):
    cfg = C.SETS[set_name]
    betas1 = {(c, m): 1.0 for c in S.CATS for m in S.W}
    res = S.evaluate(f"{eval_tag or tag}_{set_name}_eval", years, cfg["G"], "all", betas1)
    rows = {(r[0], r[1]): r for r in S.variance_rows(res, betas1)}
    d = rows[("平均顺位", "摸牌")]
    t = rows[("平均顺位", "节点四类合计")]
    return dict(raw=d[2], draw=d[5], draw_se=d[6], nodes=t[5], nodes_se=t[6], ng=res["ng"])


def fit_line(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(a), float(b)


def extrapolate(rows, key, name, factor, out, upto=None, measured=None):
    """rows 按 key 的对数从小到大取前 upto 个点（默认全部）做外推：全部点的最小二乘直线、最后两点的斜率，各给出再乘 factor 时的变化量与外推值；
    measured 给定时（外推目标已经实测）把实测值与两种外推值的差一并写入 out 的后两列。"""
    x = np.log2([r[key] for r in rows])
    y = np.array([r["draw"] for r in rows])
    order = np.argsort(x)
    x, y = x[order], y[order]
    if upto is not None:
        x, y = x[:upto], y[:upto]
    a_all, b_all = fit_line(x, y)
    a_last = float((y[-1] - y[-2]) / (x[-1] - x[-2]))
    step = np.log2(factor)
    out.append([name, f"{factor:g}", len(x), float(y[-1]), a_all * step, float(y[-1] + a_all * step), a_last * step,
                float(y[-1] + a_last * step), measured])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="main")
    ap.add_argument("--data-tags", default="LC_d125,LC_d250,LC_d500,L3")
    ap.add_argument("--size-tags", default="LC_small,LC_d250,LC_large", help="模型规模系列（25% 数据）")
    ap.add_argument("--size100-tags", default="", help="模型规模系列（100% 数据）：网络目录名:评价结果标签，逗号分隔")
    ap.add_argument("--extra-tags", default="", help="对照行（网络目录名:评价结果标签，逗号分隔），不参与外推")
    ap.add_argument("--years", default="2023", help="评价的年份（逗号分隔）；学习曲线的所有点用同一批对局")
    a = ap.parse_args()
    years = [int(x) for x in a.years.split(",")]
    outdir = C.RESULTS / "LC"
    outdir.mkdir(parents=True, exist_ok=True)
    allrows = {}
    series_list = [("数据量", a.data_tags.split(",")), ("模型规模（25% 数据）", a.size_tags.split(","))]
    if a.size100_tags:
        series_list.append(("模型规模（100% 数据）", a.size100_tags.split(",")))
    if a.extra_tags:
        series_list.append(("对照", a.extra_tags.split(",")))
    for series, tags in series_list:
        rows = []
        for t in tags:
            if t in allrows:
                r = dict(allrows[t])
            else:
                net_tag, _, eval_tag = t.partition(":")          # “网络目录名:评价结果标签”，省略后者时两者相同
                try:
                    info = curve_info(net_tag, a.set)
                    r = {**info, **draw_ratio(net_tag, a.set, years, eval_tag or None), "tag": net_tag}
                except FileNotFoundError as e:                   # 网络或评价结果还没有：跳过这一点，并写明
                    C.note(f"LC {series} {t}: 缺文件，跳过（{e}）", progress=False)
                    continue
                allrows[t] = r
            r = dict(r)
            r["series"] = series
            rows.append(r)
            C.note(f"LC {series} {t}: 参数 {r['params']}（可训练 {r['params_trainable']}），训练样本 {r['n_train']}，验证 R2 {r['val_r2']:.5f}，摸牌项方差比（β=1）"
                   f"{r['draw']:.5f} ± {r['draw_se']:.5f}，节点四类合计 {r['nodes']:.5f}", progress=False)
        allrows[series] = rows
    with open(outdir / f"learning_curve_{a.set}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["系列", "标签", "参数量(含冻结的类别分支)", "可训练参数量", "训练样本数", "训练轮数", "最佳轮", "验证R2", "验证gain", "训练用时(秒)",
                    "摸牌项方差比(β=1)", "刀切SE", "节点四类合计方差比(β=1)", "刀切SE"])
        for series in [x[0] for x in series_list]:
            for r in allrows[series]:
                vg = r.get("val_gain")
                w.writerow([series, r["tag"], r["params"], r["params_trainable"], r["n_train"], r["epochs"], r["best_epoch"], f"{r['val_r2']:.5f}",
                            f"{vg:.4e}" if vg is not None else "", f"{r['train_seconds']:.0f}", f"{r['draw']:.5f}", f"{r['draw_se']:.5f}",
                            f"{r['nodes']:.5f}", f"{r['nodes_se']:.5f}"])
    ext = []
    dr = sorted(allrows["数据量"], key=lambda r: r["n_train"])
    if len(dr) >= 2:
        if len(dr) >= 5 and dr[-1]["n_train"] > 1.5 * dr[-2]["n_train"]:
            # 最大的点（数据 200%）已经实测：先只用前面的点外推一次加倍，与实测对照；再用全部点外推下一次加倍
            extrapolate(dr, "n_train", "数据量：用 12.5%–100% 的点外推一次加倍（实测在最后一列）", 2.0, ext, upto=len(dr) - 1, measured=dr[-1]["draw"])
            extrapolate(dr, "n_train", "数据量：用全部点（含 200%）外推下一次加倍", 2.0, ext)
        else:
            extrapolate(dr, "n_train", "数据量（每加倍）", 2.0, ext)
    for nm in ("模型规模（25% 数据）", "模型规模（100% 数据）"):
        if len(allrows.get(nm, [])) >= 2:
            extrapolate(allrows[nm], "params_trainable", f"可训练参数量（乘 4）：{nm}", 4.0, ext)
    with open(outdir / f"learning_curve_extrapolation_{a.set}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["轴", "倍数", "点数", "最后一点的摸牌项方差比", "全部点直线：方差比变化", "全部点直线：外推值",
                    "最后两点斜率：方差比变化", "最后两点斜率：外推值", "外推目标的实测值"])
        for r in ext:
            w.writerow([r[0], r[1], r[2], f"{r[3]:.5f}", f"{r[4]:+.5f}", f"{r[5]:.5f}", f"{r[6]:+.5f}", f"{r[7]:.5f}",
                        f"{r[8]:.5f}" if r[8] is not None else ""])
    for r in ext:
        C.note(f"LC 外推 {r[0]}：最后一点 {r[3]:.5f}；全部点直线 变化 {r[4]:+.5f} → {r[5]:.5f}；最后两点斜率 变化 {r[6]:+.5f} → {r[7]:.5f}"
               + (f"；实测 {r[8]:.5f}" if r[8] is not None else ""))


if __name__ == "__main__":
    main()
