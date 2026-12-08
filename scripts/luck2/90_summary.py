"""VAL-3a 汇总：把 results/luck_big/<级>/*.csv、网络训练记录、评价期推断用时合成交回报告用的表格。

用法：run.sh 90_summary.py [--levels L0,L1,L2,L3,L4,L5]
输出：results/luck_big/summary/tables.md（全部表格）、train_curves.csv（各网络逐轮的训练与验证记录）、checks_<集合>.csv（逐项检验与是否报警）。

检验的报警标准（每一级、每个集合同一套，事先定好）：
  C1 格子零均值（每格至少 200 个节点，平均顺位尺度，实际结果）：任一节点种类 × 角色的 最大|z| > 4；格子数 ≥ 50 时还要求
      |z|>3 占比 ≤ 2%，且 z 标准差在 [0.85, 1.15] 内或与零假设孪生的 z 标准差相差不超过 0.15；
  C2 对局级按起家座位：配牌、指示牌、摸牌、里宝、节点四类合计 各 4 个座位的 |z| 任一 > 3.5；
  C3 按局序 × 座位（16 局序 × 4 座位，每格至少 100 个小局）：任一格 |z| > 4，或汇总的 z 标准差不在 [0.75, 1.25]；
  C4 类别间相关（10 对）：任一对 |z| > 3.3；
  C5 相邻摸牌节点修正项乘积：|z| > 3；
  C6 账号级：折半后两半修正项均值的相关，95% 区间不含 0（至少 1000 个半庄）；或用修正后成绩预测另一半原始成绩的相关低于用原始成绩预测。
"""
import argparse
import csv
import json
import os
import re

import numpy as np

from riichiskill.luck2 import common as C

RES = C.RESULTS
OUT = RES / "summary"
BIG = os.path.expanduser("~/riichiskill/runs/luck_big")
SETS = ("main", "rep")
# 表里的级别名。子集 = 只在评价期第一个年份的前若干个对局上评价（候选头网络的评价推断比类别网络慢约 6 倍，见 99_run_sub.sh）；
# L1cls = 第 1 级的类别网络按 37 种牌精确求期望（同一批对局上的基线）；
# L4 = 第 3 级的摸牌项（子集）、L4F = 第 1 级的摸牌项（全量）；两者的配牌项都是第 4 级的配牌网络（配方 B），指示牌项都是第 1 级的网络
# （第 4 级的指示牌网络在验证对局上不如第 1 级的，按验证集挑选，见 99_run_L4F.sh）；L5 = L4F 的摸牌网络换成训练数据加倍的类别网络。
LABEL = {"L1cls": "L1 基线（子集）", "L2": "L2（子集）", "L3": "L3（子集）", "L4": "L4（子集）",
         "L4F": "L4（全量，摸牌项＝L1 网络）", "L5": "L5（全量，摸牌网络 1024×6、数据加倍）"}
# 各级的三个网络分别取自哪个网络目录（没有列出的级别三个网络都在自己的目录里）
NETDIR = {"L2": dict(ind="L1", deal="L1"), "L3": dict(ind="L1", deal="L1"), "L4": dict(draw="L3", ind="L1"),
          "L4F": dict(draw="L1", ind="L1", deal="L4"), "L5": dict(draw="L5cb", ind="L1", deal="L4")}
NO_NETS = ("L1cls",)
CATS = ["起家", "配牌", "宝牌指示牌", "摸牌", "里宝", "节点四类合计", "五类合计"]
KINDS_CELL = ["开局宝牌指示牌", "摸牌", "岭上牌", "杠宝牌指示牌", "里宝", "配牌", "全部（不含里宝）"]


def load_csv(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def subset_info(L, s):
    """子集版评价的说明（60_stats.py 写的 subset_<集合>.json）；全量评价的级别返回 None。"""
    p = RES / L / f"subset_{s}.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def lab(L, s=None):
    return LABEL.get(L, L)


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


# ---------------------------------------------------------------------------------------------------------
def ratios(level, s):
    rows = load_csv(RES / level / f"var_ratio_{s}.csv")
    if rows is None:
        return None
    d = {}
    for r in rows:
        if r["指标"] == "平均顺位":
            d[r["类别"]] = dict(fit=fnum(r["方差比(β拟合)"]), se=fnum(r["刀切SE"]), one=fnum(r["方差比(β=1)"]), se1=fnum(r["刀切SE(β=1)"]),
                                beta=fnum(r["β"]), raw=fnum(r["原始方差"]))
    return d


def check_cells(level, s):
    rows = load_csv(RES / level / f"zero_mean_cells_{s}.csv")
    if rows is None:
        return None, []
    out, alarms = {}, []
    for src in ("实际", "零假设孪生"):
        for r in rows:
            if r["格子最小节点数"] != "200" or r["标量"] != "平均顺位尺度" or r["来源"] != src:
                continue
            key = (r["节点种类"], r["角色"])
            out[(src, *key)] = dict(cells=int(float(r["格子数"])), nodes=int(float(r["节点数"])), zstd=fnum(r["z标准差"]),
                                    share=fnum(r["|z|>3占比"]), zmax=fnum(r["最大|z|"]), zmean=fnum(r["z均值"]))
    for (src, kind, role), v in out.items():
        if src != "实际":
            continue
        bad = []
        sim = out.get(("零假设孪生", kind, role))
        if v["zmax"] > 4.0:
            bad.append(f"最大|z| {v['zmax']:.2f} > 4")
        if v["cells"] >= 50:
            if v["share"] > 0.02:
                bad.append(f"|z|>3 占比 {v['share']:.3f} > 2%")
            if not (0.85 <= v["zstd"] <= 1.15) and (sim is None or abs(v["zstd"] - sim["zstd"]) > 0.15):
                bad.append(f"z 标准差 {v['zstd']:.3f} 不在 [0.85, 1.15]" + (f"（孪生 {sim['zstd']:.3f}）" if sim else "")
                           + f"（{v['cells']} 个格子，偏离 {(v['zstd'] - 1) * np.sqrt(2 * v['cells']):+.1f} 倍标准误 1/√(2m)）")
        if bad:
            alarms.append(f"C1 {kind}/{role}：" + "；".join(bad))
    return out, alarms


def check_seat(level, s):
    rows = load_csv(RES / level / f"game_level_by_seat_{s}.csv")
    if rows is None:
        return None, []
    alarms, zs = [], {}
    for r in rows:
        if not r["起家座位"].startswith("座位"):
            continue
        z = fnum(r["z"])
        zs[(r["类别"], r["起家座位"])] = z
        if abs(z) > 3.5:
            alarms.append(f"C2 {r['类别']}/{r['起家座位']}：z = {z:+.2f}")
    return zs, alarms


def check_round(level, s):
    rows = load_csv(RES / level / f"game_level_by_round_{s}.csv")
    if rows is None:
        return None, []
    alarms, summ = [], {}
    for r in rows:
        if r["局序"] == "汇总":
            summ[r["类别"]] = dict(n=int(float(r["小局数"])), mean=fnum(r["均值"]), std=fnum(r["标准误"]), share=fnum(r["z"]))
    zmax = {}
    for r in rows:
        if r["局序"] == "汇总":
            continue
        z = fnum(r["z"])
        zmax[r["类别"]] = max(zmax.get(r["类别"], 0.0), abs(z)) if z == z else zmax.get(r["类别"], 0.0)
    for c, m in zmax.items():
        if m > 4.0:
            alarms.append(f"C3 {c}：局序×座位的最大|z| = {m:.2f} > 4")
    for c, v in summ.items():
        if not (0.75 <= v["std"] <= 1.25):
            alarms.append(f"C3 {c}：局序×座位的 z 标准差 {v['std']:.3f} 不在 [0.75, 1.25]（{v['n']} 个格子，偏离 {(v['std'] - 1) * np.sqrt(2 * v['n']):+.1f} 倍标准误 1/√(2m)）")
    return dict(summ=summ, zmax=zmax), alarms


def check_corr(level, s):
    rows = load_csv(RES / level / f"category_corr_{s}.csv")
    if rows is None:
        return None, []
    alarms, d = [], {}
    for r in rows:
        z = fnum(r["z"])
        d[(r["类别1"], r["类别2"])] = (fnum(r["相关系数"]), fnum(r["刀切SE"]), z)
        if abs(z) > 3.3:
            alarms.append(f"C4 {r['类别1']}–{r['类别2']}：相关 {fnum(r['相关系数']):+.4f}，z = {z:+.2f}")
    return d, alarms


def check_adj(level, s):
    rows = load_csv(RES / level / f"adjacent_draw_{s}.csv")
    if rows is None:
        return None, []
    r = rows[0]
    z = fnum(r["z"])
    alarms = [f"C5 相邻摸牌乘积：z = {z:+.2f}"] if abs(z) > 3 else []
    return dict(n=int(float(r["相邻摸牌节点对数"])), mean=fnum(r["乘积均值"]), z=z), alarms


def account_rows(level):
    return load_csv(RES / level / "account_checks.csv")


def check_account(level):
    rows = account_rows(level)
    if rows is None:
        return None, []
    alarms = []
    for r in rows:
        if r["项目"] == "两半修正项均值的相关" and "至少 1000" in r["范围"]:
            lo, hi = fnum(r["区间下限"]), fnum(r["区间上限"])
            if lo > 0 or hi < 0:
                alarms.append(f"C6 {r['范围']}：两半修正项均值的相关 {fnum(r['值']):+.3f} [{lo:+.3f}, {hi:+.3f}] 不含 0")
    pred = {}
    for r in rows:
        if r["项目"] in ("用一半的原始成绩预测另一半的原始成绩", "用一半的修正后成绩预测另一半的原始成绩"):
            pred.setdefault(r["范围"], {})[r["项目"]] = fnum(r["值"])
    for k, v in pred.items():
        a, b = v.get("用一半的原始成绩预测另一半的原始成绩"), v.get("用一半的修正后成绩预测另一半的原始成绩")
        if a is not None and b is not None and b < a:
            alarms.append(f"C6 {k}：修正后预测 {b:.3f} 低于原始预测 {a:.3f}")
    return rows, alarms


# ---------------------------------------------------------------------------------------------------------
def train_info(level, s, kind):
    base = os.path.join(BIG, "nets", NETDIR.get(level, {}).get(kind, level), s)
    cj = os.path.join(base, f"{kind}_curve.json")
    if os.path.exists(cj):
        with open(cj, encoding="utf-8") as f:
            j = json.load(f)
        cur = j["curve"]
        key = "val_gain" if ("val_gain" in cur[0] and (j.get("select") == "gain" or j.get("loss") == "direct")) else "val_mse"
        best = (max(cur, key=lambda r: r["val_gain"]) if key == "val_gain" else min(cur, key=lambda r: r["val_mse"]))
        return dict(params=j["params"], n_train=j["n_train"], n_val=j.get("n_val"), epochs=len(cur), best_epoch=best["epoch"],
                    val_mse=best.get("val_mse"), val_r2=best.get("val_r2"), seconds=j["train_seconds"], curve=cur,
                    spec=j.get("spec") or dict(width=j.get("width"), depth=j.get("depth")), loss=j.get("loss", "mse"),
                    sel=j.get("select", "mse"), wd=j.get("wd"), drop=j.get("drop"), frac=j.get("frac"), size=j.get("size"))
    p = os.path.join(base, f"{kind}.pt")
    if not os.path.exists(p):
        return None
    import torch
    from riichiskill.luck2 import nets as NT
    d = torch.load(p, map_location="cpu", weights_only=False)
    ex = d.get("extra", {})
    params = ex.get("params")
    if params is None and "fc" in d["spec"]:
        params = sum(x.numel() for x in NT.CandNet(**d["spec"]).parameters())
    sec = ex.get("train_seconds")
    if sec is None:
        sec = log_seconds(level, s, kind)
    return dict(params=params, n_train=ex.get("n_train"), n_val=None, epochs=ex.get("epochs"), best_epoch=None, val_mse=ex.get("val_mse"),
                val_r2=ex.get("val_r2"), seconds=sec, curve=ex.get("curve") or [], spec=d["spec"])


def log_seconds(level, s, kind):
    """第 0 级的网络没有存训练用时：从日志里的“载入用时”“总用时”相减。"""
    path = os.path.join(BIG, "logs", f"chain_{level}.log")
    if not os.path.exists(path):
        return None
    load = tot = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if f" {s}/{kind}: 训练样本" in line:
                m = re.search(r"载入用时 (\d+) 秒", line)
                load = int(m.group(1)) if m else None
            if f" {s}/{kind}: 保存" in line:
                m = re.search(r"总用时 (\d+) 秒", line)
                tot = int(m.group(1)) if m else None
    return (tot - load) if (tot is not None and load is not None) else None


def eval_seconds(level, s):
    cfg = C.SETS[s]
    tot = 0.0
    nodes = 0
    tab = load_csv(RES / level / "apply_stats.csv")            # 65_apply_stats.py 抄下的用时（npz 删掉之后读它）
    sub = subset_info(level, s)
    tag = sub["eval_tag"] if sub else f"{level}_{s}_eval"
    for y in (sub["eval_years"] if sub else cfg["eval"]):
        p = os.path.join(BIG, "corr", f"{tag}_{y}.npz")
        if os.path.exists(p):
            st = json.loads(str(np.load(p)["stats"]))
            tot += st["seconds"]
            nodes += st["nodes_draw"]
            continue
        r = [x for x in (tab or []) if x["集合"] == s and x["段"] == "eval" and x["年"] == str(y) and x.get("标签", tag) == tag]
        if not r:
            return None, None
        tot += fnum(r[0]["用时秒"])
        nodes += int(float(r[0]["摸牌节点"]))
    return tot, nodes


# ---------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L0,L1,L2,L3,L4,L5")
    a = ap.parse_args()
    levels = [l for l in a.levels.split(",") if (RES / l).exists()]
    OUT.mkdir(parents=True, exist_ok=True)
    md = []
    curve_rows = []
    allflags = {}
    # ---- 表 1：核心表
    core = []
    detail_ratio = []
    detail_checks = []
    for L in levels:
        for s in SETS:
            R = ratios(L, s)
            if R is None:
                continue
            c1, a1 = check_cells(L, s)
            c2, a2 = check_seat(L, s)
            c3, a3 = check_round(L, s)
            c4, a4 = check_corr(L, s)
            c5, a5 = check_adj(L, s)
            alarms = a1 + a2 + a3 + a4 + a5
            allflags[(L, s)] = alarms
            tot = R["五类合计"]
            nodes = R["节点四类合计"]
            d = R["摸牌"]
            fam = {"C1": len(a1), "C2": len(a2), "C3": len(a3), "C4": len(a4), "C5": len(a5)}
            core.append([lab(L), s, f"{d['fit']:.4f} ± {d['se']:.4f}", f"{nodes['fit']:.4f} ± {nodes['se']:.4f}", f"{tot['fit']:.4f} ± {tot['se']:.4f}",
                         f"{tot['one']:.4f} ± {tot['se1']:.4f}",
                         "通过" if not alarms else "报警 " + " ".join(f"{k}:{v}" for k, v in fam.items() if v)])
            for cat in CATS:
                v = R[cat]
                detail_ratio.append([lab(L), s, cat, f"{v['fit']:.5f}", f"{v['se']:.5f}", f"{v['one']:.5f}", f"{v['se1']:.5f}",
                                     f"{v['beta']:.3f}" if v["beta"] == v["beta"] else ""])
            for al in alarms:
                detail_checks.append([lab(L), s, al])
    md.append("## 表 1　各级的方差比与检验是否通过（平均顺位）\n\n每个格子是方差比 ± 100 块刀切标准误；“摸牌”“节点四类合计”“五类合计”的 β 均为验证集拟合。"
              "检验的报警标准见 90_summary.py 开头（C1 格子零均值、C2 起家座位、C3 局序×座位、C4 类别间相关、C5 相邻摸牌乘积）；"
              "账号级检验（C6）在表 6。\n\n")
    md.append(md_table(["级", "集合", "摸牌项", "节点四类合计", "五类合计（β 拟合）", "五类合计（β=1）", "检验"], core))
    subs = [(L, s, subset_info(L, s)) for L in levels for s in SETS if subset_info(L, s)]
    if subs:
        md.append("\n标“（子集）”的级别只在评价期第一个年份的前若干个对局上评价：" + "；".join(
            f"{lab(L)} {s}：{si['eval_years'][0]} 年前 {si['games']:,} 个对局（β 在 {si['val_years'][0]}–{si['val_years'][-1]} 年的验证对局上拟合）" for L, s, si in subs)
            + "。子集上各级之间的比较用同一批对局（基线是“L1 基线（子集）”一行）；子集的方差比标准误比全量大约 2.4 倍。\n")
    md.append("\n## 表 2　各类修正项的方差比（平均顺位）\n\n")
    md.append(md_table(["级", "集合", "类别", "方差比（β 拟合）", "刀切SE", "方差比（β=1）", "刀切SE", "β"], detail_ratio))
    md.append("\n## 表 3　报警明细\n\n")
    md.append(md_table(["级", "集合", "报警"], detail_checks) if detail_checks else "没有报警。\n")
    with open(OUT / "checks_alarms.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["级", "集合", "报警"])
        w.writerows(detail_checks)
    # ---- 表 4：格子零均值（摸牌）、对局级与相关的关键数
    rows4 = []
    for L in levels:
        for s in SETS:
            c1, _ = check_cells(L, s)
            c2, _ = check_seat(L, s)
            c3, _ = check_round(L, s)
            c4, _ = check_corr(L, s)
            c5, _ = check_adj(L, s)
            if c1 is None:
                continue

            def cellfmt(src, kind, role):
                v = c1.get((src, kind, role))
                return f"{v['zstd']:.3f}/{v['share']:.4f}/{v['zmax']:.2f}" if v else ""
            zseat = max((abs(z) for (c, _), z in (c2 or {}).items() if c in ("摸牌", "节点四类合计")), default=float("nan"))
            zmaxc = max((abs(v[2]) for v in (c4 or {}).values()), default=float("nan"))
            rows4.append([lab(L), s, cellfmt("实际", "摸牌", "参照座位"), cellfmt("零假设孪生", "摸牌", "参照座位"),
                          cellfmt("实际", "摸牌", "另外三个座位"), cellfmt("零假设孪生", "摸牌", "另外三个座位"),
                          f"{zseat:.2f}", f"{(c3 or {}).get('zmax', {}).get('摸牌', float('nan')):.2f}",
                          f"{(c3 or {}).get('summ', {}).get('摸牌', {}).get('std', float('nan')):.3f}", f"{zmaxc:.2f}",
                          f"{c5['mean']:.3e} (z {c5['z']:+.2f})" if c5 else ""])
    md.append("\n## 表 4　检验的数值（摸牌项，平均顺位尺度）\n\n格子零均值一栏的三个数依次是 z 标准差 / |z|>3 占比 / 最大|z|（每格至少 200 个节点）；"
              "孪生是同一批节点按同一组概率另抽一个结果、用同一个网络算出的修正项，应与实际结果的分布一致。\n\n")
    md.append(md_table(["级", "集合", "格子·参照座位·实际", "·孪生", "格子·另外三家·实际", "·孪生", "起家座位 最大|z|（摸牌、节点合计）",
                        "局序×座位 最大|z|（摸牌）", "局序×座位 z 标准差（摸牌）", "类别相关 最大|z|", "相邻摸牌乘积"], rows4))
    # ---- 表 5：训练与推断
    rows5 = []
    seen5 = set()
    for L in levels:
        for s in SETS:
            for kind in ("draw", "ind", "deal"):
                if L in NO_NETS:
                    continue
                key5 = (NETDIR.get(L, {}).get(kind, L), s, kind)
                if key5 in seen5 and L not in ("L4F",):         # 同一个网络只列一次（L4F 的摸牌行单列，因为它的评价用时不同）
                    continue
                ti = train_info(L, s, kind)
                if ti is None:
                    continue
                seen5.add(key5)
                for r in ti["curve"]:
                    curve_rows.append([L, s, kind, r.get("epoch"), r.get("train_loss", r.get("train_mse")), r.get("val_mse"), r.get("val_r2"),
                                       r.get("val_gain"), r.get("val_proxy_ratio"), r.get("lr"), r.get("seconds")])
                es, en = eval_seconds(L, s) if kind == "draw" else (None, None)
                rows5.append([lab(L), s, kind, f"{ti['params']:,}" if ti["params"] else "", f"{ti['n_train']:,}" if ti["n_train"] else "", ti["epochs"],
                              ti["best_epoch"] if ti["best_epoch"] else "",
                              f"{ti['val_mse']:.6f}" if ti.get("val_mse") == ti.get("val_mse") and ti.get("val_mse") is not None else "",
                              f"{ti['val_r2']:.5f}" if ti.get("val_r2") == ti.get("val_r2") and ti.get("val_r2") is not None else "",
                              f"{ti['seconds']:.0f}" if ti["seconds"] else "", f"{es:.0f}" if es else ""])
    md.append("\n## 表 5　网络、训练样本、训练轮数、验证损失、训练用时与评价期推断用时\n\n训练用时与推断用时的单位是秒；推断用时是评价期两年全部对局的用时（含重放内核、配牌与指示牌，只在摸牌行列出）。\n\n")
    md.append(md_table(["级", "集合", "网络", "参数量", "训练样本", "训练轮数", "最佳轮", "最佳验证 mse", "验证 R2", "训练用时", "评价期推断用时"], rows5))
    with open(OUT / "train_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["级", "集合", "网络", "轮", "训练损失", "验证mse", "验证R2", "验证gain", "方差比代理值", "学习率", "用时秒"])
        w.writerows(curve_rows)
    # ---- 表 6：账号级
    rows6 = []
    for L in levels:
        ar = account_rows(L)
        if ar is None:
            continue
        _, al = check_account(L)
        by = {(r["项目"], r["范围"]): r for r in ar}

        def g(item, scope):
            r = by.get((item, scope))
            return fnum(r["值"]) if r else float("nan")
        span = next((sp for sp in ("2021–2024 合并", "2023–2024 合并") if ("整体方差比", sp) in by), "2021–2024 合并")     # 只做了 main 的级是 2023–2024
        w1000 = g("逐账号方差比（按半庄数加权）", f"{span}，至少 1000 个半庄")
        wm = g("逐账号方差比（按半庄数加权）", "main 评价期，至少 1000 个半庄")
        wr = g("逐账号方差比（按半庄数加权）", "rep 评价期，至少 1000 个半庄")
        pred = []
        for n in (400, 1000, 2000, 3000):
            for r in ar:
                if r["项目"] == "用一半的修正后成绩预测另一半的原始成绩" and r["范围"].startswith(f"至少 {n} 个半庄"):
                    pred.append(f"{fnum(r['值']):.3f}")
        lk = []
        for n in (400, 1000, 2000, 3000):
            for r in ar:
                if r["项目"] == "两半修正项均值的相关" and r["范围"].startswith(f"至少 {n} 个半庄"):
                    lk.append(f"{fnum(r['值']):+.3f} [{fnum(r['区间下限']):+.3f}, {fnum(r['区间上限']):+.3f}]")
        rows6.append([lab(L) + ("" if span.startswith("2021") else "（只含 main，2023–2024）"), f"{g('整体方差比', span):.4f}", f"{w1000:.4f}", f"{wm:.4f}", f"{wr:.4f}", " / ".join(pred), " / ".join(lk),
                      "通过" if not al else "报警 " + "；".join(al)])
    if rows6:
        md.append("\n## 表 6　账号级检验\n\n逐账号方差比按半庄数加权，只含至少 1000 个半庄的账号；“半场预测”是用一半对局的修正后平均顺位预测另一半对局的原始平均顺位的相关"
                  "（至少 400 / 1000 / 2000 / 3000 个半庄；VAL-2 为 0.228 / 0.302 / 0.435 / 0.458）；“修正项均值两半相关”应与 0 无差别。\n\n")
        md.append(md_table(["级", "合并整体方差比（四年；只含 main 的级为两年）", "逐账号加权方差比（至少 1000 个半庄，同一合并范围）", "main", "rep", "半场预测 400/1000/2000/3000", "修正项均值两半相关（95% 区间）", "检验"], rows6))
    # ---- 表 7：每小局效用方差
    rows7 = []
    for L in levels:
        for s in SETS:
            ku = load_csv(RES / L / f"kyoku_utility_var_{s}.csv")
            if ku is None:
                continue
            by = {r["修正"]: r for r in ku}
            raw = fnum(by["原始"]["每小局效用方差(平均顺位尺度)"])
            row = [lab(L), s, f"{raw:.5f}"]
            for k in ("摸牌（β=1）", "节点四类合计（β=1）", "节点四类合计（β 拟合）"):
                if k in by:
                    row.append(f"{fnum(by[k]['每小局效用方差(平均顺位尺度)']):.5f} ({fnum(by[k]['方差比']):.4f} ± {fnum(by[k]['刀切SE']):.4f})")
                else:
                    row.append("")
            rows7.append(row)
    if rows7:
        md.append("\n## 表 7　每小局效用方差（平均顺位尺度，每个座位的小局效用增量的方差）\n\n括号里是与原始方差之比 ± 刀切标准误。\n\n")
        md.append(md_table(["级", "集合", "原始", "扣去摸牌项（β=1）", "扣去节点四类（β=1）", "扣去节点四类（β 拟合）"], rows7))
    # ---- 学习曲线
    for s in SETS:
        lc = load_csv(RES / "LC" / f"learning_curve_{s}.csv")
        ex = load_csv(RES / "LC" / f"learning_curve_extrapolation_{s}.csv")
        if lc:
            md.append(f"\n## 表 8　学习曲线（{s}，摸牌项方差比 β=1）\n\n")
            md.append(md_table(list(lc[0].keys()), [list(r.values()) for r in lc]))
        if ex:
            md.append(f"\n## 表 9　学习曲线的外推（{s}）\n\n")
            md.append(md_table(list(ex[0].keys()), [list(r.values()) for r in ex]))
    # ---- 学习曲线各网络的验证 gain、相邻级别方差比之差（配对刀切）、评价推断速度
    vg = load_csv(RES / "LC" / "val_gain_main.csv")
    if vg:
        md.append("\n## 表 11　各网络在验证样本上的摸牌项方差缩减量（gain，β=1）与最优 β\n\n同一批验证样本（训练期里留出的对局）。gain 越大越好；代理方差比 = 1 − 493·gain/1.25 只用来比较网络，正式数字来自评价期。\n\n")
        md.append(md_table(list(vg[0].keys()), [list(r.values()) for r in vg]))
    for s in SETS:
        for suffix, title in (("", "全量评价（两年）"), ("_LC", "子集评价（同一批 60,000 个对局）")):
            pr = load_csv(OUT / f"paired_{s}{suffix}.csv")
            if pr:
                md.append(f"\n## 表 12　相邻两级方差比之差（{s}，{title}，β=1，配对 100 块刀切标准误）\n\n负数表示后者更低。\n\n")
                md.append(md_table(list(pr[0].keys()), [list(r.values()) for r in pr]))
    tm = load_csv(OUT / "timing.csv")
    if tm:
        md.append("\n## 表 13　评价推断速度（显卡没有别的任务时测，main 2023 年前 3,000 个对局，3 个工作线程）\n\n")
        md.append(md_table(list(tm[0].keys()), [list(r.values()) for r in tm]))
    # ---- 植入错误
    for L in levels:
        for s in SETS:
            pv = load_csv(RES / L / f"plants_variance_{s}.csv")
            pc = load_csv(RES / L / f"plants_cells_{s}.csv")
            pg = load_csv(RES / L / f"plants_game_level_{s}.csv")
            if pv:
                md.append(f"\n## 表 10　植入错误对照（{L}，{s}）\n\n方差比（β 拟合 / β=1）：\n\n")
                md.append(md_table(list(pv[0].keys()), [list(r.values()) for r in pv]))
            if pc:
                md.append("\n格子零均值：\n\n")
                md.append(md_table(list(pc[0].keys()), [list(r.values()) for r in pc]))
            if pg:
                md.append("\n对局级与相邻摸牌乘积：\n\n")
                md.append(md_table(list(pg[0].keys()), [list(r.values()) for r in pg]))
            # 先做的泄漏网络版本（冻结的类别分支 + 候选头）：评价时没有报警，结果表另存为 plants_*_headleak.csv，这里只列泄漏那几行作对照
            hv = {k: load_csv(RES / L / f"plants_{k}_{s}_headleak.csv") for k in ("variance", "cells", "game_level")}
            if any(hv.values()):
                md.append("\n先做的泄漏网络版本（冻结的类别分支 + 候选头，训 4 轮；评价时没有报警），只列“摸牌网络看到下一次摸牌”的行：\n\n")
                for k, rows_ in hv.items():
                    if rows_:
                        keep = [r for r in rows_ if "下一次摸牌" in list(r.values())[0]]
                        md.append(md_table(list(rows_[0].keys()), [list(r.values()) for r in keep]))
                        md.append("\n")
    text = "".join(md)
    with open(OUT / "tables.md", "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    C.note(f"90_summary 完成：{OUT / 'tables.md'}", progress=False)


if __name__ == "__main__":
    main()
