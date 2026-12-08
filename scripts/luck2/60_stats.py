"""VAL-3a：汇总统计，写 results/luck_big/<级>/*.csv 并打印摘要。

用法：run.sh 60_stats.py --level L0 --set main|rep [--plants] [--prefix LC_ --eval-years 2023 --val-years 2020-2022 [--val-tag L1_main_val]]
  --prefix / --eval-years / --val-years：只在评价期的一部分对局上评价的级别（第 2、3 级的候选头与第 4 级的子集版，见 99_run_sub.sh）：评价结果的标签是
        <前缀><级>_<集合>_eval（对局是第一个评价年份的前若干局），β 在 --val-years 指定的验证年份上拟合；结果目录里写一个 subset_<集合>.json 说明范围。
  步骤：1) 在验证集通道（<set>_val）上拟合各类各指标的缩放系数 β；2) 在评价期（<set>_eval）上算方差比（β 拟合值与 β = 1）、
        节点格子的零均值检验、对局级检验（按起家座位、按局序）、类别间相关、每小局效用方差、相邻摸牌节点修正项乘积；
        3) --plants：对 2023 年前 20000 个对局上的植入错误对照（plant_*、random）与同一批对局上的正常结果比较。
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2 import gtab as GT
from riichiskill.luck2 import stats as S

OUT = C.RESULTS
LEVEL = "L0"


def write_csv(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, (float, np.floating)) else x for x in r])


def mean_z_rows(res, kind):
    rows = []
    if kind == "seat":
        for c in sorted({c for (c, s) in res["seatstat"]}):
            for s in range(4):
                n, s1, s2 = res["seatstat"][(c, s)]
                m = s1 / n
                se = np.sqrt(max(s2 / n - m * m, 0) / n)
                rows.append([S.CAT_NAME[c], f"座位{s}", int(n), m, se, m / se if se > 0 else float("nan")])
            # 恒等式检查：四个座位合在一起，修正项的均值恒为 0（行列和为 0 的结构），这里的 z 只是浮点误差
            n = sum(res["seatstat"][(c, s)][0] for s in range(4))
            s1 = sum(res["seatstat"][(c, s)][1] for s in range(4))
            s2 = sum(res["seatstat"][(c, s)][2] for s in range(4))
            m = s1 / n
            se = np.sqrt(max(s2 / n - m * m, 0) / n)
            rows.append([S.CAT_NAME[c], "合并四座位（恒等式）", int(n), m, se, m / se if se > 0 else float("nan")])
    else:
        for c in S.NODE_CATS + ("nodes",):
            zs = []
            for s in range(4):
                a = res["roundstat"][(c, s)]
                for j in range(16):
                    n, s1, s2 = a[j]
                    if n < 100:
                        continue
                    m = s1 / n
                    se = np.sqrt(max(s2 / n - m * m, 0) / n)
                    z = m / se if se > 0 else float("nan")
                    zs.append(z)
                    rows.append([S.CAT_NAME[c], f"局序{j}", f"座位{s}", int(n), m, se, z])
            zs = np.array(zs)
            rows.append([S.CAT_NAME[c], "汇总", "局序×座位", len(zs), float(np.nanmean(zs)), float(np.nanstd(zs)),
                         float((np.abs(zs) > 3).mean())])
    return rows


def corr_rows(res):
    rows = []
    for (a, b), arr in res["corr"].items():
        r, se = S.corr_from_blocks(arr)
        rows.append([S.CAT_NAME[a], S.CAT_NAME[b], r, se, r / se if se > 0 else float("nan")])
    return rows


def util_rows(res, betas):
    acc = S.BlockAcc()
    acc.d = res["util"]
    raw = acc.var(acc.d[("raw",)])
    rows = [["原始", raw, 1.0, 0.0]]
    for key in sorted(k for k in acc.d if k != ("raw",)):
        v = acc.var(acc.d[key])
        r, se = acc.ratio(key, ("raw",))
        rows.append([S.CAT_NAME.get(key[0], key[0]) + ("（β=1）" if key[1] == "one" else "（β 拟合）"), v, r, se])
    return rows


def parse_years(txt, default):
    if not txt:
        return list(default)
    out = []
    for part in txt.split(","):
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out


def run_set(set_name, with_plants, prefix="", eval_years=None, val_years=None, val_tag=None):
    L = LEVEL
    cfg = C.SETS[set_name]
    G = cfg["G"]
    t0 = time.time()
    ey = parse_years(eval_years, cfg["eval"])
    vy = parse_years(val_years, cfg["train"])
    betas = S.fit_betas(val_tag or f"{L}_{set_name}_val", vy, G, "val")
    write_csv(f"betas_{set_name}.csv", ["类别", "指标", "beta"],
              [[S.CAT_NAME[c], m, b] for (c, m), b in sorted(betas.items(), key=lambda kv: (kv[0][1], kv[0][0]))])
    C.note(f"{set_name}: β 拟合完成（{time.time() - t0:.0f} 秒）。平均顺位的 β："
           + "，".join(f"{S.CAT_NAME[c]} {betas[(c, '平均顺位')]:.3f}" for c in S.CATS))
    res = S.evaluate(f"{prefix}{L}_{set_name}_eval", ey, G, "all", betas)
    C.note(f"{set_name}: 评价期汇总完成：对局 {res['ng']}，小局 {res['n_rows']}（{time.time() - t0:.0f} 秒）")
    if prefix or eval_years or val_years:
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / f"subset_{set_name}.json", "w", encoding="utf-8") as f:
            json.dump(dict(set=set_name, eval_years=ey, val_years=vy, eval_tag=f"{prefix}{L}_{set_name}_eval", games=int(res["ng"]),
                           note="只在评价期第一个年份的前若干个对局上评价（99_run_sub.sh）"), f, ensure_ascii=False)
    write_csv(f"var_ratio_{set_name}.csv",
              ["指标", "类别", "原始方差", "方差比(β拟合)", "刀切SE", "方差比(β=1)", "刀切SE(β=1)", "β"],
              S.variance_rows(res, betas))
    zrows = []
    for nm in (200, 5000):
        for src, which in (("实际", "obs"), ("零假设孪生", "sim")):
            if which == "sim" and res["cells_sim"] is None:
                continue
            zrows += [[nm, src] + r for r in S.cell_summary(res, nm, which)]
    write_csv(f"zero_mean_cells_{set_name}.csv",
              ["格子最小节点数", "来源", "标量", "节点种类", "角色", "格子数", "节点数", "z均值", "z标准差", "|z|>3占比", "最大|z|"], zrows)
    write_csv(f"game_level_by_seat_{set_name}.csv", ["类别", "起家座位", "对局数", "均值(平均顺位尺度)", "标准误", "z"],
              mean_z_rows(res, "seat"))
    write_csv(f"game_level_by_round_{set_name}.csv", ["类别", "局序", "座位", "小局数", "均值", "标准误", "z"],
              mean_z_rows(res, "round"))
    write_csv(f"category_corr_{set_name}.csv", ["类别1", "类别2", "相关系数", "刀切SE", "z"], corr_rows(res))
    write_csv(f"kyoku_utility_var_{set_name}.csv", ["修正", "每小局效用方差(平均顺位尺度)", "方差比", "刀切SE"], util_rows(res, betas))
    n, sp, sp2 = res["adj"]
    z = sp / np.sqrt(sp2) if sp2 > 0 else float("nan")
    write_csv(f"adjacent_draw_{set_name}.csv", ["相邻摸牌节点对数", "乘积均值", "z"], [[int(n), sp / max(n, 1), z]])
    return betas, res


def run_plants(set_name, betas):
    L = LEVEL
    cfg = C.SETS[set_name]
    G = cfg["G"]
    y = cfg["eval"][0]
    gt = GT.game_table(y)
    idx = np.nonzero(gt["keep"])[0][:int(os.environ.get("RS_PLANT_GAMES", 20000))]
    subset = {y: idx}
    rows_var, rows_z, rows_gl = [], [], []
    for name, tag in (("正常（同一批对局）", "plant_none"), ("植入：他家手牌当作未见牌", "plant_badcnt"),
                      ("植入：摸牌网络看到下一次摸牌", "plant_leak"), ("植入：摸牌网络看到这一次要摸的牌的类别", "plant_leaknow"),
                      ("植入：摸牌项符号取反", "plant_sign"),
                      ("对照：未训练的随机网络", "random_net")):
        try:
            res = S.evaluate(f"{L}_{tag}", [y], G, "all", betas, subset=subset)
        except FileNotFoundError:
            C.note(f"plants: 缺 {tag}，跳过")
            continue
        vr = {(r[0], r[1]): r for r in S.variance_rows(res, betas)}
        for cat in ("摸牌", "节点四类合计"):
            r = vr[("平均顺位", cat)]
            rows_var.append([name, cat, r[2], r[3], r[4], r[5], r[6]])
        cs = [r for r in S.cell_summary(res) if r[0] == "平均顺位尺度" and r[1] in ("摸牌", "全部（不含里宝）")]
        for r in cs:
            rows_z.append([name] + r[1:])
        seat = {(r[0], r[1]): r for r in mean_z_rows(res, "seat")}
        zs = [seat[("摸牌", f"座位{s}")][5] for s in range(4)] + [seat[("节点四类合计", f"座位{s}")][5] for s in range(4)]
        rd = [r for r in mean_z_rows(res, "round") if r[1] == "汇总" and r[0] in ("摸牌", "节点四类合计")]
        n, sp, sp2 = res["adj"]
        rows_gl.append([name, *zs, rd[0][5], rd[0][6], rd[1][5], rd[1][6], sp / max(n, 1), sp / np.sqrt(sp2) if sp2 > 0 else float("nan")])
    write_csv(f"plants_variance_{set_name}.csv", ["对照", "类别", "原始方差", "方差比(β拟合)", "刀切SE", "方差比(β=1)", "刀切SE(β=1)"], rows_var)
    write_csv(f"plants_cells_{set_name}.csv", ["对照", "节点种类", "角色", "格子数", "节点数", "z均值", "z标准差", "|z|>3占比", "最大|z|"], rows_z)
    write_csv(f"plants_game_level_{set_name}.csv",
              ["对照", "摸牌 z 座位0", "座位1", "座位2", "座位3", "节点合计 z 座位0", "座位1", "座位2", "座位3",
               "摸牌 局序×座位 z 标准差", "z>3占比", "节点合计 局序×座位 z 标准差", "z>3占比", "相邻摸牌乘积均值", "相邻摸牌 z"], rows_gl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--plants", action="store_true")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--eval-years", default=None)
    ap.add_argument("--val-years", default=None)
    ap.add_argument("--val-tag", default=None)
    a = ap.parse_args()
    global OUT, LEVEL
    LEVEL = a.level
    OUT = C.RESULTS / a.level
    if not a.skip_main:
        betas, res = run_set(a.set, a.plants, a.prefix, a.eval_years, a.val_years, a.val_tag)
    else:
        cfg = C.SETS[a.set]
        betas = S.fit_betas(f"{a.level}_{a.set}_val", list(cfg["train"]), cfg["G"], "val")
    if a.plants:
        run_plants(a.set, betas)
    C.note("60_stats 完成")


if __name__ == "__main__":
    main()
