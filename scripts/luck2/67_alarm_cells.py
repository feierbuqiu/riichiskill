"""VAL-3a：格子零均值检验报警的查因表。

用法：run.sh 67_alarm_cells.py --set rep --tags L1_rep_eval,L4F_rep_eval [--nmin 200] [--out results/luck_big/summary/alarm_cells_rep.csv]
  --tags   评价结果的标签（corr/<标签>_<年>.npz，年份取该集合的评价期）；可以给多个级别，用来比较“同一批节点、不同网络”的格子 z。
输出（平均顺位尺度、每格至少 nmin 个节点）：
  1) 每个标签 × 节点种类 × 角色 × 来源（实际 / 零假设孪生）：格子数 m、z 的均值与标准差、标准差的标准误 1/√(2m)（各格 z 在零假设下独立、近似 N(0,1)
     时的值）与偏离的标准误倍数 (标准差 − 1)·√(2m)；报警标准里的区间 [0.85, 1.15] 没有考虑 m（开局指示牌只有 5 个格子，配牌 67 个，摸牌 152 个）。
  2) 标签两两之间：同一批格子的 z 的相关系数（实际与孪生各一）——网络不同、节点与实际结果相同，实际结果的 z 应当高度相关；孪生用同一个种子，也相关。
"""
import argparse
import csv
import os

import numpy as np

from riichiskill.luck2 import common as C

BIG = os.path.expanduser("~/riichiskill/runs/luck_big")
NAMES = ["开局宝牌指示牌", "摸牌", "岭上牌", "杠宝牌指示牌", "里宝", "配牌"]
PER = 5 * 3 * 3 * 5


def load(tag, years):
    acc = {}
    for y in years:
        z = np.load(os.path.join(BIG, "corr", f"{tag}_{y}.npz"))
        for pre in ("", "sim_"):
            for k in ("cell_n", "cell_s1", "cell_s2"):
                if pre + k not in z.files:
                    continue
                v = z[pre + k].astype(np.float64)
                acc[pre + k] = acc.get(pre + k, 0) + v
    return acc


def zvec(acc, pre, t, role, nmin):
    n, s1, s2 = acc[pre + "cell_n"], acc[pre + "cell_s1"], acc[pre + "cell_s2"]
    T = np.arange(len(n)) // PER
    sel = (T == t) & (n >= nmin)
    js = [0] if role == "参照座位" else [1, 2, 3]
    out = np.full((len(js), len(n)), np.nan)
    for i, j in enumerate(js):
        ok = sel & (s2[:, j, 0] > 0)
        out[i, ok] = s1[ok, j, 0] / np.sqrt(s2[ok, j, 0])
    return out.reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="rep", choices=["main", "rep"])
    ap.add_argument("--tags", required=True)
    ap.add_argument("--nmin", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    years = list(C.SETS[a.set]["eval"])
    tags = a.tags.split(",")
    data = {t: load(t, years) for t in tags}
    rows = []
    for tag in tags:
        acc = data[tag]
        pooled = {}
        for t in (0, 1, 2, 3, 5):
            for role in ("参照座位", "另外三个座位"):
                for src, pre in (("实际", ""), ("零假设孪生", "sim_")):
                    if pre + "cell_n" not in acc:
                        continue
                    z = zvec(acc, pre, t, role, a.nmin)
                    z = z[~np.isnan(z)]
                    m = len(z)
                    if m < 3:
                        continue
                    pooled.setdefault((role, src), []).append(z)
                    sd = float(z.std())
                    se = 1.0 / np.sqrt(2 * m)
                    rows.append([tag, NAMES[t], role, src, m, float(z.mean()), sd, se, (sd - 1) / se])
        # 全部节点种类合并：检验的个数少、格子多，比逐个节点种类的 z 标准差更灵敏
        for (role, src), zs in pooled.items():
            z = np.concatenate(zs)
            m = len(z)
            sd = float(z.std())
            se = 1.0 / np.sqrt(2 * m)
            rows.append([tag, "全部节点种类合并", role, src, m, float(z.mean()), sd, se, (sd - 1) / se])
    header = ["标签", "节点种类", "角色", "来源", "格子数m", "z均值", "z标准差", "标准差的标准误", "偏离(标准误倍数)"]
    for r in rows:
        print(f"{r[0]:16s} {r[1]:8s} {r[2]:6s} {r[3]:6s} m={r[4]:4d} z均值 {r[5]:+.3f} z标准差 {r[6]:.3f} SE {r[7]:.3f} 偏离 {r[8]:+.2f}")
    crow = []
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            for t in (0, 1, 2, 3, 5):
                for role in ("参照座位", "另外三个座位"):
                    for src, pre in (("实际", ""), ("零假设孪生", "sim_")):
                        if pre + "cell_n" not in data[tags[i]] or pre + "cell_n" not in data[tags[j]]:
                            continue
                        x, y = zvec(data[tags[i]], pre, t, role, a.nmin), zvec(data[tags[j]], pre, t, role, a.nmin)
                        ok = ~np.isnan(x) & ~np.isnan(y)
                        if ok.sum() < 5:
                            continue
                        crow.append([tags[i], tags[j], NAMES[t], role, src, int(ok.sum()), float(np.corrcoef(x[ok], y[ok])[0, 1])])
                        print(f"{tags[i]} vs {tags[j]} {NAMES[t]} {role} {src}: 共同格子 {ok.sum()}，z 相关 {crow[-1][-1]:+.3f}")
    out = a.out or str(C.RESULTS / "summary" / f"alarm_cells_{a.set}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in r] for r in rows])
        w.writerow([])
        w.writerow(["标签1", "标签2", "节点种类", "角色", "来源", "共同格子数", "z相关"])
        w.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in r] for r in crow])
    C.note(f"67_alarm_cells 完成：{out}")


if __name__ == "__main__":
    main()
