"""MS-4 配牌节点的检验：转换工具指定庄家第一摸的时期（era 0）里，四副配牌分给四个座位的 24 种分配不是等概率的（见 apply.deal_weights）。
对每个配牌节点，用三种权重算“庄家座位手牌的某个统计量”在 24 种分配下的后验均值与方差，再与实际的庄家手牌统计量比较：
  z = Σ(实际 − 后验均值) / √Σ 后验方差      （实际的分配是真实发生的那一种，所以在正确的权重下 z 应当接近 0）
权重取法：uniform（天凤式，24 种等概率）、consistency（只保留庄家手牌最大牌种 ≤ 第一摸牌种的分配）、full（再乘 1/(1 + 同种牌枚数)，= deal_weights）。
统计量：字牌枚数、幺九牌枚数（数牌一九与字牌）、type34 序号之和。
对照：真实摸牌时期（era 1）里 uniform 才是正确的权重。

用法（run.sh 14_deal_check.py）：--rooms throne:2019,throne:2022,jade:2019,throne:2024 --games 6000
输出 results/ms4/deal_node_check.csv。
"""
import argparse
import csv
import collections

import numpy as np

from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import kernel as K
from riichiskill.luck2.prep import run_chunk3
from riichiskill.ms.luck import apply as A
from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D

STATS = ("字牌枚数", "幺九牌枚数", "type34 序号之和")


def stat_arrays(h34: np.ndarray) -> dict:
    """h34 (n,4,13) 各副手牌的 type34 → 每副手牌的统计量 (n,4)。"""
    hon = (h34 >= 27).sum(2)
    r = h34 % 9
    yao = hon + (((h34 < 27) & ((r == 0) | (r == 8))).sum(2))
    return {STATS[0]: hon.astype(np.float64), STATS[1]: yao.astype(np.float64), STATS[2]: h34.sum(2).astype(np.float64)}


def run(room: str, year: int, ngames: int, acc: dict):
    yd = D.MsYear(room, year)
    keep, era = yd.gt["keep"], yd.gt["era"]
    perms = FT.PERMS
    for a, b in yd.chunk_ranges(1500)[:max(ngames // 1500, 1)]:
        out = run_chunk3(yd, a, b, game_sel=keep[a:b])
        A.era_adjust(out, era)
        m = out["i_ev"] < 0
        kk = out["i_krow"][m].astype(np.int64) - out["k_lo"]
        hand = out["i_hand"][m]
        oya = out["i_ctx"][m][:, K.C_OYA].astype(np.int64)
        tf = out["t_first"][kk]
        desig = out["desig_k"][kk] & (tf >= 0)
        n = len(oya)
        if n == 0:
            continue
        t34 = A.T34[np.maximum(tf, 0)]
        W = A.deal_weights(hand, oya, t34, desig)
        h34 = A.T34[np.minimum(hand.astype(np.int64), 255)]
        S = stat_arrays(h34)
        hid = perms[:, oya].T                                                  # (n,24) 每种分配里庄家座位拿到的手牌编号
        modes = {"uniform": np.ones_like(W), "consistency": (W > 0).astype(np.float64), "full": W.astype(np.float64)}
        for sname, s in S.items():
            sh = np.take_along_axis(s, hid, axis=1)                            # (n,24)
            act = s[np.arange(n), oya]
            for mname, w in modes.items():
                wn = w / w.sum(1, keepdims=True)
                mean = (wn * sh).sum(1)
                var = (wn * (sh - mean[:, None]) ** 2).sum(1)
                for e, sel in ((0, desig), (1, ~desig)):
                    if sel.any():
                        r = acc[(room, year, e, sname, mname)]
                        r[0] += float((act - mean)[sel].sum())
                        r[1] += float(var[sel].sum())
                        r[2] += int(sel.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default="throne:2019,throne:2022,jade:2019,throne:2024")
    ap.add_argument("--games", type=int, default=6000)
    a = ap.parse_args()
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for part in a.rooms.split(","):
        room, y = part.split(":")
        run(room, int(y), a.games, acc)
        C.note(f"14_deal_check {room}-{y} 完成", progress=False)
    rows = []
    for (room, year, e, sname, mname), (d, v, n) in sorted(acc.items()):
        rows.append([room, year, "指定牌时期（era 0）" if e == 0 else "真实摸牌时期（era 1）", sname, mname, n, d / n, d / np.sqrt(v) if v > 0 else float("nan")])
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    with open(C.RESULTS / "deal_node_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["房间", "年份", "时期", "统计量", "权重取法", "配牌节点数", "实际减后验均值的平均", "z"])
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    for r in rows:
        if r[3] == STATS[0]:
            C.note(f"   {r[0]}-{r[1]} {r[2]} {r[3]} {r[4]}: 节点 {r[5]}，z = {r[7]:+.2f}", progress=False)


if __name__ == "__main__":
    main()
