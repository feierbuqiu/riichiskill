"""VAL-3a 第 2 级的成本试算：摸到每种牌之后、按最佳打法算出的向听数与有效进张（精确，用 riichiskill.hand 的表驱动内核）要花多少时间。

用法：run.sh pilot_ukeire.py [--nodes 3000] [--year 2023]
对随机抽到的摸牌节点，逐个候选牌种（未见牌里有的）：摸进之后对 14−3m 枚的手牌枚举各种打法的向听数，取向听数最小的打法，
对这些打法各算一次有效进张枚数（按未见牌枚数加权），取最大。输出每个节点的平均用时（微秒），并外推到全量。
结果只用来说明为什么第 2 级的候选特征不含“最佳打法之后的有效进张”：全量节点数乘每节点用时。
"""
import argparse
import time

import numpy as np
from numba import njit

from riichiskill.hand import core as HC
from riichiskill.hand._tables import get_tables
from riichiskill.luck2 import common as C
from riichiskill.luck2.prep import YearData, run_chunk3
from riichiskill.tiles import to34

T34 = np.array([to34(t) for t in range(37)], np.int64)


@njit(cache=True, nogil=True)
def post_draw(counts, n_meld, unseen, suit_tab, hon_tab, scratch, out, only_improving, mask_a):
    """counts：drawer 的 13−3m 枚手牌（34 种）；返回处理的候选数。out[t] = (最佳打法之后的向听数, 最佳有效进张枚数)。"""
    d = np.empty(34, np.int8)
    flags = np.empty(34, np.uint8)
    n_done = 0
    for t in range(34):
        out[t, 0] = 99
        out[t, 1] = 0
        if unseen[t] <= 0 or counts[t] >= 4:
            continue
        if only_improving and ((mask_a >> t) & 1) == 0:
            continue
        counts[t] += 1
        HC._discard_into(counts, n_meld, suit_tab, hon_tab, scratch, d)
        ms = 99
        for x in range(34):
            if d[x] < ms:
                ms = d[x]
        best = 0
        for x in range(34):
            if d[x] == ms:
                counts[x] -= 1
                HC._effective_into(counts, n_meld, suit_tab, hon_tab, scratch, flags)
                uk = 0
                for y in range(34):
                    if flags[y] == 1:
                        u = unseen[y] - (1 if y == t else 0)
                        if u > 0:
                            uk += u
                if uk > best:
                    best = uk
                counts[x] += 1
        counts[t] -= 1
        out[t, 0] = ms
        out[t, 1] = best
        n_done += 1
    return n_done


@njit(cache=True, nogil=True)
def run_nodes(hand37, nmeld, n34, masks, suit_tab, hon_tab, only_improving, T34):
    n = hand37.shape[0]
    scratch = np.empty((2, 10), np.int16)
    counts = np.zeros(34, np.uint8)
    out = np.empty((34, 2), np.int16)
    tot = 0
    acc = 0
    for i in range(n):
        for t in range(34):
            counts[t] = 0
        for j in range(13):
            h = hand37[i, j]
            if h < 37:
                counts[T34[h]] += 1
        tot += post_draw(counts, nmeld[i], n34[i], suit_tab, hon_tab, scratch, out, only_improving, masks[i])
        acc += out[0, 1]
    return tot, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--year", type=int, default=2023)
    a = ap.parse_args()
    yd = YearData(a.year)
    out = run_chunk3(yd, 300, 340, debug=True)
    sel = np.random.default_rng(1).choice(out["nd"], size=min(a.nodes, out["nd"]), replace=False)
    hand = np.ascontiguousarray(out["d_hand"][sel, 0, :])           # 摸牌者的手牌在内核记录里是绝对座位，下面按座位取
    seat = out["d_ctx"][sel, 1].astype(np.int64)
    hand = np.ascontiguousarray(out["d_hand"][sel, :, :][np.arange(len(sel)), seat, :])
    nmeld = out["d_ctx"][sel, 18:22].astype(np.int64)[np.arange(len(sel)), seat].astype(np.int64)
    n37 = out["d_n37"][sel].astype(np.int64)
    n34 = np.zeros((len(sel), 34), np.int64)
    for c in range(37):
        n34[:, T34[c]] += n37[:, c]
    mask = out["d_mask"][sel][np.arange(len(sel)), seat].astype(np.int64)
    st, ht = get_tables()
    for only in (False, True):
        run_nodes(hand[:8], nmeld[:8], n34[:8], mask[:8], st, ht, only, T34)     # 编译
        t0 = time.time()
        tot, _ = run_nodes(hand, nmeld, n34, mask, st, ht, only, T34)
        dt = time.time() - t0
        us = dt / len(sel) * 1e6
        # 全量：评价期两年约 1.74 亿摸牌节点（main）、1.77 亿（rep），训练样本 1860 万
        n_eval = 2 * 1.75e8
        print(f"{'只算进张候选' if only else '全部候选'}：{len(sel)} 个节点，每个节点 {us:.0f} 微秒，平均每节点处理 {tot / len(sel):.1f} 个候选；"
              f"外推：评价期 main+rep 共 {n_eval:.2e} 个节点 → {n_eval * us * 1e-6 / 3600:.1f} 个 CPU 小时（{n_eval * us * 1e-6 / 3600 / 5:.1f} 小时 5 进程），"
              f"训练样本 1.86e7 个 → {1.86e7 * us * 1e-6 / 3600:.1f} 个 CPU 小时")
        C.note(f"pilot_ukeire {'improving' if only else 'all'}: {us:.0f} us/node", progress=False)


if __name__ == "__main__":
    main()
