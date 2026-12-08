# -*- coding: utf-8 -*-
"""T11-PERM 补充：账号的局数与修正项均值的关系（说明为什么按局数配对的打乱不能当零分布）。

表 11 各行检验的目标是逐局修正项 L。账号的局数是运气的后果（运气差的账号很快降段离开），所以局数少的账号 L 的均值为负，局数多的账号为正，
而赛前特征又与局数相关（历史局数、技术分、段位）。按局数配对的打乱（exchange_sizematched）把这条关系留在零分布里，使 z 偏向正；
任意配对的打乱（exchange_all）把它打散，与“L 的条件均值在已知赛前信息后为零”这一假设一致。
这里只用真实数据，列出每一行里账号按局数分档后的 L 均值（每个座位一票，标准误按账号聚类），每档账号数不少于 20。
输出 results/t11_perm/table11_size_vs_correction.csv。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t11_perm_lib as LIB  # noqa: E402
import t11_perm_ms as MS  # noqa: E402
import t11_perm_th as TH  # noqa: E402

MAIN = ["th_dev_7dan", "th_2025_7dan", "th_2025_avgrank", "ms_throne_2026", "ms_jade_oot"]
EDGES = [1, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 10 ** 9]        # 账号局数（该行检验用到的座位数）的分档下界


def table(case: str, row: int, size: np.ndarray, Ssum: np.ndarray, label: str) -> list[dict]:
    """size[a]、Ssum[a]：账号 a 参与检验的座位数与这些座位上 L 的和。档内账号数不足 20 的并入前一档。"""
    bins = np.digitize(size, EDGES[1:-1])                      # 0..len(EDGES)-2
    nb = len(EDGES) - 1
    cnt = np.bincount(bins, minlength=nb)
    keep = [b for b in range(nb) if cnt[b] > 0]
    groups: list[list[int]] = []
    for b in keep:
        if groups and (cnt[b] < 20 or sum(cnt[x] for x in groups[-1]) < 20):
            groups[-1].append(b)
        else:
            groups.append([b])
    if len(groups) > 1 and sum(cnt[x] for x in groups[-1]) < 20:
        groups[-2].extend(groups.pop())
    rows = []
    for g in groups:
        m = np.isin(bins, g)
        n_tot = float(size[m].sum())
        mean = float(Ssum[m].sum() / n_tot)
        se = float(np.sqrt(((Ssum[m] - mean * size[m]) ** 2).sum()) / n_tot)
        lo, hi = EDGES[min(g)], EDGES[max(g) + 1] - 1
        rows.append(dict(row=row, case=case, data=label, size_bin=f"{lo}-{hi if hi < 10 ** 8 else 'more'}", n_accounts=int(m.sum()), n_seats=int(n_tot),
                         mean_correction=mean, se_clustered=se, z=mean / se))
    return rows


def main() -> None:
    t0 = time.time()
    out = []
    for i, name in enumerate(MAIN, 1):
        if name.startswith("th_"):
            row_id, label, builder, _ = TH.CASES[name]
            d = builder()
            off, L, valid = d["off"], d["L"], d["valid"]
            acc_of_row = np.repeat(np.arange(len(off) - 1), np.diff(off))
            size = np.bincount(acc_of_row[valid], minlength=len(off) - 1).astype(np.float64)       # 有效座位数
            Ssum = np.bincount(acc_of_row[valid], weights=L[valid], minlength=len(off) - 1)
            m = size > 0
            out += table(name, i, size[m], Ssum[m], label)
        else:
            row_id, label, builder = MS.CASES[name]
            X, y, acc = builder()
            uacc, inv = np.unique(acc, return_inverse=True)
            size = np.bincount(inv).astype(np.float64)
            Ssum = np.bincount(inv, weights=y)
            out += table(name, i, size, Ssum, label)
        LIB.note(f"[{name}] 账号局数分档的修正项均值完成（{time.time() - t0:.0f} 秒）")
    assert all(r["n_accounts"] >= 20 for r in out)
    LIB.write_csv(LIB.OUT / "table11_size_vs_correction.csv", out)
    LIB.note(f"局数与修正项均值的关系完成 → {LIB.OUT / 'table11_size_vs_correction.csv'}")


if __name__ == "__main__":
    main()
