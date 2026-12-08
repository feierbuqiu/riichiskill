"""MS-4 第二步的小试验：微调后的摸牌网络（只改摸牌网络）在另一折的前 N 个对局上的方差比，与第一步（天凤的网络原样）在同一批对局上的方差比，配对刀切。

用法（run.sh 31_pilot.py ...）：--pilot-tag P1 --base-tag A0 --room throne --year 2023 [--threshold 0.005]
  微调组：摸牌项取自 apply/<微调标签>_<房间>-<年份>_s*.npz，其余四类（起家、配牌、指示牌、里宝）与第一步相同；
  比较量：摸牌一类单独（Y − 摸牌项）与五类合计（Y − 五类），三种计分，β = 1，平均顺位的 Δ（微调 − 第一步）小于 −0.005 才算值得做全量。
"""
import argparse
import csv
import glob
import json

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import export as X
from riichiskill.ms.luck import stats as S

NB = S.NB


def block_sums(z: np.ndarray, blk: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(blk, minlength=NB) * z.shape[1], np.bincount(blk, weights=z.sum(1), minlength=NB),
                     np.bincount(blk, weights=(z * z).sum(1), minlength=NB)], axis=1)


def var_of(a: np.ndarray) -> float:
    n, s1, s2 = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
    return float(s2 / n - (s1 / n) ** 2)


def paired(Y_b, Z0_b, Z1_b):
    """比值 Z/Y 的方差比与配对刀切：返回 (r0, r1, Δ, SE_Δ, SE0, SE1)。"""
    def ratios(mask):
        v = var_of(Y_b[mask])
        return var_of(Z0_b[mask]) / v, var_of(Z1_b[mask]) / v
    full = np.ones(NB, bool)
    r0, r1 = ratios(full)
    d0, d1, dd = [], [], []
    for i in range(NB):
        m = full.copy()
        m[i] = False
        a, b = ratios(m)
        d0.append(a)
        d1.append(b)
        dd.append(b - a)
    se = lambda v: float(np.sqrt((NB - 1) / NB * ((np.array(v) - np.mean(v)) ** 2).sum()))
    return r0, r1, r1 - r0, se(dd), se(d0), se(d1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-tag", default="P1")
    ap.add_argument("--base-tag", default="A0")
    ap.add_argument("--room", default="throne")
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--threshold", type=float, default=0.005)
    ap.add_argument("--suffix", default=None)
    a = ap.parse_args()
    suf = a.suffix or a.pilot_tag
    name = C.ry_name(a.room, a.year)
    yd = D.MsYear(a.room, a.year, need_feats=False)
    files = sorted(glob.glob(str(C.RUN / "apply" / f"{a.pilot_tag}_{name}_s*.npz")), key=lambda f: int(f.rsplit("_s", 1)[1][:-4]))
    sh = X.load_shards(files)
    gi = np.unique(sh["games"])
    klo = yd.g["kyoku_lo"].astype(np.int64)
    kept = np.nonzero(yd.gt["keep"])[0]
    pos = np.searchsorted(kept, gi)
    assert (kept[pos] == gi).all()
    d0 = S.read_export(C.RUN / "corrections" / f"{a.base_tag}_{a.room}_{a.year}.parquet")
    ranks = d0["ranks"][pos]
    draw1 = X.game_sums(sh["rows"], sh["draw"], klo, gi, strict=True)
    base = {c: d0[c][pos] for c in C.CATS}
    ng = len(gi)
    blk = (np.arange(ng) * NB // ng).astype(np.int64)
    rows = []
    for m, w in C.METRICS.items():
        Y = w[ranks]
        c0 = {c: base[c] @ w for c in C.CATS}
        c1 = dict(c0)
        c1["draw"] = draw1 @ w
        for lab, cats in (("摸牌一类", ["draw"]), ("五类合计", list(C.CATS)), ("节点四类合计", list(C.NODE_CATS))):
            Z0 = Y - sum(c0[c] for c in cats)
            Z1 = Y - sum(c1[c] for c in cats)
            r0, r1, dlt, se, se0, se1 = paired(block_sums(Y, blk), block_sums(Z0, blk), block_sums(Z1, blk))
            rows.append([f"{a.room} {a.year} 折{int(yd.gt['fold'][gi[0]])} 前 {ng} 个对局", lab, C.METRIC_ZH[m], r0, se0, r1, se1, dlt, se])
    out = C.RESULTS / f"pilot_{suf}.csv"
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["对局", "比较量", "计分", "第一步方差比", "刀切SE", "微调方差比", "刀切SE", "差(微调−第一步)", "配对刀切SE"])
        for r in rows:
            wr.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    key = [r for r in rows if r[1] == "五类合计" and r[2] == C.METRIC_ZH["mean_rank"]][0]
    keyd = [r for r in rows if r[1] == "摸牌一类" and r[2] == C.METRIC_ZH["mean_rank"]][0]
    go = key[7] < -a.threshold
    C.note(f"31_pilot {a.pilot_tag}: {ng} 个对局，平均顺位 五类合计 {key[3]:.5f} → {key[5]:.5f}（差 {key[7]:+.5f} ± {key[8]:.5f}），"
           f"摸牌一类 {keyd[3]:.5f} → {keyd[5]:.5f}（差 {keyd[7]:+.5f} ± {keyd[8]:.5f}）；阈值 −{a.threshold}：{'做全量' if go else '停在第一步'}")
    print(json.dumps(dict(go=bool(go), delta_total=key[7], se_total=key[8], delta_draw=keyd[7], se_draw=keyd[8])))


if __name__ == "__main__":
    main()
