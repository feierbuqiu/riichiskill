"""MS-4 素点部分：完整的王座之间规则得分（雀圣二）的方差比，三种情形。

得分 S = 向上取整((终局点数 − 25000) ÷ 1000 + 马点) + 段位分 = 名次权重 W[名次]（W = +135/+65/−5/−240）+ 向上取整((终局点数 − 25000) ÷ 1000)；
素点部分 P = 向上取整((终局点数 − 25000) ÷ 1000)；名次部分 R = W[名次]。修正项：每类随机节点的名次修正项 C_rank（投影到 W）与素点修正项 C_pts（千点，
每点得分 1 分，系数 1），β = 1。

三种情形（分母都是完整得分 S 的原始方差）：
  1. 只修正名次部分：Z1 = S − C_rank（五类合计）；
  2. 名次部分加素点部分：Z2 = S − C_rank − C_pts（五类合计）；
  3. 与只取决于名次的那一版对照：R 的方差比 Var(R − C_rank)/Var(R)（分母是 R 的原始方差）。
另给：素点部分 P 的方差比（P − C_pts 对 P）与各类素点修正项单独的作用，Z2 对 Z1 的差（配对 100 块刀切）。

用法（run.sh 34_fullscore.py ...）：--tag A1 [--suffix A1] [--rooms throne:2019-2024,jade:2019-2020]
输入：corrections/<标签>_<房间>_<年份>.parquet（要有 <类>_pts 列）+ 对局表（终局点数）。输出：results/ms4/fullscore_<后缀>.csv，不含账号。
"""
import argparse
import csv

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import stats as S
from riichiskill.ms.luck.cli import parse_rooms

NB = S.NB
W = C.METRICS["throne_rank"]
CATN = S.CAT_NAME


def block_sums(z: np.ndarray, blk: np.ndarray) -> np.ndarray:
    return np.stack([np.bincount(blk, minlength=NB) * z.shape[1], np.bincount(blk, weights=z.sum(1), minlength=NB),
                     np.bincount(blk, weights=(z * z).sum(1), minlength=NB)], axis=1)


def var_of(a: np.ndarray) -> float:
    n, s1, s2 = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
    return float(s2 / n - (s1 / n) ** 2)


def jack(fn):
    """fn(mask) → 标量；返回 (全样本值, 100 块刀切标准误)。"""
    full = fn(np.ones(NB, bool))
    v = []
    for i in range(NB):
        m = np.ones(NB, bool)
        m[i] = False
        v.append(fn(m))
    v = np.array(v)
    return float(full), float(np.sqrt((NB - 1) / NB * ((v - v.mean()) ** 2).sum()))


class Scope:
    def __init__(self, ng_total: int):
        self.ng_total = ng_total
        self.off = 0
        self.a = {}

    def add(self, key, z, blk):
        a = self.a.setdefault(key, np.zeros((NB, 3)))
        a += block_sums(z, blk)

    def add_year(self, d: dict, fp: np.ndarray):
        ng = d["ng"]
        blk = ((np.arange(ng) + self.off) * NB // self.ng_total).astype(np.int64)
        r = d["ranks"]
        x = (fp.astype(np.float64) - 25000.0) / 1000.0
        P = np.ceil(x - 1e-9)                                      # 素点部分
        R = W[r]                                                   # 名次部分
        Sfull = R + P
        Cr = {c: d[c] @ W for c in C.CATS}
        Cp = {c: d[f"{c}_pts"] for c in C.CATS}
        Crt = sum(Cr.values())
        Cpt = sum(Cp.values())
        self.add("S", Sfull, blk)
        self.add("Z1", Sfull - Crt, blk)
        self.add("Z2", Sfull - Crt - Cpt, blk)
        self.add("R", R, blk)
        self.add("Rc", R - Crt, blk)
        self.add("P", P, blk)
        self.add("Pc", P - Cpt, blk)
        self.add("Pd", x, blk)
        self.add("Pdc", x - Cpt, blk)
        for c in C.CATS:
            self.add(("S_pts", c), Sfull - Crt - Cp[c], blk)       # 名次部分五类合计 + 这一类的素点修正
            self.add(("Pc", c), P - Cp[c], blk)
        # 不含起家项的节点四类
        self.add("Z1n", Sfull - (Crt - Cr["start"]), blk)
        self.add("Z2n", Sfull - (Crt - Cr["start"]) - (Cpt - Cp["start"]), blk)
        self.off += ng

    def ratio(self, num, den):
        a, b = self.a[num], self.a[den]
        return jack(lambda m: var_of(a[m]) / var_of(b[m]))

    def diff(self, n1, n0, den):
        a1, a0, b = self.a[n1], self.a[n0], self.a[den]
        return jack(lambda m: (var_of(a1[m]) - var_of(a0[m])) / var_of(b[m]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    a = ap.parse_args()
    suf = a.suffix or a.tag
    ry = parse_rooms(a.rooms)
    exp = {(r, y): C.RUN / "corrections" / f"{a.tag}_{r}_{y}.parquet" for r, y in ry}
    import pyarrow.parquet as pq
    ng = {k: pq.ParquetFile(p).metadata.num_rows // 4 for k, p in exp.items()}
    scopes = {f"{r} {y}": [(r, y)] for r, y in ry}
    for room in ("throne", "jade"):
        ks = [k for k in ry if k[0] == room]
        if ks:
            scopes[f"{room} 合计"] = ks
    scopes["A 通道合计"] = list(ry)
    acc = {n: Scope(sum(ng[k] for k in ks)) for n, ks in scopes.items()}
    for k in ry:
        d = S.read_export(exp[k])
        gt = D.game_table(*k)
        gi = np.nonzero(gt["keep"])[0]
        ids = np.array([x.decode() for x in gt["game_id"][gi]], dtype=object)
        assert len(gi) == d["ng"] and (ids == d["game_id"]).all(), f"{k}: 导出表与对局表不一致"
        fp = gt["pts"][gi]
        for n, ks in scopes.items():
            if k in ks:
                acc[n].add_year(d, fp)
        C.note(f"34_fullscore {a.tag} {k[0]}-{k[1]} 完成", progress=False)
    rows = []
    for n, sc in acc.items():
        v0 = var_of(sc.a["S"])
        vr = var_of(sc.a["R"])
        vp = var_of(sc.a["P"])
        base = [n, sc.ng_total]
        for lab, num, den, vd in (
                ("完整得分 原始", "S", "S", v0),
                ("情形1 只修正名次部分（五类合计）", "Z1", "S", v0),
                ("情形2 名次部分加素点部分（五类合计）", "Z2", "S", v0),
                ("情形3 只取决于名次的那一版：名次部分的得分，五类合计", "Rc", "R", vr),
                ("素点部分 向上取整(终局点数−25000)÷1000：用素点修正项（五类合计）", "Pc", "P", vp),
                ("素点部分 不取整 (终局点数−25000)÷1000：用素点修正项（五类合计）", "Pdc", "Pd", var_of(sc.a["Pd"])),
                ("完整得分 节点四类（不含起家）只修正名次部分", "Z1n", "S", v0),
                ("完整得分 节点四类（不含起家）名次加素点", "Z2n", "S", v0)):
            r, se = sc.ratio(num, den)
            rows.append(base + [lab, vd, r, se])
        for c in C.CATS:
            r, se = sc.ratio(("S_pts", c), "S")
            rows.append(base + [f"情形2 的分解：名次部分五类合计 + 只加{CATN[c]}类素点修正", var_of(sc.a["S"]), r, se])
            r, se = sc.ratio(("Pc", c), "P")
            rows.append(base + [f"素点部分 只用{CATN[c]}类素点修正", vp, r, se])
        d2, se2 = sc.diff("Z2", "Z1", "S")
        rows.append(base + ["情形2 减 情形1（方差比之差，配对刀切）", v0, d2, se2])
    path = C.RESULTS / f"fullscore_{suf}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["范围", "对局数", "得分版本", "分母的原始方差", "方差比(β=1)", "刀切SE"])
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    for r in rows:
        if r[0] in ("throne 合计", "A 通道合计") and (r[2].startswith("情形") or r[2].startswith("完整")) and "分解" not in r[2]:
            C.note(f"34_fullscore {a.tag} {r[0]} {r[2]}: {r[4]:.5f} ± {r[5]:.5f}", progress=False)
    C.note(f"34_fullscore {a.tag}: 已写 {path}", progress=False)


if __name__ == "__main__":
    main()
