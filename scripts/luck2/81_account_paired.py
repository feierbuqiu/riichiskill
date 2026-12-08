"""VAL-3a 账号级的配对比较：级别 b 与基准级 a 在同一批账号、同一次折半、同一组自助抽样上的半场预测相关之差。

用法：run.sh 81_account_paired.py --base L0 --levels L1,L4F,L5 --sets main [--tag _main]
为什么要配对：80_account.py 里各级别各自的半场预测相关的自助区间是 ±0.05 到 ±0.1，而相邻级别的差只有百分之一量级；
两个级别用同一批账号、同一个折半（单数场 / 双数场）、同一组自助抽样（1000 次，种子 5）时，差的区间窄得多。
指标与 80_account.py 相同：用一半对局的“修正后”平均顺位预测另一半的“原始”平均顺位，两个方向取平均的相关系数；
另给“两半修正后平均顺位的相关”。基准级与各级的原始成绩相同，所以原始的两半相关在各级之间没有差别。
输出：results/luck_big/summary/account_paired<后缀>.csv，并打印。
"""
import argparse
import csv
import importlib.util
import os

import numpy as np
import polars as pl

from riichiskill.luck2 import common as C

HERE = os.path.dirname(os.path.abspath(__file__))


def load_acc_module():
    spec = importlib.util.spec_from_file_location("acct80", os.path.join(HERE, "80_account.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def halves(j: pl.DataFrame) -> pl.DataFrame:
    h = (j.group_by(["account_id", "half"]).agg(pl.col("raw").mean().alias("raw"), pl.col("cor").mean().alias("cor"), pl.len().alias("n"))
         .pivot(on="half", index="account_id", values=["raw", "cor", "n"]))
    return h.sort("account_id")


def corr(u, v):
    return float(np.corrcoef(u, v)[0, 1])


def metrics(r0, r1, c0, c1):
    """半场预测（两个方向取平均）与两半修正后的相关。"""
    return 0.5 * (corr(c0, r1) + corr(c1, r0)), corr(c0, c1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="L0")
    ap.add_argument("--levels", default="L1,L4F,L5")
    ap.add_argument("--sets", default="main")
    ap.add_argument("--tag", default="_main")
    ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    m80 = load_acc_module()
    sets = [x for x in a.sets.split(",") if x]
    parts = tuple(p for p in m80.PARTS if p[0] in sets)
    names = [a.base] + [x for x in a.levels.split(",") if x]
    H = {}
    for L in names:
        H[L] = halves(m80.load(L, parts))
        C.note(f"81_account_paired 读入 {L}：{H[L].height} 个账号", progress=False)
    ref = H[a.base]["account_id"].to_numpy()
    for L in names[1:]:
        assert np.array_equal(H[L]["account_id"].to_numpy(), ref), f"{L} 的账号与 {a.base} 不一致"
        assert np.array_equal(H[L]["n_0"].to_numpy(), H[a.base]["n_0"].to_numpy()), f"{L} 的半场局数与 {a.base} 不一致"
    n_tot = (H[a.base]["n_0"] + H[a.base]["n_1"]).to_numpy()
    rng = np.random.default_rng(5)
    rows = []
    for lo in (400, 1000, 2000, 3000):
        sel = np.nonzero(n_tot >= lo)[0]
        r0, r1 = (H[a.base][k].to_numpy()[sel] for k in ("raw_0", "raw_1"))
        cc = {L: (H[L]["cor_0"].to_numpy()[sel], H[L]["cor_1"].to_numpy()[sel]) for L in names}
        idxs = [rng.integers(0, len(sel), len(sel)) for _ in range(a.nboot)]
        full = {L: metrics(r0, r1, *cc[L]) for L in names}
        boot = {L: np.array([metrics(r0[ix], r1[ix], cc[L][0][ix], cc[L][1][ix]) for ix in idxs]) for L in names}
        for L in names[1:]:
            d_pred = boot[L][:, 0] - boot[a.base][:, 0]
            d_two = boot[L][:, 1] - boot[a.base][:, 1]
            rows.append([L, a.base, lo, len(sel), full[a.base][0], full[L][0], full[L][0] - full[a.base][0],
                         float(np.quantile(d_pred, .025)), float(np.quantile(d_pred, .975)),
                         full[a.base][1], full[L][1], full[L][1] - full[a.base][1],
                         float(np.quantile(d_two, .025)), float(np.quantile(d_two, .975))])
    header = ["级", "基准级", "至少半庄数", "账号数", "基准级半场预测", "该级半场预测", "差", "差的下限", "差的上限",
              "基准级两半修正后相关", "该级两半修正后相关", "差", "差的下限", "差的上限"]
    for r in rows:
        print(f"{r[0]} 对 {r[1]}，至少 {r[2]} 个半庄（{r[3]} 个账号）：半场预测 {r[4]:.3f} → {r[5]:.3f}，差 {r[6]:+.4f} [{r[7]:+.4f}, {r[8]:+.4f}]；"
              f"两半修正后相关 {r[9]:.3f} → {r[10]:.3f}，差 {r[11]:+.4f} [{r[12]:+.4f}, {r[13]:+.4f}]")
    out = C.RESULTS / "summary" / f"account_paired{a.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[f"{x:.6g}" if isinstance(x, float) else x for x in r] for r in rows])
    C.note(f"81_account_paired 完成：{out}")


if __name__ == "__main__":
    main()
