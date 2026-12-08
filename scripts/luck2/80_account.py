"""VAL-3a 账号级检验（照 scripts/checks/recheck_val2_splithalf.py 的做法，对某一级的导出修正项重算）。

用法：run.sh 80_account.py --level L0 [--min-games 1000]
数据：~/riichiskill/runs/luck_big/corrections/<级>_<集合>_<年>.parquet（rep：2021、2022；main：2023、2024）与目录库的账号编号与日期
      （只用账号编号，不碰名字）。四个年份合在一起算折半检验，口径与总控的复核完全相同，所以第 0 级应当复现 VAL-2 的数。
输出：results/luck_big/<级>/account_checks.csv（长表）与 account_checks.txt。
内容：
  一、逐账号方差比（按半庄数加权）：四年合并，至少 500 / 1000 / 2000 / 4000 个半庄；main、rep 各自（两年）至少 1000 个半庄；
  二、折半：每个账号的对局按时间排，单数场一半、双数场一半。用一半的修正后成绩预测另一半的“原始”成绩的相关（对比用原始成绩预测）；
      两半修正后成绩的相关（对比原始成绩）；95% 区间用账号的自助法（1000 次，种子 5）；
  三、同一账号两半的修正项均值的相关（应与零无差别）与账号间修正项均值超出抽样噪声的部分。
"""
import argparse
import os

import numpy as np
import polars as pl

from riichiskill.luck2 import common as C

B = os.path.expanduser("~/riichiskill")
CATS = list(C.CATS)
PARTS = (("rep", 2021), ("rep", 2022), ("main", 2023), ("main", 2024))


def load(level: str, parts) -> pl.DataFrame:
    d = pl.concat([pl.read_parquet(f"{B}/runs/luck_big/corrections/{level}_{t}_{y}.parquet").with_columns(pl.lit(t).alias("set"))
                   for t, y in parts])
    s = pl.concat([pl.read_parquet(f"{B}/catalog/seats/{y}.parquet", columns=["game_id", "seat", "account_id", "date"])
                   for y in sorted({y for _, y in parts})])
    j = d.join(s, on=["game_id", "seat"], how="inner").sort(["account_id", "date", "game_id"])
    fr = j["final_rank"].to_numpy().astype(float)
    if fr.min() == 0:
        fr += 1
    luck = sum(k * j[f"{c}_r{k}"].to_numpy().astype(float) for c in CATS for k in (1, 2, 3, 4))
    return j.with_columns(pl.Series("raw", fr), pl.Series("cor", fr - luck), pl.Series("luck", luck),
                          (pl.int_range(pl.len()).over("account_id") % 2).alias("half"))


def per_account_ratio(j: pl.DataFrame, lo: int):
    a = j.group_by("account_id").agg(pl.len().alias("n"), pl.col("raw").var().alias("vr"), pl.col("cor").var().alias("vc"))
    b = a.filter(pl.col("n") >= lo)
    if b.height == 0:
        return 0, float("nan"), float("nan"), float("nan")
    w = b["n"].to_numpy()
    r = b["vc"].to_numpy() / b["vr"].to_numpy()
    return b.height, float(np.average(r, weights=w)), float(r.min()), float(r.max())


def corr(u, v):
    return float(np.corrcoef(u, v)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--min-games", type=int, default=1000)
    ap.add_argument("--sets", default="rep,main", help="用哪些集合的导出文件（rep,main = 2021–2024 四年合并，与总控复核一致；只做了 main 的级用 --sets main）")
    ap.add_argument("--out-suffix", default="", help="输出文件名的后缀（account_checks<后缀>.csv/.txt）；不同集合组合的结果并排比较时用，默认写 account_checks.csv（90_summary.py 读这个）")
    a = ap.parse_args()
    sets = [x for x in a.sets.split(",") if x]
    parts = tuple(p for p in PARTS if p[0] in sets)
    span = f"{parts[0][1]}–{parts[-1][1]} 合并"
    out = C.RESULTS / a.level
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    lines = []

    def emit(item, scope, val, lo=None, hi=None, note=""):
        rows.append(dict(项目=item, 范围=scope, 值=val, 区间下限=lo, 区间上限=hi, 备注=note))

    # ---- 一、逐账号方差比
    j = load(a.level, parts)
    lines.append(f"{a.level}：{span} {j.height} 个（对局，座位），整体方差比 {j['cor'].var() / j['raw'].var():.4f}")
    emit("整体方差比", span, j["cor"].var() / j["raw"].var())
    for lo in (500, 1000, 2000, 4000):
        n, m, mn, mx = per_account_ratio(j, lo)
        emit("逐账号方差比（按半庄数加权）", f"{span}，至少 {lo} 个半庄", m, mn, mx, f"{n} 个账号；区间列是单个账号的最小与最大")
        lines.append(f"  逐账号方差比，至少 {lo} 个半庄的 {n} 个账号：{m:.4f}（单个账号 {mn:.3f}–{mx:.3f}）")
    for s in ("main", "rep"):
        if s not in sets:
            continue
        js = j.filter(pl.col("set") == s)
        n, m, mn, mx = per_account_ratio(js, a.min_games)
        emit("逐账号方差比（按半庄数加权）", f"{s} 评价期，至少 {a.min_games} 个半庄", m, mn, mx, f"{n} 个账号；区间列是单个账号的最小与最大")
        lines.append(f"  {s} 评价期，至少 {a.min_games} 个半庄的 {n} 个账号：{m:.4f}（单个账号 {mn:.3f}–{mx:.3f}）")

    # ---- 二、折半
    h = (j.group_by(["account_id", "half"]).agg(pl.col("raw").mean().alias("raw"), pl.col("cor").mean().alias("cor"), pl.len().alias("n"))
         .pivot(on="half", index="account_id", values=["raw", "cor", "n"]))
    rng = np.random.default_rng(5)
    for lo in (400, 1000, 2000, 3000):
        x = h.filter((pl.col("n_0") + pl.col("n_1")) >= lo)
        r0, r1, c0, c1 = (x[k].to_numpy() for k in ("raw_0", "raw_1", "cor_0", "cor_1"))

        def stats(idx):
            return (corr(r0[idx], r1[idx]), corr(c0[idx], c1[idx]),
                    0.5 * (corr(r0[idx], r1[idx]) + corr(r1[idx], r0[idx])),
                    0.5 * (corr(c0[idx], r1[idx]) + corr(c1[idx], r0[idx])))
        full = stats(np.arange(len(r0)))
        bs = np.array([stats(rng.integers(0, len(r0), len(r0))) for _ in range(1000)])
        q = np.quantile(bs, [0.025, 0.975], axis=0)
        dd = bs[:, 3] - bs[:, 2]
        d2 = bs[:, 1] - bs[:, 0]
        scope = f"至少 {lo} 个半庄，{len(r0)} 个账号"
        emit("两半原始平均顺位的相关", scope, full[0], q[0][0], q[1][0])
        emit("两半修正后平均顺位的相关", scope, full[1], q[0][1], q[1][1])
        emit("修正后与原始的两半相关之差", scope, full[1] - full[0], np.quantile(d2, 0.025), np.quantile(d2, 0.975))
        emit("用一半的原始成绩预测另一半的原始成绩", scope, full[2], q[0][2], q[1][2])
        emit("用一半的修正后成绩预测另一半的原始成绩", scope, full[3], q[0][3], q[1][3])
        emit("预测另一半原始成绩：修正后减原始", scope, full[3] - full[2], np.quantile(dd, 0.025), np.quantile(dd, 0.975))
        lines.append(f"  至少 {lo} 个半庄（{len(r0)} 个账号）：两半相关 原始 {full[0]:.3f}，修正后 {full[1]:.3f}；"
                     f"预测另一半原始成绩 原始 {full[2]:.3f}，修正后 {full[3]:.3f}（差 {full[3] - full[2]:+.3f} "
                     f"[{np.quantile(dd, .025):+.3f}, {np.quantile(dd, .975):+.3f}]）")

    # ---- 三、修正项本身在账号上有没有固定的偏向
    hl = (j.group_by(["account_id", "half"]).agg(pl.col("luck").mean().alias("l"), pl.len().alias("n"))
          .pivot(on="half", index="account_id", values=["l", "n"]))
    al = j.group_by("account_id").agg(pl.col("luck").mean().alias("m"), pl.col("luck").var().alias("v"), pl.len().alias("n"))
    for lo in (400, 1000, 2000, 3000):
        x = hl.filter((pl.col("n_0") + pl.col("n_1")) >= lo)
        l0, l1 = x["l_0"].to_numpy(), x["l_1"].to_numpy()
        r = corr(l0, l1)
        bs = [corr(l0[idx], l1[idx]) for idx in (rng.integers(0, len(l0), len(l0)) for _ in range(1000))]
        y = al.filter(pl.col("n") >= lo)
        m, v, n = y["m"].to_numpy(), y["v"].to_numpy(), y["n"].to_numpy()
        exc = m.var(ddof=1) - (v / n).mean()
        eb = []
        for _ in range(1000):
            idx = rng.integers(0, len(m), len(m))
            eb.append(m[idx].var(ddof=1) - (v[idx] / n[idx]).mean())
        qq = np.quantile(eb, [0.025, 0.975])
        sd = lambda t: float(np.sign(t) * np.sqrt(abs(t)))
        scope = f"至少 {lo} 个半庄，{len(l0)} 个账号"
        emit("两半修正项均值的相关", scope, r, np.quantile(bs, .025), np.quantile(bs, .975))
        emit("账号间修正项均值超出抽样噪声的部分（标准差）", scope, sd(exc), sd(qq[0]), sd(qq[1]))
        lines.append(f"  修正项均值，至少 {lo} 个半庄（{len(l0)} 个账号）：两半相关 {r:+.3f} [{np.quantile(bs, .025):+.3f}, {np.quantile(bs, .975):+.3f}]；"
                     f"账号间超出噪声的标准差 {sd(exc):+.4f} [{sd(qq[0]):+.4f}, {sd(qq[1]):+.4f}]")
    pl.DataFrame(rows).write_csv(out / f"account_checks{a.out_suffix}.csv")
    (out / f"account_checks{a.out_suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    C.note(f"80_account {a.level} 完成：{out / f'account_checks{a.out_suffix}.csv'}")


if __name__ == "__main__":
    main()
