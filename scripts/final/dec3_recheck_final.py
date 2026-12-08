# -*- coding: utf-8 -*-
"""DEC-FINAL（Tier-2）：scripts/checks/dec3_recheck.py 的终局成绩版——独立于 d3eval / d3_60_tables 的第二条算路，用来核对新表的数。

与旧版的差别只有裁判与范围：
  · 账号的半庄次序、座位、日期来自目录库座位表；只留 jade_final_rows.parquet 里有终局成绩的座位，且日期不晚于 2024-08-19（论文 §7.11）；
  · 裁判（结果量）= 终局成绩 yf（原始）与 yf − L_final（修正后）两种，各算一遍；旧版的截断成绩不再用；
  · 技术分取自幸存的 techscore_jade_ext_all.parquet（批次 b1、b2、b3；原 seat_tech3_jade.parquet 已于 2026-12-07 15:04 的清理中删除）；
  · 隔离核对（旧版第五节）与裁判无关，不重做。
算法、种子（11）、自助重抽样次数（400）、窗口、权重与旧版相同。只输出汇总数。
用法（WSL）：bash scripts/final/dfinal_py.sh scripts/final/dec3_recheck_final.py > results/dec_final/dec3_recheck_final.txt
"""
import glob
import os
import numpy as np
import polars as pl

B = os.path.expanduser("~/riichiskill/ms")
FINAL = f"{B}/runs/final/jade_final_rows.parquet"
TECH = f"{B}/runs/dec5/ext/techscore_jade_ext_all.parquet"
CUT_DAY = 19954          # 2024-08-19
WT = [135.0, 65.0, -5.0, -240.0]

# ---------- 玉之间：目录库座位表 → 次序；终局成绩 ----------
seats = pl.concat([pl.read_parquet(f, columns=["game_id", "seat", "account_id", "date", "game_no"]).with_columns(pl.col("seat").cast(pl.Int8))
                   for f in sorted(glob.glob(f"{B}/catalog/seats/jade-20*.parquet")) if int(f[-12:-8]) <= 2024])
n0 = seats.height
seats = seats.drop_nulls(["account_id"])
fr = pl.read_parquet(FINAL, columns=["game_id", "seat", "yf", "L_final"]).with_columns(pl.col("seat").cast(pl.Int8))
seats = seats.join(fr, on=["game_id", "seat"], how="inner")
n1 = seats.height
seats = seats.filter(pl.col("date").to_physical() <= CUT_DAY).sort(["account_id", "date", "game_no", "game_id", "seat"])
print(f"玉之间座位记录 {n0:,}；有终局成绩的 {n1:,}；日期不晚于 2024-08-19 的 {seats.height:,}")
tech = (pl.read_parquet(TECH, columns=["game_id", "seat", "acc", "pos", "G", "grp", "scored_by", "tech_J", "n_dec", "batch"])
        .filter(pl.col("batch").is_in(["b1", "b2", "b3"])).with_columns(pl.col("seat").cast(pl.Int8)).drop("batch"))
print(f"技术分表 {tech.height:,} 行，账号 {tech['acc'].n_unique():,}，（对局，座位）重复 {tech.height - tech.select(['game_id', 'seat']).unique().height}")
df = seats.join(tech, on=["game_id", "seat"], how="left")
acc = df["account_id"].to_numpy().astype(np.int64)
start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
end = np.r_[start[1:], len(acc)]
ng = end - start
aidx = np.repeat(np.arange(len(ng)), ng)
mypos = np.arange(len(acc)) - np.repeat(start, ng)
yf = df["yf"].to_numpy().astype(float)
lf = df["L_final"].to_numpy().astype(float)
REF = {"修正后（yf − L_final）": yf - lf, "原始（yf）": yf}
has = df["pos"].is_not_null().to_numpy()
tp = df["pos"].fill_null(-1).to_numpy()
tj = df["tech_J"].fill_null(0.0).to_numpy().astype(float)
grow = df["grp"].fill_null(-1).to_numpy()
sb = df["scored_by"].fill_null(-1).to_numpy()
print("\n===== 一、次序与覆盖 =====")
print(f"账号数：至少 100 个半庄 {int((ng >= 100).sum()):,}，至少 101 个 {int((ng >= 101).sum()):,}，至少 201 个 {int((ng >= 201).sum()):,}，至少 501 个 {int((ng >= 501).sum()):,}")
print(f"接上技术分的行 {int(has.sum()):,}（技术分表 {tech.height:,} 行）；账号编号一致 {(df['acc'].fill_null(-1).to_numpy()[has] == acc[has]).mean():.6f}；"
      f"“第几个半庄”与技术分表里的一致 {(tp[has] == mypos[has]).mean():.6f}（不一致 {int((tp[has] != mypos[has]).sum())} 行；个别对局没有终局成绩使位置前移）")
print(f"打分网络 = 1 − 账号组号：{bool((sb[has] == 1 - grow[has]).all())}")
ga = np.full(len(ng), -1)
ga[aidx[has]] = grow[has]
for lo, hi, nm in ((100, 200, "100–200 个半庄"), (201, 10 ** 9, "至少 201 个半庄")):
    m = (ng[aidx] >= lo) & (ng[aidx] <= hi) & (mypos < 200)
    print(f"{nm}的账号：前 200 个半庄共 {int(m.sum()):,} 行，有技术分的 {int((m & has).sum()):,} 行（{(m & has).sum() / m.sum():.5f}）")


def wst(p, c, w):
    w = w / w.sum()
    pm, cm = (w * p).sum(), (w * c).sum()
    cv = (w * (p - pm) * (c - cm)).sum()
    vp = (w * (p - pm) ** 2).sum()
    return cv * cv / vp, cv / vp, cv / np.sqrt(vp * (w * (c - cm) ** 2).sum())


def acc_sums(mask, val):
    return np.bincount(aidx[mask], val[mask], len(ng))


for rname, y in REF.items():
    rng = np.random.default_rng(11)
    print(f"\n===== 二、主表（裁判 = 其后的{rname}成绩，玉之间权重；只用 2024-08-19 以前） =====")
    for N, need in ((50, 100), (100, 101), (200, 201), (500, 501)):
        sel = np.flatnonzero((ng >= need) & (ga >= 0))
        lo = mypos < N
        rec = acc_sums(lo, y)[sel] / N
        fn = np.bincount(aidx[~lo], minlength=len(ng))[sel].astype(float)
        fy = acc_sums(~lo, y)[sel] / np.maximum(fn, 1)
        nt = np.bincount(aidx[lo & has], minlength=len(ng))[sel]
        t = acc_sums(lo & has, tj)[sel] / np.maximum(nt, 1)
        g = ga[sel]
        for k in (0, 1):
            t[g == k] -= t[g == k].mean()
        ok = (fn > 0) & (nt > 0)
        rec, fy, fn, t = rec[ok], fy[ok], fn[ok], t[ok]
        n_a = ng[sel][ok]
        ss = np.bincount(aidx, y * y, len(ng))[sel][ok] - (np.bincount(aidx, y, len(ng))[sel][ok]) ** 2 / n_a
        s2 = ss.sum() / (n_a.sum() - len(n_a))

        def st(ix):
            Vr = wst(rec[ix], fy[ix], fn[ix])[0]
            Vt, sl, _ = wst(t[ix], fy[ix], fn[ix])
            t2 = (Vr + np.sqrt(Vr * Vr + 4 * Vr * s2 / N)) / 2
            return np.array([Vr, Vt, t2, Vr / t2, Vt / t2, sl])
        v = st(np.arange(len(rec)))
        bs = np.array([st(rng.integers(0, len(rec), len(rec))) for _ in range(400)])
        ci = np.percentile(bs, [2.5, 97.5], axis=0)
        print(f"N={N}：账号 {len(rec):,}（技术分覆盖前 N 个半庄 {nt[ok].sum() / (N * len(rec)):.4f}），s² {s2:,.0f}；成绩记录 V {v[0]:.2f} [{ci[0,0]:.2f}, {ci[1,0]:.2f}]；"
              f"技术分 V {v[1]:.2f} [{ci[0,1]:.2f}, {ci[1,1]:.2f}]；τ² {v[2]:.2f}；占比 成绩记录 {v[3]:.1%}、技术分 {v[4]:.1%} [{ci[0,4]:.1%}, {ci[1,4]:.1%}]；斜率 {v[5]:.3f}")

print("\n===== 三、技术分的稳定程度（至少 201 个半庄，单数位置对双数位置）；旧版交回 0.634 / 0.793 / 0.871 / 0.925（与裁判无关，范围随日期截断变化） =====")
sel = np.flatnonzero((ng >= 201) & (ga >= 0))
for n in (20, 50, 100, 200):
    e = (mypos < n) & (mypos % 2 == 0) & has
    o = (mypos < n) & (mypos % 2 == 1) & has
    te = acc_sums(e, tj)[sel] / np.maximum(np.bincount(aidx[e], minlength=len(ng))[sel], 1)
    to = acc_sums(o, tj)[sel] / np.maximum(np.bincount(aidx[o], minlength=len(ng))[sel], 1)
    r = np.corrcoef(te, to)[0, 1]
    print(f"n = {n}：相关 {r:.3f}，折算可靠度 {2 * r / (1 + r):.3f}")

# ---------- 四、跨房间（王座之间一侧的结果量与旧版相同） ----------
print("\n===== 四、跨房间（玉之间技术分 → 王座之间修正后得分；王座之间一侧不变）；旧版交回 2,217 个账号，技术分 V 11.90、相关 +0.541；成绩记录 V 2.59、相关 +0.252 =====")
CATS = ["start", "deal", "ind", "draw", "ura"]
ts = pl.concat([pl.read_parquet(f"{B}/catalog/seats/throne-{yy}.parquet", columns=["game_id", "seat", "account_id", "final_pts"]).with_columns(pl.col("seat").cast(pl.Int8)) for yy in range(2019, 2025)])
cor = pl.concat([pl.read_parquet(f"{B}/runs/ms4/corrections/A1_throne_{yy}.parquet") for yy in range(2019, 2025)])
cor = cor.select(["game_id", pl.col("seat").cast(pl.Int8), "final_rank",
                  (sum(sum(pl.col(f"{c}_r{k}").cast(pl.Float64) * WT[k - 1] for k in (1, 2, 3, 4)) for c in CATS) + sum(pl.col(f"{c}_pts").cast(pl.Float64) for c in CATS)).alias("luck")])
td = ts.join(cor, on=["game_id", "seat"], how="inner").drop_nulls(["final_rank", "final_pts", "account_id"])
tc = np.ceil((td["final_pts"].to_numpy().astype(float) - 25000) / 1000 - 1e-9) + np.array(WT)[td["final_rank"].to_numpy().astype(int) - 1] - td["luck"].to_numpy()
ta = pl.DataFrame({"a": td["account_id"].to_numpy().astype(np.int64), "c": tc}).group_by("a").agg(pl.col("c").mean().alias("m"), pl.col("c").var().alias("v"), pl.len().alias("n")).filter(pl.col("n") >= 201)
print(f"王座之间至少 201 个半庄的账号 {ta.height:,}")
uacc = acc[start]
lo = mypos < 200
nt = np.bincount(aidx[lo & has], minlength=len(ng))
tJ = acc_sums(lo & has, tj) / np.maximum(nt, 1)
nr = np.bincount(aidx[lo], minlength=len(ng))
for rname, y in REF.items():
    rJ = acc_sums(lo, y) / np.maximum(nr, 1)
    for need in (101, 201):
        jd = pl.DataFrame({"a": uacc, "t": tJ, "r": rJ, "g": ga, "ng": ng, "nt": nt}).filter((pl.col("ng") >= need) & (pl.col("nt") > 0)).join(ta, on="a", how="inner")
        t = jd["t"].to_numpy().copy()
        g = jd["g"].to_numpy()
        for k in (0, 1):
            t[g == k] -= t[g == k].mean()
        m, w = jd["m"].to_numpy(), jd["n"].to_numpy().astype(float)
        Vt, sl, ct = wst(t, m, w)
        Vr, _, cr = wst(jd["r"].to_numpy(), m, w)
        ww = w / w.sum()
        tot = (ww * (m - (ww * m).sum()) ** 2).sum()
        noise = (ww * jd["v"].to_numpy() / w).sum()
        print(f"[{rname}] 玉之间至少 {need} 个半庄：账号 {jd.height:,}，王座半庄合计 {int(w.sum()):,}；技术分 V {Vt:.2f}、相关 {ct:+.3f}、斜率 {sl:.3f}；成绩记录 V {Vr:.2f}、相关 {cr:+.3f}；"
              f"王座之间真实差距方差（加权方差 {tot:.2f} − 抽样噪声 {noise:.2f}）= {tot - noise:.2f}；技术分占 {Vt / (tot - noise):.1%}")
