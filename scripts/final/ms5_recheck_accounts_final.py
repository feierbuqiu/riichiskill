# -*- coding: utf-8 -*-
"""DEC-FINAL（Tier-2）：scripts/checks/ms5_recheck_accounts.py 的玉之间账号层复核，结果量换成重建的终局成绩。

差别：
  · 结果量 y = 终局成绩 yf（原始）、c = yf − L_final（修正后）；L = L_final（系数一律取 1）；不再有“事先定的做法”（Lpre）与 MS-5 的 13 个系数；
  · 只用 jade_final_rows.parquet 里有终局成绩的座位，且日期不晚于 2024-08-19（论文 §7.11）；账号的半庄次序在这个范围内重排；
  · 技术分取自幸存的 techscore_jade_ext_all.parquet（批次 b1、b2、b3；原 seat_tech3_jade.parquet 已删除）；
  · 四个指定账号的第七节不做。
其余（账号门槛、向前看、窗口、重抽样 300 次、种子 5）照旧。只出汇总数。
用法（WSL）：bash scripts/final/dfinal_py.sh scripts/final/ms5_recheck_accounts_final.py > results/dec_final/ms5_recheck_accounts_final.txt
"""
import glob
import os
import numpy as np
import polars as pl

B = os.path.expanduser("~/riichiskill/ms")
FINAL = f"{B}/runs/final/jade_final_rows.parquet"
TECH = f"{B}/runs/dec5/ext/techscore_jade_ext_all.parquet"
CUT_DAY = 19954          # 2024-08-19
rng = np.random.default_rng(5)

fr = pl.read_parquet(FINAL, columns=["game_id", "seat", "yf", "L_final"]).with_columns(pl.col("seat").cast(pl.Int8))
seats = pl.concat([pl.read_parquet(f, columns=["game_id", "seat", "account_id", "date", "game_no"]).with_columns(pl.col("seat").cast(pl.Int8))
                   for f in sorted(glob.glob(f"{B}/catalog/seats/jade-20*.parquet")) if int(f[-12:-8]) <= 2024])
n0 = seats.height
seats = seats.drop_nulls(["account_id"]).join(fr, on=["game_id", "seat"], how="inner")
n1 = seats.height
seats = seats.filter(pl.col("date").to_physical() <= CUT_DAY).sort(["account_id", "date", "game_no", "game_id", "seat"])
tech = (pl.read_parquet(TECH, columns=["game_id", "seat", "grp", "tech_J", "batch"]).filter(pl.col("batch").is_in(["b1", "b2", "b3"]))
        .with_columns(pl.col("seat").cast(pl.Int8)).drop("batch"))
df = seats.join(tech, on=["game_id", "seat"], how="left")
print(f"玉之间座位记录 {n0:,}，有终局成绩的 {n1:,}，其中 2024-08-19 以前的 {df.height:,}（{df.height / n0:.5f} 的座位记录）")
acc = df["account_id"].to_numpy().astype(np.int64)
start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
ng = np.r_[start[1:], len(acc)] - start
aidx = np.repeat(np.arange(len(ng)), ng)
pos = np.arange(len(acc)) - np.repeat(start, ng)
y = df["yf"].to_numpy().astype(float)
L = df["L_final"].to_numpy().astype(float)
c = y - L
hasc = np.ones(len(y), bool)
hast = df["tech_J"].is_not_null().to_numpy()
tj = df["tech_J"].fill_null(0.0).to_numpy().astype(float)
grp = df["grp"].fill_null(-1).to_numpy()
ga = np.full(len(ng), -1)
ga[aidx[hast]] = grp[hast]
print(f"账号 {len(ng):,}；至少 101 个半庄 {int((ng >= 101).sum()):,}，至少 201 个 {int((ng >= 201).sum()):,}，至少 501 个 {int((ng >= 501).sum()):,}")


def asum(mask, val):
    return np.bincount(aidx[mask], val[mask], len(ng))


print("\n===== 一、每个半庄的方差（全部行） =====")
print(f"原始终局成绩方差 {y.var():,.0f}（标准差 {y.std():.1f}）；修正后 {c.var():,.0f}；方差比 {c.var() / y.var():.4f}")
print(f"修正项均值 {L.mean():+.4f}；修正项与修正后成绩的相关 {np.corrcoef(L, c)[0, 1]:+.4f}")

print("\n===== 二、账号内的方差（至少 101 个半庄的账号；合并的账号内方差） =====")
sel = (ng >= 101)[aidx]
na = np.bincount(aidx[sel], minlength=len(ng))
for nm, v in (("原始", y), ("修正后", c)):
    ss = asum(sel, v * v) - asum(sel, v) ** 2 / np.maximum(na, 1)
    s2 = ss[na > 1].sum() / (na[na > 1].sum() - (na > 1).sum())
    print(f"  {nm}：账号内方差 {s2:,.0f}")
    if nm == "原始":
        s2r = s2
    else:
        s2c = s2
print(f"  账号内方差之比 {s2c / s2r:.4f}；同样的精度，修正后的 1 个半庄相当于原始的 {s2r / s2c:.2f} 个")

print("\n===== 三、牌运项能不能被事先的信息预测（向前看；应为零） =====")
cy = np.cumsum(np.where(hasc, y, 0.0))
cn = np.cumsum(hasc.astype(float))
cc = np.cumsum(np.where(hasc, c, 0.0))
base_y = np.repeat(np.r_[0, cy[start[1:] - 1]], ng)
base_n = np.repeat(np.r_[0, cn[start[1:] - 1]], ng)
base_c = np.repeat(np.r_[0, cc[start[1:] - 1]], ng)
pn = cn - hasc - base_n
py = (cy - np.where(hasc, y, 0.0) - base_y) / np.maximum(pn, 1)
pc = (cc - np.where(hasc, c, 0.0) - base_c) / np.maximum(pn, 1)
for kmin in (20, 50, 100):
    mm = hasc & (pn >= kmin)
    for nm, x in (("此前的原始平均成绩", py), ("此前的修正后平均成绩", pc)):
        xt = x[mm] - x[mm].mean()
        u = np.bincount(aidx[mm], xt * (L[mm] - L[mm].mean()), len(ng))
        sl = u.sum() / (xt ** 2).sum()
        se = np.sqrt((u ** 2).sum()) / (xt ** 2).sum()
        print(f"  此前至少 {kmin} 个半庄（{int(mm.sum()):,} 行）：修正项 对 {nm} 的斜率 {sl:+.5f}（z {sl / se:+.2f}）")
lo = pos < 200
nt = np.bincount(aidx[lo & hast], minlength=len(ng))
tm = asum(lo & hast, tj) / np.maximum(nt, 1)
for k in (0, 1):
    q = (ga == k) & (nt >= 100)
    tm[q] -= tm[q].mean()
later = (~lo) & hasc
nl = np.bincount(aidx[later], minlength=len(ng))
q = (nt >= 100) & (nl > 0) & (ga >= 0)
ml = asum(later, L)[q] / nl[q]
w = nl[q] / nl[q].sum()
tq = tm[q] - (w * tm[q]).sum()
sl = (w * tq * (ml - (w * ml).sum())).sum() / (w * tq ** 2).sum()
bs = []
ix0 = np.arange(q.sum())
for _ in range(400):
    ix = rng.integers(0, len(ix0), len(ix0))
    ww = nl[q][ix] / nl[q][ix].sum()
    tt = tm[q][ix] - (ww * tm[q][ix]).sum()
    bs.append((ww * tt * (ml[ix] - (ww * ml[ix]).sum())).sum() / (ww * tt ** 2).sum())
print(f"  前 200 个半庄的技术分 → 其后半庄的修正项（{int(q.sum()):,} 个账号）：斜率 {sl:+.4f}，区间 [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")

print("\n===== 四、留在样本里的账号有没有被牌运筛过（账号至少 100 个半庄） =====")
rem = ng[aidx] - 1 - pos
big = (ng >= 100)[aidx] & hasc
for nm, mk in (("最后 5 个半庄", rem < 5), ("其后还有 5 到 49 个半庄", (rem >= 5) & (rem < 50)), ("其后还有 50 个以上半庄", rem >= 50), ("最初 5 个半庄", pos < 5)):
    v = L[big & mk]
    print(f"  {nm}：修正项均值 {v.mean():+.3f}（标准误 {v.std() / np.sqrt(len(v)):.3f}，{len(v):,} 行）")


def wst(p, o, w):
    w = w / w.sum()
    pm, om = (w * p).sum(), (w * o).sum()
    cv = (w * (p - pm) * (o - om)).sum()
    vp = (w * (p - pm) ** 2).sum()
    return cv * cv / vp, cv / vp


def w2(p1, p2, o, w):
    w = w / w.sum()
    X = np.c_[p1 - (w * p1).sum(), p2 - (w * p2).sum()]
    oc = o - (w * o).sum()
    S = (X * w[:, None]).T @ X
    g = (X * w[:, None]).T @ oc
    return float(g @ np.linalg.solve(S, g))


print("\n===== 五、主表（向前看；预测量只用前 N 个半庄；裁判 = 其后每个半庄的修正后终局成绩 yf − L_final，按其后半庄数加权；由原始记录反推 τ² 一项用原始终局成绩 yf） =====")
print("真实差距的方差由“修正后成绩记录”一行反推：τ² = (V + √(V² + 4·V·s²/N)) / 2，s² 取修正后的账号内方差；另给由原始记录一行反推的 τ² 作对照。")
for N, need in ((50, 101), (100, 101), (200, 201), (500, 501)):
    a = np.flatnonzero((ng >= need))
    lo = (pos < N) & hasc
    hi = (pos >= N) & hasc
    n1 = np.bincount(aidx[lo], minlength=len(ng))[a]
    n2 = np.bincount(aidx[hi], minlength=len(ng))[a].astype(float)
    ok = (n1 >= 0.95 * N) & (n2 > 0)
    a, n1, n2 = a[ok], n1[ok], n2[ok]
    rr = asum(lo, y)[a] / n1
    rc = asum(lo, c)[a] / n1
    oc = asum(hi, c)[a] / n2
    orw = asum(hi, y)[a] / n2
    ntn = np.bincount(aidx[(pos < N) & hast], minlength=len(ng))[a]
    t = asum((pos < N) & hast, tj)[a] / np.maximum(ntn, 1)
    g = ga[a]
    tok = (ntn >= 0.9 * min(N, 200)) & (g >= 0)
    for k in (0, 1):
        t[tok & (g == k)] -= t[tok & (g == k)].mean()

    def st(ix):
        Vr, _ = wst(rr[ix], oc[ix], n2[ix])
        Vc, slc = wst(rc[ix], oc[ix], n2[ix])
        Vr_raw, _ = wst(rr[ix], orw[ix], n2[ix])
        t2 = (Vc + np.sqrt(Vc * Vc + 4 * Vc * s2c / N)) / 2
        t2r = (Vr_raw + np.sqrt(Vr_raw * Vr_raw + 4 * Vr_raw * s2r / N)) / 2
        j = ix[tok[ix]]
        Vt, slt = wst(t[j], oc[j], n2[j])
        Vtc = w2(t[j], rc[j], oc[j], n2[j])
        Vtr = w2(t[j], rr[j], oc[j], n2[j])
        Vc_j, _ = wst(rc[j], oc[j], n2[j])
        t2j = (Vc_j + np.sqrt(Vc_j * Vc_j + 4 * Vc_j * s2c / N)) / 2
        return np.array([Vr, Vc, t2, t2r, slc, Vt, Vtc, Vtr, t2j, slt])
    ix0 = np.arange(len(a))
    v = st(ix0)
    bs = np.array([st(rng.integers(0, len(a), len(a))) for _ in range(300)])
    lo_, hi_ = np.percentile(bs, [2.5, 97.5], axis=0)
    sh = lambda V, T: V / T
    pr = lambda s: 0.5 + np.arcsin(np.sqrt(min(max(s, 0.0), 1.0))) / np.pi
    print(f"\nN = {N}：账号 {len(a):,}（其中有技术分的 {int(tok.sum()):,}）；真实差距方差 τ² {v[2]:.2f} [{lo_[2]:.2f}, {hi_[2]:.2f}]（由原始记录反推 {v[3]:.2f} [{lo_[3]:.2f}, {hi_[3]:.2f}]）")
    print(f"  原始成绩记录      V {v[0]:.2f} [{lo_[0]:.2f}, {hi_[0]:.2f}]  占 {sh(v[0], v[2]):.1%}  两两判对 {pr(sh(v[0], v[2])):.1%}")
    print(f"  修正后成绩记录    V {v[1]:.2f} [{lo_[1]:.2f}, {hi_[1]:.2f}]  占 {sh(v[1], v[2]):.1%}  两两判对 {pr(sh(v[1], v[2])):.1%}  斜率 {v[4]:.3f}")
    print(f"  技术分            V {v[5]:.2f} [{lo_[5]:.2f}, {hi_[5]:.2f}]  占 {sh(v[5], v[8]):.1%}  两两判对 {pr(sh(v[5], v[8])):.1%}  斜率 {v[9]:.3f}（有技术分的账号上 τ² {v[8]:.2f}）")
    print(f"  技术分 + 原始记录   V {v[7]:.2f} [{lo_[7]:.2f}, {hi_[7]:.2f}]  占 {sh(v[7], v[8]):.1%}  两两判对 {pr(sh(v[7], v[8])):.1%}")
    print(f"  技术分 + 修正后记录 V {v[6]:.2f} [{lo_[6]:.2f}, {hi_[6]:.2f}]  占 {sh(v[6], v[8]):.1%}  两两判对 {pr(sh(v[6], v[8])):.1%}")
    t2 = v[2]
    print(f"  可靠度（τ² ÷ (τ² + s²/N)）：原始 {t2 / (t2 + s2r / N):.3f}，修正后 {t2 / (t2 + s2c / N):.3f}")

print("\n===== 六、要多少个半庄（用 N = 100 一行反推的 τ² 与账号内方差外推） =====")
a = np.flatnonzero(ng >= 101)
lo = (pos < 100) & hasc
hi = (pos >= 100) & hasc
n1 = np.bincount(aidx[lo], minlength=len(ng))[a]
n2 = np.bincount(aidx[hi], minlength=len(ng))[a].astype(float)
ok = (n1 >= 95) & (n2 > 0)
Vc, _ = wst((asum(lo, c)[a] / np.maximum(n1, 1))[ok], (asum(hi, c)[a] / np.maximum(n2, 1))[ok], n2[ok])
t2 = (Vc + np.sqrt(Vc * Vc + 4 * Vc * s2c / 100)) / 2
print(f"τ² = {t2:.2f}（标准差 {np.sqrt(t2):.2f} 分/半庄）；原始账号内方差 {s2r:,.0f}，修正后 {s2c:,.0f}")
for share in (0.5, 0.8, 0.905):
    print(f"  看到真实差距的 {share:.0%}：原始 {share / (1 - share) * s2r / t2:,.0f} 个半庄，修正后 {share / (1 - share) * s2c / t2:,.0f} 个半庄")
