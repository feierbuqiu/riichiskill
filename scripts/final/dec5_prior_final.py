# -*- coding: utf-8 -*-
"""DEC-FINAL（Tier-2）：scripts/checks/dec5_prior.py 的玉之间部分（参数 jade）换成终局成绩当裁判。

旧版的裁判 = MS-5 的修正后截断成绩（截断成绩 − 修正项）。这里的裁判 = 重建的终局成绩减 L_final（jade_final_rows.parquet 的 yf − L_final），
只用 2024-08-19（含）以前的对局（论文 §7.11）；现有技术分取自幸存的 techscore_jade_ext_all.parquet（批次 b1、b2、b3；原 seat_tech3_jade.parquet 已删除）。
账号、窗口（N = 50、100、200）、十折交叉拟合、打法统计列、重抽样次数与种子全部照旧（旧版的 s² 取至少 201 个半庄账号的账号内方差之平均，同）。只读，只出汇总数。
用法（WSL）：bash scripts/final/dfinal_py.sh scripts/final/dec5_prior_final.py > results/dec_final/dec5_prior_jade_final.txt
"""
import glob
import os
import numpy as np
import polars as pl

B = os.path.expanduser("~/riichiskill/ms")
CUT_DAY = 19954          # 2024-08-19
FINAL = f"{B}/runs/final/jade_final_rows.parquet"
TECH = f"{B}/runs/dec5/ext/techscore_jade_ext_all.parquet"
DG = [f"dg_c{c}_{s}_s{b}_{f}" for c in (0, 1) for s in "mo" for b in (0, 1, 2) for f in ("n", "keep", "ns")]
BASE = ["n_kyoku", "fuuro_kyoku", "riichi_decl", "call_n", "call_chi", "call_first_turn_sum", "rdec_n", "rdec_do", "rdec_c1_n", "rdec_c1_do", "rch_turn_sum",
        "callcp_n", "callcp_adv", "call_sh2", "call_sh3p", "ankan_n", "call_vsr", "vsr_kyoku", "agari", "houju", "ry_n", "ry_tenpai"]
NS = (50, 100, 200)

cor = pl.read_parquet(FINAL, columns=["game_id", "seat", "yf", "L_final"]).with_columns(pl.col("seat").cast(pl.Int8), (pl.col("yf") - pl.col("L_final")).alias("ref"))
files = sorted(glob.glob(f"{B}/runs/ms3/seat_stats/B/jade/*/part_*.parquet")) + sorted(glob.glob(f"{B}/runs/ms3/seat_stats/A/jade/*/part_*.parquet"))
ss = pl.concat([pl.read_parquet(f, columns=["game_id", "seat"] + BASE + DG).with_columns(pl.col("seat").cast(pl.Int8)) for f in files])
print(f"座位统计表 {ss.height:,} 行（{len(files)} 个分片）")
seats = pl.concat([pl.read_parquet(f, columns=["game_id", "seat", "account_id", "date", "game_no"]).with_columns(pl.col("seat").cast(pl.Int8))
                   for f in sorted(glob.glob(f"{B}/catalog/seats/jade-20*.parquet")) if int(f[-12:-8]) <= 2024])
t2 = (pl.read_parquet(TECH, columns=["game_id", "seat", "grp", "tech_J", "batch"]).filter(pl.col("batch").is_in(["b1", "b2", "b3"]))
      .with_columns(pl.col("seat").cast(pl.Int8)).drop("batch").rename({"tech_J": "tech"}))
df = (seats.drop_nulls(["account_id"]).join(cor.select(["game_id", "seat", "ref"]), on=["game_id", "seat"], how="inner")
      .filter(pl.col("date").to_physical() <= CUT_DAY)
      .join(ss, on=["game_id", "seat"], how="left").join(t2, on=["game_id", "seat"], how="left").sort(["account_id", "date", "game_no", "game_id", "seat"]))
tc = df["ref"].to_numpy().astype(float)
del cor, seats
acc = df["account_id"].to_numpy()
start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
end = np.r_[start[1:], len(acc)]
ng = end - start
tech = df["tech"].to_numpy().astype(float)
grp = df["grp"].fill_null(-1).to_numpy()
print(f"我的表 {len(acc):,} 行（终局成绩，2024-08-19 以前）；没接上座位统计的行 {int(df['n_kyoku'].is_null().sum()):,}；有技术分的行 {int(np.isfinite(tech).sum()):,}")
COLS = {c: df[c].fill_null(0).to_numpy() for c in BASE + DG}
aidx = np.repeat(np.arange(len(ng)), ng)
posr = np.arange(len(acc)) - np.repeat(start, ng)
del ss, df
s2 = np.mean([tc[start[i]:end[i]].var(ddof=1) for i in np.flatnonzero(ng >= 201)])
rng = np.random.default_rng(5)
perm = np.random.default_rng(3).permutation(len(ng)) % 10


def wcov(a, b, w):
    w = w / w.sum()
    return ((a - (a * w).sum()) * (b - (b * w).sum()) * w).sum()


def cv_pred(F, y, w, fold, alpha=1.0):
    p = np.full(len(y), np.nan)
    for k in range(10):
        tr, te = fold != k, fold == k
        ww = w[tr] / w[tr].sum()
        mu = (F[tr] * ww[:, None]).sum(0)
        sd = np.sqrt(((F[tr] - mu) ** 2 * ww[:, None]).sum(0)) + 1e-12
        A = (F[tr] - mu) / sd
        b = np.linalg.solve((A * ww[:, None]).T @ A + alpha * 1e-3 * np.eye(A.shape[1]), (A * ww[:, None]).T @ (y[tr] - (y[tr] * ww).sum()))
        p[te] = ((F[te] - mu) / sd) @ b
    return p


q = lambda v: "[%.2f, %.2f]" % tuple(np.nanquantile(v, [0.025, 0.975]))
ctech = np.r_[0.0, np.cumsum(np.nan_to_num(tech))]
cnan = np.r_[0, np.cumsum(~np.isfinite(tech))]
ctc = np.r_[0.0, np.cumsum(tc)]
print(f"账号 {len(ng):,}；账号内方差 s²（至少 201 个半庄的账号平均）{s2:,.0f}")
for N in NS:
    ids = np.flatnonzero(ng >= N + 1)
    ids = ids[cnan[start[ids] + N] - cnan[start[ids]] == 0]
    g = grp[start[ids]]
    nf = (ng[ids] - N).astype(float)
    mc = (ctc[end[ids]] - ctc[start[ids] + N]) / nf
    mN = posr < N
    ai_, = (aidx[mN],)
    A = {c: np.bincount(ai_, COLS[c][mN], minlength=len(ng))[ids] for c in BASE + DG}
    d = lambda a, b: a / np.maximum(b, 1.0)
    dg = lambda c, s, f: sum(A[f"dg_c{c}_{ss_}_s{b}_{f}"] for ss_ in s for b in (0, 1, 2))
    Z = {
        "副露率（副露局 ÷ 局）": d(A["fuuro_kyoku"], A["n_kyoku"]),
        "立直率（宣言 ÷ 局）": d(A["riichi_decl"], A["n_kyoku"]),
        "每局副露次数": d(A["call_n"], A["n_kyoku"]),
        "吃占副露的比例": d(A["call_chi"], A["call_n"]),
        "第一次副露的平均巡目": d(A["call_first_turn_sum"], A["fuuro_kyoku"]),
        "立直机会里立直的比例": d(A["rdec_do"], A["rdec_n"]),
        "追立直机会里立直的比例": d(A["rdec_c1_do"], A["rdec_c1_n"]),
        "立直的平均巡目": d(A["rch_turn_sum"], A["riichi_decl"]),
        "他家立直下打非现物的比例": d(dg(1, "mo", "ns"), dg(1, "mo", "n")),
        "他家立直下门清两向听以上打非现物的比例": d(A["dg_c1_m_s2_ns"], A["dg_c1_m_s2_n"]),
        "无人立直门清时不退向听的比例": d(dg(0, "m", "keep"), dg(0, "m", "n")),
        "无人立直副露时不退向听的比例": d(dg(0, "o", "keep"), dg(0, "o", "n")),
        "吃碰使向听前进的比例": d(A["callcp_adv"], A["callcp_n"]),
        "两向听以上就副露的比例": d(A["call_sh2"] + A["call_sh3p"], A["call_n"]),
        "每局暗杠次数": d(A["ankan_n"], A["n_kyoku"]),
        "他家立直的局里副露的次数": d(A["call_vsr"], A["vsr_kyoku"]),
    }
    OUT = {"和了率": d(A["agari"], A["n_kyoku"]), "放铳率": d(A["houju"], A["n_kyoku"]), "荒牌流局时听牌的比例": d(A["ry_tenpai"], A["ry_n"])}

    def cen(v):
        v = np.array(v, float)
        for k in (0, 1):
            v[g == k] -= v[g == k].mean(0)
        return v
    td = cen((ctech[start[ids] + N] - ctech[start[ids]]) / N)
    pc = cen((ctc[start[ids] + N] - ctc[start[ids]]) / N)
    ZM = cen(np.column_stack(list(Z.values())))
    OM = cen(np.column_stack(list(OUT.values())))
    y = mc.copy()
    for k in (0, 1):
        y[g == k] -= np.average(y[g == k], weights=nf[g == k])
    fold = perm[ids]
    P = {"旧技术分": td, "修正后成绩记录": pc,
         "只用打法统计（16 项）": cv_pred(ZM, y, nf, fold),
         "旧技术分加打法统计": cv_pred(np.column_stack([td, ZM]), y, nf, fold),
         "旧技术分加打法统计加结果类统计（和了率、放铳率、流局听牌率）": cv_pred(np.column_stack([td, ZM, OM]), y, nf, fold),
         "旧技术分加修正后记录": cv_pred(np.column_stack([td, pc]), y, nf, fold),
         "旧技术分加打法统计加修正后记录": cv_pred(np.column_stack([td, ZM, pc]), y, nf, fold),
         "只用结果类统计": cv_pred(OM, y, nf, fold),
         "打法统计加结果类统计（不用技术分）": cv_pred(np.column_stack([ZM, OM]), y, nf, fold)}
    al = np.arange(len(ids))
    bsi = [rng.integers(0, len(ids), len(ids)) for _ in range(300)]
    V = lambda p, s: wcov(p[s], y[s], nf[s]) ** 2 / wcov(p[s], p[s], nf[s])
    T2 = lambda s: (V(pc, s) + np.sqrt(V(pc, s) ** 2 + 4 * V(pc, s) * s2 / N)) / 2
    tau2 = T2(al)
    print(f"\n===== N = {N}：账号 {len(ids):,}，其后半庄 {int(nf.sum()):,}；真实差距方差 {tau2:.2f} =====")
    for nm, p in P.items():
        v = V(p, al)
        bsh = np.array([V(p, s) / T2(s) for s in bsi])
        br = np.array([V(p, s) / V(td, s) for s in bsi])
        print(f"  {nm}：V = {v:.2f}；占真实差距 {v / tau2:.1%} {q(bsh)}；相对旧技术分 V 之比 {v / V(td, al):.3f} {q(br)}；斜率 {wcov(p, y, nf) / wcov(p, p, nf):.3f}")
    if N == NS[0]:
        print("  各项打法统计单独（账号层，组内去均值）：与其后修正后成绩的相关 | 与旧技术分的相关 | 在旧技术分之外的偏相关")
        w = nf / nf.sum()
        wc = lambda a, b: wcov(a, b, nf) / np.sqrt(wcov(a, a, nf) * wcov(b, b, nf))
        ry = y - td * wcov(td, y, nf) / wcov(td, td, nf)
        for j, nm in enumerate(list(Z) + list(OUT)):
            col = (np.column_stack([ZM, OM]))[:, j]
            rc = col - td * wcov(td, col, nf) / wcov(td, td, nf)
            print(f"    {nm}：{wc(col, y):+.3f} | {wc(col, td):+.3f} | {wc(rc, ry):+.3f}")
