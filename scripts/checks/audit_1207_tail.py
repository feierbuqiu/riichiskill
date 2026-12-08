# -*- coding: utf-8 -*-
"""总控（2026-12-07）：成品评价 evaluate_record 在强者一端准不准。
对每个截断点 N：把账号的前 N 个半庄交给成品函数（先验用另一折账号的数），结果 = 其后 K 个半庄的修正后平均。
四种估计并排：只看成绩记录（第一部分）、加技术分、加合成分 S、预计接下来的水平（第三部分）。
一、按各自估计值从低到高分五组，另加最高 5%：估计的平均、其后实际的平均、差（标准误）、名义 80% 区间实际盖住多少。
    先验是正态的；人群若偏斜，最高一组会出现系统的差。
二、最高五分之一的账号两两比较：公式给的平均把握，其后实际判对的比例（账号重抽样给区间）。全体账号的同一项并排。
只输出汇总数，每组不少于 20 个账号。"""
import sys
import numpy as np
from scipy.stats import norm
from riichiskill.ms.ind import p_eval as PE
from riichiskill.ms.ind import p_syn as SY

rng = np.random.default_rng(1207)
prm = PE.load_params()
MAXA = 2500
MODELS = ("成绩记录", "加技术分", "加合成分", "接下来的水平")


def pairs(m, sd, y, idx, reps=200):
    m, sd, y = m[idx], sd[idx], y[idx]
    n = len(m)
    dm = m[:, None] - m[None, :]
    p = norm.cdf(dm / np.sqrt(sd[:, None] ** 2 + sd[None, :] ** 2))
    conf = np.maximum(p, 1 - p)
    hit = (np.sign(dm) == np.sign(y[:, None] - y[None, :])).astype(float)
    iu = np.triu_indices(n, 1)
    c0, h0 = conf[iu].mean(), hit[iu].mean()
    ds = []
    for _ in range(reps):
        j = rng.integers(0, n, n)
        cc, hh = conf[np.ix_(j, j)], hit[np.ix_(j, j)]
        ok = j[:, None] != j[None, :]
        ds.append(hh[ok].mean() - cc[ok].mean())
    return c0, h0, np.quantile(ds, 0.025), np.quantile(ds, 0.975)


def run(room, cuts, K):
    rec = SY.PRec(room, tech_source="ext")
    s2 = prm["raw"]["s2"][room]
    s2K = float(s2["corrected"]["all"] if room == "throne" else s2["old"]["all"]) / K
    for N in cuts:
        ids = rec.ids_ge(N + K)
        ids = ids[(~rec.bad_acc[ids]) & (rec.cnt_tech[ids] >= N)]
        if len(ids) < 100:
            print(f"\n{room} N = {N}：账号不足 100 个，跳过")
            continue
        if len(ids) > MAXA:
            ids = np.random.default_rng(N).choice(ids, MAXA, replace=False)
        M = {k: [] for k in MODELS}
        S = {k: [] for k in MODELS}
        YY = {k: [] for k in MODELS}
        why = {}
        for a in ids:
            st = int(rec.start[a])
            a_in = slice(st, st + N)
            sr = a_in if rec.src is None else rec.src[a_in]
            tg = int(rec.grp_acc[a]) if rec.grp_acc[a] >= 0 else None
            r = PE.evaluate_record(room=room, dates=rec.date[a_in], scores=rec.c[a_in], tech=rec.tech_row[a_in], style_num=rec.NUM[sr], style_den=rec.DEN[sr],
                                   complete=(room == "throne"), p="main", level="old", account_fold=int(rec.fold[a]), tech_group=tg, params=prm)
            h = r["part3_next"]["horizons"].get(str(K)) if r["part3_next"].get("ok") else None
            am = r["part2_model"].get("all_models", {})
            yf = float(rec.c[st + N:st + N + K].mean())
            got = {}
            if r["part1_results"].get("ok"):
                got["成绩记录"] = (r["part1_results"]["post_mean"], np.hypot(r["part1_results"]["post_sd"], np.sqrt(s2K)))
            if "tech" in am:
                got["加技术分"] = (am["tech"]["post_mean"], np.hypot(am["tech"]["post_sd"], np.sqrt(s2K)))
            if "S" in am:
                got["加合成分"] = (am["S"]["post_mean"], np.hypot(am["S"]["post_sd"], np.sqrt(s2K)))
            if h and h.get("ok"):
                got["接下来的水平"] = (h["post_mean"], h["pred_obs_sd"])
            for k in MODELS:
                if k in got:
                    M[k].append(got[k][0]); S[k].append(got[k][1]); YY[k].append(yf)
                else:
                    why[k] = why.get(k, 0) + 1
        print(f"\n===== {room}，前 {N} 个半庄 → 其后 {K} 个，账号 {len(ids):,}；各估计没有出数的账号数 {why} =====")
        for k in MODELS:
            m, sd, y = np.array(M[k]), np.array(S[k]), np.array(YY[k])
            if len(m) < 100:
                print(f"-- {k}：出数的账号不足 100 个")
                continue
            e = y - m
            order = np.argsort(m)
            q = np.array_split(order, 5)
            top5 = order[-max(20, len(order) // 20):]
            slope = np.cov(m, y)[0, 1] / m.var(ddof=1)
            print(f"-- {k}：斜率 {slope:.3f}，全体 80% 区间盖住 {np.mean(np.abs(e) <= 1.2816 * sd):.1%}，均方误差 {np.mean(e ** 2) - s2K:.2f}")
            for name, g in [(f"第 {i + 1} 组", q[i]) for i in range(5)] + [("最高 5%", top5)]:
                print(f"     {name}（{len(g)} 个）：估计平均 {m[g].mean():+.2f}，其后实际 {y[g].mean():+.2f}，差 {e[g].mean():+.2f}（标准误 {e[g].std(ddof=1) / np.sqrt(len(g)):.2f}），80% 区间盖住 {np.mean(np.abs(e[g]) <= 1.2816 * sd[g]):.1%}")
            c0, h0, lo, hi = pairs(m, sd, y, q[4])
            c1, h1, lo1, hi1 = pairs(m, sd, y, order[rng.choice(len(order), min(len(order), 700), replace=False)])
            print(f"     两两比较：最高五分之一内部 公式把握 {c0:.1%}、实际判对 {h0:.1%}，差的区间 [{lo:+.1%}, {hi:+.1%}]；全体 公式把握 {c1:.1%}、实际判对 {h1:.1%}，差的区间 [{lo1:+.1%}, {hi1:+.1%}]")
        sys.stdout.flush()


W = sys.argv[1] if len(sys.argv) > 1 else "both"
if W in ("throne", "both"):
    run("throne", [200, 500, 1000, 2000], 100)
if W in ("jade", "both"):
    run("jade", [65, 100, 195, 260, 390], 25)
