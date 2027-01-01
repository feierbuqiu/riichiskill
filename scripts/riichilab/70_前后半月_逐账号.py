"""论文第 5.4 节：没有检出换版、上半月和下半月各打满 800 个半庄的账号，上半月和下半月的评分各差多少。逐个账号存下来，并给出“平均绝对差少了几分”的区间。
算法和 53 号第四项相同，这里多存每个账号的差。区间：把账号有放回地重新抽 20000 次（种子 20270101），每次重算两种算法平均绝对差的差，取 2.5% 和 97.5%。没有考虑账号之间同桌造成的牵连。
用法：run.sh 70_前后半月_逐账号.py　写 论文/数据/month_halves.csv、month_halves.json"""
import csv, importlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); M = importlib.import_module('53_真牌谱谁量得准'); B = M.B; WAY = {'官网公式': 'arena_formula', '只减运气': 'luck_and_seats', '只把换过权重的分段': 'versions_and_seats', '正式的量法（两样都做）': 'our_method'}
late = np.repeat((M.day >= '2026-12-17')[:, None], 4, 1); c2 = np.stack([np.bincount(M.J.ravel(), late.ravel() == q, M.nb) for q in (False, True)]); T = np.nonzero((np.bincount(M.own, minlength=M.nb) == 1) & (c2.min(0) >= 800))[0]; t = np.isin(M.J, T) & late; J2 = M.J + M.nb * t; JV2 = np.where(t, M.nv + M.J, M.JV); own2 = np.r_[M.own, M.nb + np.arange(M.nb)]; D = {}
for k, n in WAY.items(): v, _ = M.go(k, M.yes, J2, JV2, own2, 2 * M.nb); d = (v[T + M.nb] - v[T]) * B; D[n] = d - d.mean()
rg = np.random.default_rng(20270101); a, b = np.abs(D['arena_formula']), np.abs(D['our_method']); x = rg.integers(0, len(T), (20000, len(T))); s = a[x].mean(1) - b[x].mean(1)
out = dict(accounts=len(T), mean_absolute_difference={n: round(float(np.abs(d).mean()), 2) for n, d in D.items()}, reduction=round(float(a.mean() - b.mean()), 2), interval_95=[round(float(q), 2) for q in np.percentile(s, [2.5, 97.5])], resamples=20000, seed=20270101, accounts_closer_with_our_method=int((b < a).sum())); P = os.environ['D'] + '/论文/数据/'; json.dump(out, open(P + 'month_halves.json', 'w'), indent=1); print(out)
with open(P + 'month_halves.csv', 'w', newline='') as h: w = csv.writer(h); w.writerow(['bot_id', 'hanchan_first_half', 'hanchan_second_half', *D]); [w.writerow([int(M.u[i]), int(c2[0, i]), int(c2[1, i]), *(round(float(D[n][j]), 2) for n in D)]) for j, i in enumerate(T)]
