"""论文第 5.6 节：榜单上 214 个账号两两比较，共 22791 对。每一对写出评分差、差的 95% 误差、前一个账号更强的把握。
算法、数据和随机种子与 54 号完全相同（54 号存的把握只留一位小数，这里留两位），平台公式也照样算一份，用来比较。
核对：把握、评分和论文的排名表逐个相同；再用一个不同的算法（不收缩，直接用求解得到的评分差除以它的误差，按正态分布算）另算一遍，看方向和大小是否一致。
用法：run.sh 73_两两比较.py B1　写 论文/数据/pairwise.csv、pairwise_summary.json"""
import csv, glob, json, math, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
B, W, D = Q.B, os.environ['RL_W'], os.environ['D'] + '/论文/数据/'; X = os.environ['D'] + '/'; KEY = sys.argv[1]
def one(a): return Q.account(*a) if len(a) > 6 else Q.fit(*a)
def sample(a): return Q.post(*a[:2], 5000, 1000, seed=a[2])


if __name__ == '__main__':
    z = np.load(W + '/指纹.npz'); g = (z['time'] >= '2026-12-02') & (z['time'] < '2027-01-01'); tm, bot, rank = z['time'][g], z['ids'][g].astype(np.int64), z['rank'][g].astype(np.int64); R = dict(np.load(W + '/运气_30天.npz')); use = R['ok'] & ~R['flag']
    pos = {(t, *b): i for i, t, b in zip(np.nonzero(use)[0], R['time'][use].tolist(), R['bot'][use].tolist())}; assert len(pos) == use.sum(); ix = np.array([pos.get((t, *b), -1) for t, b in zip(tm.tolist(), bot.tolist())]); has = ix >= 0; assert has.sum() == use.sum() == 360641 and len(tm) == 366423 and (R['rank'][ix[has]] == rank[has]).all()
    L = np.zeros((len(tm), 4, 4)); L[has] = R[KEY][ix[has]]; u, J = np.unique(bot, return_inverse=True); J = J.reshape(-1, 4); nb = len(u); order = np.argsort(rank, 1); cnt = np.bincount(J.ravel(), minlength=nb); JV, own = Q.versions(u, J, np.array([t[:10] for t in tm]))
    top = json.load(open(D + 'ranking.json', encoding='utf8'))['top']; I = np.nonzero(cnt >= 2000)[0]; ids = [int(x) for x in u[I]]
    with Pool(4) as p: E = p.map(one, [(J, order, L * 0, has & False, nb), (J, JV, own, order, L, has, nb, True)], chunksize=1); TT = p.map(sample, [(v[I], V[np.ix_(I, I)], s) for v, V, *_ in E for s in (1, 2)], chunksize=1)
    at = np.array([ids.index(r['id']) for r in top]); n = len(at); T = [np.concatenate(TT[2 * k:2 * k + 2])[:, at] for k in (0, 1)]; A = [Q.read(t) for t in T]; P0, P1 = A[0]['P'], A[1]['P']                                    # 按论文的名次排好
    off = top[0]['strength'] - B * A[1]['mid'][0]; assert max(abs(off + B * A[1]['mid'][i] - r['strength']) for i, r in enumerate(top)) < .11 and all(abs(100 * A[1]['top10'][i] - r['p_top10']) < .06 for i, r in enumerate(top)); old = {(int(r[1]), int(r[3])): float(r[6]) for r in list(csv.reader(open(X + '两两.csv', encoding='utf-8-sig')))[1:]}
    iu = np.triu_indices(n, 1); bad = [(i, j) for i, j in zip(*iu) if abs(100 * P1[i, j] - old.get((top[i]['id'], top[j]['id']), -9)) > .051]; print('和 54 号存的把握不一致的对数', len(bad), '；一共', len(iu[0]))
    rows = [[i + 1, top[i]['name'], top[i]['id'], j + 1, top[j]['name'], top[j]['id'], round(B * (A[1]['mid'][i] - A[1]['mid'][j]), 1), round(1.96 * B * (T[1][:, i] - T[1][:, j]).std(), 1), round(100 * P1[i, j], 2), round(100 * P0[i, j], 2)] for i, j in zip(*iu)]
    with open(D + 'pairwise.csv', 'w', encoding='utf-8-sig', newline='') as h: w = csv.writer(h); w.writerow(['rank_a', 'account_a', 'id_a', 'rank_b', 'account_b', 'id_b', 'rating_a_minus_b', 'margin_95', 'confidence_a_stronger_percent', 'confidence_a_stronger_percent_arena_formula']); w.writerows(rows)
    m0, m1 = (np.maximum(P, P.T)[iu] for P in (P0, P1)); gap = iu[1] - iu[0]; S = dict(pairs=len(iu[0]), share95={'arena_formula': round(100 * float((m0 >= .95).mean()), 2), 'our_method': round(100 * float((m1 >= .95).mean()), 2)})
    for N in (10, 20, 30, 50, 100): q = (iu[1] < N); S['first_%d' % N] = dict(pairs=int(q.sum()), at95_our_method=int((m1[q] >= .95).sum()), at95_same_pairs_arena_formula=int((m0[q] >= .95).sum()), highest=round(100 * float(m1[q].max()), 2))
    S['by_rank_gap'] = [dict(gap='%d-%d' % (a, b), pairs=int(((gap >= a) & (gap <= b)).sum()), our_method=round(100 * float((m1[(gap >= a) & (gap <= b)] >= .95).mean()), 1)) for a, b in ((1, 5), (6, 10), (11, 20), (21, 30), (31, 50), (51, 100), (101, 213))]; S['adjacent_our_method_median'] = round(100 * float(np.median(m1[gap == 1])), 1)
    S['accounts'] = [dict(rank=i + 1, name=r['name'], id=r['id'], stronger_than=int((np.delete(P1[i], i) >= .95).sum()), weaker_than=int((np.delete(P1[i], i) <= .05).sum()), undecided=int(((np.delete(P1[i], i) > .05) & (np.delete(P1[i], i) < .95)).sum()), undecided_arena_formula=int(((np.delete(P0[i], i) > .05) & (np.delete(P0[i], i) < .95)).sum())) for i, r in enumerate(top)]
    H = [Q.read(TT[2 + k][:, at]) for k in (0, 1)]; t30 = iu[1] < 30; df = 100 * abs(H[0]['P'][iu] - H[1]['P'][iu]); S['two_chains'] = dict(note='the two Gibbs chains (seeds 1 and 2, 5000 sets each) computed separately; differences in percentage points', K=6, prior='inverse gamma', pairwise_median=round(float(np.median(df)), 2), pairwise_max=round(float(df.max()), 2), pairwise_max_first_30=round(float(df[t30].max()), 2), strongest_first_10=[[top[i]['name'], round(100 * float(H[0]['best'][i]), 1), round(100 * float(H[1]['best'][i]), 1)] for i in range(10)], top_ten_first_10=[[top[i]['name'], round(100 * float(H[0]['top10'][i]), 1), round(100 * float(H[1]['top10'][i]), 1)] for i in range(10)], rating_max_difference_points=round(float(B * abs(H[0]['mid'] - H[1]['mid']).max()), 2))
    # 另一个算法：不收缩，求解得到的评分差 ÷ 它的误差，按正态分布算
    v, V = E[1][0][I][at], E[1][1][np.ix_(I, I)][np.ix_(at, at)]; d = v[iu[0]] - v[iu[1]]; s = np.sqrt(V[iu[0], iu[0]] + V[iu[1], iu[1]] - 2 * V[iu[0], iu[1]]); N1 = np.array([.5 * math.erfc(-x / 2 ** .5) for x in d / s]); q = P1[iu]; t30 = iu[1] < 30
    print('另一个算法：全部对，把握相差中位 %.1f、95%% 分位 %.1f 个百分点；前 30 名之间中位 %.1f、最多 %.1f；≥95%% 的占 %.1f%%（论文 %.1f%%）；方向相反的 %d 对，其中把握最高的一对 %.1f%%' % (100 * np.median(abs(N1 - q)), 100 * np.percentile(abs(N1 - q), 95), 100 * np.median(abs(N1 - q)[t30]), 100 * abs(N1 - q)[t30].max(), 100 * (np.maximum(N1, 1 - N1) >= .95).mean(), 100 * (m1 >= .95).mean(), ((N1 > .5) != (q > .5)).sum(), 100 * np.maximum(q, 1 - q)[(N1 > .5) != (q > .5)].max()))
    op = (N1 > .5) != (q > .5); S['direct_normal_check'] = dict(note='difference of the unshrunk ratings divided by its error, normal distribution', share95=round(100 * float((np.maximum(N1, 1 - N1) >= .95).mean()), 2), pairs_in_opposite_direction=int(op.sum()), highest_confidence_among_them=round(100 * float(np.maximum(q, 1 - q)[op].max()), 2))
    S['undecided_median'] = {k: float(np.median([a[q] for a in S['accounts']])) for k, q in (('our_method', 'undecided'), ('arena_formula', 'undecided_arena_formula'))}; json.dump(S, open(D + 'pairwise_summary.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    print('两条链分开算：', json.dumps(S['two_chains'], ensure_ascii=False))
    print(json.dumps({k: x for k, x in S.items() if k != 'accounts'}, ensure_ascii=False)); [print(a) for a in S['accounts'][:20]]
