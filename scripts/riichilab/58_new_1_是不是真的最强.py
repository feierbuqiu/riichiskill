"""当过榜首又下了榜的 new_1（351 号）：11 月 22、23、26 日换过权重，26 日停打，12 月 23 日又打了一天。官网 12 月 23 日给它第一的把握是 58%。
11 月的牌局机器人网络练过，不能拿来扣运气；这几天改用天凤网络（一局没见过，平均同样是 0）。把 11 月 22 日到 12 月 31 日连起来解，换过权重的都分段。
用法：run.sh 58_new_1_是不是真的最强.py（先用天凤网络算好标签年 2018、2019 的运气）"""
import json, os, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
B, W = Q.B, os.environ['RL_W']; X = os.environ['D'] + '/'; z = dict(np.load(W + '/指纹.npz')); g = (z['time'] >= '2026-11-22') & (z['time'] < '2027-01-01'); tm, bot, rank = z['time'][g], z['ids'][g].astype(np.int64), z['rank'][g].astype(np.int64); day = np.array([t[:10] for t in tm]); L, has = np.zeros((len(tm), 4, 4)), np.zeros(len(tm), bool); pos = {(t, *b): i for i, (t, b) in enumerate(zip(tm.tolist(), bot.tolist()))}; assert len(pos) == len(tm)
def put(time, bots, l, ok): ix = np.array([pos.get((t, *b), -1) for t, b in zip(time.tolist(), bots.tolist())]); k = ok & (ix >= 0); L[ix[k]] = l[k]; has[ix[k]] = True
R = dict(np.load(W + '/运气_30天.npz')); put(R['time'], R['bot'], R['B1'], R['ok'] & ~R['flag']); H1 = W + '/train/riichiskill'
for y in (2018, 2019):
    gt = dict(np.load(f'{H1}/runs/luck_baseline/gtab/games_{y}.npz')); n = len(gt['game_id']); klo, khi = gt['klo'], gt['khi']; t = pq.read_table(f'{W}/train/对局_{y}.parquet'); p = {a: i for i, a in enumerate(t.column('game_id').to_pylist())}; ix = np.array([p[a] for a in gt['game_id'].astype(str)]); c = lambda k: np.array(t.column(k).to_pylist())[ix]; ok = gt['keep'].copy(); tot = np.zeros((n, 4, 4))
    def add(rows, v): gi = np.searchsorted(klo, rows.astype(np.int64), side='right') - 1; global tot; tot = tot + np.stack([np.bincount(gi, v[:, s, r].astype(float), n) for s in range(4) for r in range(4)], 1).reshape(n, 4, 4); return np.bincount(gi, minlength=n) == khi - klo
    d = np.load(f'{H1}/runs/luck_big/corr/L5_{y}.npz')
    for q in ('deal', 'ind', 'draw'): ok &= add(d['rows'], d[q].reshape(-1, 4, 4))
    d = np.load(f'{H1}/runs/luck_baseline/ura/{y}.npz'); add(d['rows'], d['L']); put(c('played_at'), np.stack([c(f'bot{i}') for i in range(4)], 1), tot, ok)
u, J = np.unique(bot, return_inverse=True); J = J.reshape(-1, 4); nb = len(u); order = np.argsort(rank, 1); JV, own = Q.versions(u, J, day); print('对局', len(tm), '扣过运气', '%.1f%%' % (100 * has.mean()))
_, _, cnt, v, V, c = Q.account(J, JV, own, order, L, has, nb, True); v0, V0, _ = Q.fit(JV, order, L * 0, has & False, len(own)); late = np.bincount(J[day >= '2026-12-02'].ravel(), minlength=nb); site = {x['bot_id']: x for x in json.load(open(X + '官网每日榜/2026-12-31.json', encoding='utf8'))['entries']}; tab = [r for r in json.load(open(X + '实力榜摘要.json', encoding='utf8'))['前三十']]; E = {}
cd = np.zeros(len(own)); dd = day >= '2026-12-02'; cd += np.bincount(JV[dd].ravel(), minlength=len(own)); A = {r[2]: cd * (own == np.nonzero(u == r[2])[0][0]) for r in tab[:10]}                                                        # 前十名：12 月那 30 天的实力
for a, lo in ((351, '2026-11-23'), (657, '2026-12-01')): i = np.nonzero(u == a)[0][0]; w = np.bincount(JV[(day >= lo)].ravel(), minlength=len(own)) * (own == i); A[a] = w
K = list(A); M = np.stack([A[k] / A[k].sum() for k in K]); m, S = M @ v * B, M @ V @ M.T * B * B; m0 = M @ v0 * B; off = np.mean([r[4] for r in tab[:10]]) - m[:10].mean(); nm = {r[2]: r[1] for r in tab} | {351: 'new_1（11-23 以后）', 657: 'KAI-Neptune'}
for i, k in enumerate(K): print('  %-24s #%d %d 场：%.1f ± %.1f，运气 %+.1f 分' % (nm[k], k, A[k].sum(), m[i] + off, 1.96 * S[i, i] ** .5, m0[i] - m[i] - (m0 - m)[:10].mean()))
for a in (351, 657): i = K.index(a); d = m[i] - m[:10]; s = np.sqrt(S[i, i] + np.diag(S)[:10] - 2 * S[i, :10]); print(nm[a], '和前十名逐个比：', '，'.join('%s %+.0f±%.0f' % (nm[K[j]], d[j], 1.96 * s[j]) for j in range(10)))
i = np.nonzero(own == np.nonzero(u == 351)[0][0])[0]; print('new_1 各段：', [(int(c[k]), round(v[k] * B + off, 1), '±%.0f' % (1.96 * B * V[k, k] ** .5)) for k in i])
