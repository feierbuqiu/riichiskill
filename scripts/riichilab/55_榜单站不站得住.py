"""换一种做法，榜单会不会变。30 天、账号级。基准：正式的量法（官网公式，减去机器人网络算的运气，换过权重的分段解）。
一、运气改用天凤网络、或两套平均；　二、不分段（把换过权重的当成没变）；　三、去掉有人掉线或受罚的对局；　四、不扣里宝牌；　五、换权重的日子只按开头三巡查（不看后半局）。
用法：run.sh 55_榜单站不站得住.py　写 $RL_W/榜单站不站得住.json"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
B, W = Q.B, os.environ['RL_W']; X = os.environ['D'] + '/'
def one(a): return Q.account(*a) if len(a) == 8 or len(a) == 7 and a[1].ndim == 2 else Q.fit(*a)

def mean(a): return Q.post(*a, 4000, 800).mean(0)

if __name__ == '__main__':
    z = np.load(W + '/指纹.npz'); g = (z['time'] >= '2026-12-02') & (z['time'] < '2027-01-01'); tm, bot, rank = z['time'][g], z['ids'][g].astype(np.int64), z['rank'][g].astype(np.int64); day = np.array([t[:10] for t in tm]); R = dict(np.load(W + '/运气_30天.npz')); use = R['ok'] & ~R['flag']; pos = {(t, *b): i for i, t, b in zip(np.nonzero(use)[0], R['time'][use].tolist(), R['bot'][use].tolist())}; ix = np.array([pos.get((t, *b), -1) for t, b in zip(tm.tolist(), bot.tolist())]); has = ix >= 0; L = {}
    for k in ('B1', 'L5', '平均'): L[k] = np.zeros((len(tm), 4, 4)); L[k][has] = R[k][ix[has]]
    u, J = np.unique(bot, return_inverse=True); J = J.reshape(-1, 4); nb = len(u); order = np.argsort(rank, 1); cnt = np.bincount(J.ravel(), minlength=nb); site = {x['bot_id']: x for x in json.load(open(X + '官网每日榜/2026-12-31.json', encoding='utf8'))['entries']}; I = np.array([i for i in range(nb) if int(u[i]) in site]); nm = [site[int(u[i])]['bot_name'] for i in I]; JV, own = Q.versions(u, J, day); d2 = json.load(open(X + '打法分段.json', encoding='utf8')); tmp = W + '/分段_前三巡.json'; json.dump(d2, open(tmp, 'w')); JE, ownE = Q.versions(u, J, day, tmp); print('30 天里拆成', len(own), '段（只按前三巡查是', len(ownE), '段），账号', nb, '；官网名单里中途换过的', sum((own == i).sum() > 1 for i in I)); c0 = ~z['flag'][g]; L3 = L['B1'].copy(); hs = np.load(W + '/里宝_30天.npy'); L3[has] -= hs[ix[has]]
    with Pool(8) as p: F = p.map(one, [(J, JV, own, order, L['B1'], has, nb), (J, JV, own, order, L['L5'], has, nb), (J, JV, own, order, L['平均'], has, nb), (J, order, L['B1'], has, nb, True), (J[c0], JV[c0], own, order[c0], L['B1'][c0], has[c0], nb), (J, JV, own, order, L3, has, nb), (J, JE, ownE, order, L['B1'], has, nb), (J, order, L['B1'] * 0, has & False, nb)], chunksize=1)
    M2 = np.nonzero(cnt >= 2000)[0]
    with Pool(8) as p: mid = p.map(mean, [(f[0][M2], f[1][np.ix_(M2, M2)]) for f in F], chunksize=1)
    for k, x in enumerate(mid): y = F[k][0].copy(); y[M2] = x; F[k] = (y, *F[k][1:])                                                             # 和正式榜一样，按往中间收过的分数排
    base, V = F[0][0], F[0][1]; se = np.sqrt(np.diag(V))[I] * B; cmp = {'运气改用天凤网络': F[1][0], '运气用两套平均': F[2][0], '不分段': F[3][0], '去掉掉线受罚的对局': F[4][0], '不扣里宝牌': F[5][0], '换权重只按前三巡查': F[6][0]}; o = np.argsort(-base[I]); rk = lambda v: np.argsort(np.argsort(-v)) + 1; r0 = rk(base[I]); out = {}; top = np.sort(o[:60])
    for k, v in cmp.items(): d = (v - base)[I]; d = (d - np.median(d[top])) * B; r = rk(v[I]); out[k] = dict(前六十平均=float(np.abs(d[top]).mean()), 前三十平均=float(np.abs(d[o[:30]]).mean()), 前三十最多=float(np.abs(d[o[:30]]).max()), 前十还在=int((r[o[:10]] <= 10).sum())); print('%-16s 前 30 名的分数平均变 %.1f 分、最多 %.1f（%s）；原来前十还在前十的 %d 个；名次相关 %.4f' % (k, out[k]['前三十平均'], out[k]['前三十最多'], nm[o[:30][np.abs(d[o[:30]]).argmax()]], out[k]['前十还在'], np.corrcoef(r, r0)[0, 1]))
    print('误差（95%%）中位 ±%.1f 分' % (1.96 * np.median(se))); print('前 20 名在各种做法下的名次：')
    for i in o[:20]: print('   %-22s 基准 %d｜' % (nm[i], r0[i]), ' '.join('%s %d' % (k, rk(v[I])[i]) for k, v in cmp.items()), '｜ 官网公式', rk(F[7][0][I])[i])
    json.dump(out, open(W + '/榜单站不站得住.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
