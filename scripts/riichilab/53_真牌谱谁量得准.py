"""只用真实牌谱，看谁量得准。不猜任何一场的胜负，只问：同一个账号，量出来的实力对不对、稳不稳。30 天，账号级，几种量法用的是同一批对局。
一、少量对多数：把牌局随机分成十份，只拿一份去量；剩下九份用官网自己的公式量，当作真相（场数多九倍，而且用的是官网的办法，不偏向我们）。看谁只用一份就更接近。另试 1/40、1/20、1/5、1/2。
二、同一个账号，宝牌运好的一半和差的一半各量一次，差多少。
三、随便分成互不同桌的两半各量一次，差多少；差的大小和自己报的误差对不对得上。
四、30 天里没换过权重的账号，前 15 天和后 15 天各量一次，差多少。别的账号照各自量法的规矩处理：官网公式当它们没变过，正式的量法把换过的分段。
用法：run.sh 53_真牌谱谁量得准.py [运气文件]"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
B, W = Q.B, os.environ['RL_W']; Z = np.load(f'{W}/' + (sys.argv[1] if len(sys.argv) > 1 else '运气_30天.npz')); m = Z['ok'] & ~Z['flag']; tm = Z['time'][m]; u, J = np.unique(Z['bot'][m], return_inverse=True); J = J.reshape(-1, 4); nb = len(u); rank = Z['rank'][m].astype(np.int64); order = np.argsort(rank, 1); n = len(J); yes, no = np.ones(n, bool), np.zeros(n, bool); day = np.array([t[:10] for t in tm]); JV, own = Q.versions(u, J, day); nv = len(own); ct = np.bincount(J.ravel(), minlength=nb); big = np.nonzero(ct >= 2000)[0]; zero = np.zeros((n, 4, 4)); WAY = {'官网公式': (None, False), '只减运气': ('B1', False), '只把换过权重的分段': (None, True), '正式的量法（两样都做）': ('B1', True), '正式的量法，运气用天凤网络': ('L5', True)}; LL = {k: Z[k][m].astype(float) for k in ('B1', 'L5')}


def go(way, x, J=J, JV=JV, own=own, k=nb):
    """用某种量法量 x 这些桌，返回账号（或拆开的账号）的实力和方差阵"""
    net, seg = WAY[way]; L = LL[net][x] if net else zero[x]; h = (yes if net else no)[x]; return Q.account(J[x], JV[x], own, order[x], L, h, k)[:2] if seg else Q.fit(J[x], order[x], L, h, k, net is not None)[:2]


def small(a):
    """只用一小份量，和其余的比"""
    K, f = a; lab = np.random.default_rng(100 + K).integers(0, K, n); s, r = lab == f, lab != f; vb, Vb = go('官网公式', r); cs = np.bincount(J[s].ravel(), minlength=nb); I = np.nonzero((ct >= 2000) & (cs >= 40))[0]; w = ct[I] / ct[I].sum(); i, j = np.triu_indices(len(I), 1); D = np.diag(Vb)[I]; C = np.eye(len(I)) - w; Dc = np.einsum('ij,jk,ik->i', C, Vb[np.ix_(I, I)], C); g = vb[I][i] - vb[I][j]; sd = np.sqrt(D[i] + D[j] - 2 * Vb[I][:, I][i, j]); known = np.abs(g) > 2.576 * sd; near = known & (np.abs(g) < 40 / B); out = {}
    for k in WAY: v, V = go(k, s); d = (v - vb)[I]; d = d - w @ d; e = v[I]; ok = np.sign(e[i] - e[j]) == np.sign(g); out[k] = [float((w * d ** 2).sum() * B ** 2), float((w * Dc).sum() * B ** 2), float(ok[known].mean()), float(ok[near].mean()), float((w * np.diag(V)[I]).sum() * B ** 2)]
    return K, out, float(cs[I].mean())


def halves(a): k, h = a; v = go(k, yes, J * 2 + h, JV * 2 + h, np.repeat(own, 2) * 2 + np.tile([0, 1], nv), nb * 2)[0].reshape(nb, 2) * B; return k, v[big, 1] - v[big, 0]
def split(a): k, seed = a; s = np.random.default_rng(seed).random(n) < .5; (v1, V1), (v2, V2) = go(k, s), go(k, ~s); d = (v1 - v2)[big]; d -= np.average(d, weights=ct[big]); z = d / np.sqrt(np.diag(V1)[big] + np.diag(V2)[big]); return k, float(np.abs(d).mean() * B), float(z.std()), float(np.corrcoef(v1[big], v2[big])[0, 1])


def months(k):
    """没换过权重的账号拆成前后两半，别的账号不拆"""
    late = np.repeat((day >= '2026-12-17')[:, None], 4, 1); c2 = np.stack([np.bincount(J.ravel(), late.ravel() == q, nb) for q in (False, True)]); T = np.nonzero((np.bincount(own, minlength=nb) == 1) & (c2.min(0) >= 800))[0]; t = np.isin(J, T) & late; J2 = J + nb * t; first = np.zeros(nb, int); first[own] = np.arange(nv); JV2 = np.where(t, nv + J, JV); own2 = np.r_[own, nb + np.arange(nb)]; v, V = go(k, yes, J2, JV2, own2, 2 * nb); C = np.zeros((len(T), 2 * nb)); q = np.arange(len(T)); C[q, T + nb] = 1; C[q, T] = -1; M = np.eye(len(T)) - 1 / len(T); d = M @ (C @ v); s2 = np.diag(M @ C @ V @ C.T @ M.T); return k, len(T), float(np.abs(d).mean() * B), float(np.sqrt((d ** 2).sum() / s2.sum()))


if __name__ == '__main__':
    t0 = time.time(); print('半庄', n, '账号', nb, '满 2000 场', len(big), '；按换权重拆成', nv, '段'); D = dict(np.load(W + '/宝牌运_30天.npz')); pos = {(t, *b): i for i, (t, b) in enumerate(zip(D['time'].tolist(), D['bot'].tolist()))}; ix = np.array([pos[(t, *b)] for t, b in zip(tm.tolist(), u[J].tolist())]); assert (D['rank'][ix] == rank).all() and len(np.unique(ix)) == n; dl = (D['deal'] + D['draw'])[ix]; fl = J.ravel(); h = np.zeros(len(fl), np.int64); r = np.lexsort((np.random.default_rng(0).random(len(fl)), dl.ravel(), fl)); st = np.r_[0, np.cumsum(ct)]
    for b in range(nb): q = r[st[b]:st[b + 1]]; h[q[len(q) // 2:]] = 1
    h = h.reshape(-1, 4); out = {}
    with Pool(int(os.environ.get('PROCS', 8))) as p: a4 = p.map_async(months, list(WAY), chunksize=1); a2 = p.map_async(halves, [(k, h) for k in WAY], chunksize=1); a1 = p.map_async(small, [(K, f) for K, nf in ((40, 8), (20, 8), (10, 10), (5, 5), (2, 2)) for f in range(nf)], chunksize=1); a3 = p.map_async(split, [(k, s) for s in range(4) for k in WAY], chunksize=1); R, H2, S2, M4 = a1.get(), a2.get(), a3.get(), a4.get()
    print('一、只拿一小份牌局去量，离“其余牌局用官网公式量出来的实力”有多远')
    for K in (40, 20, 10, 5, 2):
        X = [r for r in R if r[0] == K]; print('  只用 1/%d（平均每个账号 %.0f 场）' % (K, np.mean([r[2] for r in X]))); e0 = None
        for k in WAY: q = np.array([r[1][k] for r in X]); err = np.sqrt(max(q[:, 0].mean() - q[:, 1].mean(), 0)); e0 = e0 or err; out[f'1/{K} {k}'] = dict(误差=float(err), 场数=float(np.mean([r[2] for r in X])), 倍数=float((e0 / err) ** 2), 排对=float(q[:, 2].mean()), 近的排对=float(q[:, 3].mean()), 自报误差=float(np.sqrt(q[:, 4].mean()))); print('     %-15s 典型误差 %.1f 分（自己报的 %.1f），相当于场数 %.2f 倍；真相已经确定的对子排对 %.1f%%，其中相差 40 分以内的 %.1f%%' % (k, err, np.sqrt(q[:, 4].mean()), (e0 / err) ** 2, 100 * q[:, 2].mean(), 100 * q[:, 3].mean()))
    print('二、同一个账号，宝牌运好的一半 减 差的一半（平均每场差 %.1f 张）' % (dl[h == 1].mean() - dl[h == 0].mean()))
    for k, d in H2: out['宝牌 ' + k] = [float(d.mean()), float(1.96 * d.std() / len(d) ** .5), float((d > 0).mean()), len(d)]; print('     %-15s 平均差 %+.1f ± %.1f 分；好的那一半“看起来更强”的账号 %d / %d' % (k, *out['宝牌 ' + k][:2], (d > 0).sum(), len(d)))
    print('三、互不同桌的两半各量一次')
    for k in WAY: q = np.array([r[1:] for r in S2 if r[0] == k]).mean(0); out['两半 ' + k] = q.tolist(); print('     %-15s 平均相差 %.1f 分；相差 ÷ 自己报的误差 %.2f（老实的话是 1）；两次的相关 %.4f' % (k, *q))
    print('四、没换过权重的账号，前后半个月各量一次')
    for k, a, d, z in M4: out['前后 ' + k] = [a, d, z]; print('     %-15s %d 个账号，平均相差 %.1f 分；相差 ÷ 自己报的误差 %.2f' % (k, a, d, z))
    json.dump(out, open(W + '/真牌谱谁量得准.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(round(time.time() - t0), '秒')
