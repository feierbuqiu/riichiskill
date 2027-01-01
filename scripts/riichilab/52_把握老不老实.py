"""实力已知的虚拟联赛，查“把握”老不老实。赛程照真实的 30 天（谁和谁同桌、打多少场都一样），虚拟账号的真实实力由我们定好；中途换权重的账号，前后两段的实力也照真实的差别变。
三种世界：甲　实力的散开程度照真实榜来；乙　有一个账号明显最强，比第二名高 10 分；丙　前 30 名几乎一样强。哪一种都要老实才算数。
  说 75% 把握的，是不是真有 75% 对；误差范围是不是真有 95% 盖住（先把整体高低对齐）；说自己是最强的把握，和真是最强的比例对不对得上。
除了“谁是最强”要把误差放大 1.3 倍这一个数（用另外 48 个联赛定的），没有别的数是调出来的；这里的联赛全是新的。用法：run.sh 52_把握老不老实.py [每种世界几个联赛] [运气文件] [用哪种扣法]"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
B, W = Q.B, os.environ['RL_W']; N, FN, KEY = int((sys.argv + [16])[1]) if len(sys.argv) > 1 else 16, sys.argv[2] if len(sys.argv) > 2 else '运气_30天.npz', sys.argv[3] if len(sys.argv) > 3 else 'B1'; Z = np.load(f'{W}/{FN}'); m = Z['ok'] & ~Z['flag']; u, J = np.unique(Z['bot'][m], return_inverse=True); J = J.reshape(-1, 4); nb = len(u); order = np.argsort(Z['rank'][m], 1); no, nh = np.zeros((len(J), 4, 4)), np.zeros(len(J), bool); JV, own = Q.versions(u, J, np.array([t[:10] for t in Z['time'][m]])); BIN = (.5, .6, .7, .8, .9, .95, .99, 1.001)


def league(a):
    world, seed, th, al, I, w, gs = a[:7]; t = th.copy(); g = np.random.default_rng(seed); x = np.sort(th[I])[::-1]
    if world == '乙': i = I[g.integers(len(I))]; t[i] = x[0] + 10 / B
    if world == '丙': top = I[np.argsort(-th[I])[:30]]; t[top] = x[:30].mean() + g.normal(0, 1 / B, 30)
    dv = a[7]; q, L = Q.play(JV, t[own] + dv, al, seed, gs); t = (t - w @ t)[I]; out = {}; i, j = np.triu_indices(len(I), 1); rt = np.argsort(np.argsort(-t)) + 1; b = t.argmax()
    for nm, l, h in (('官网公式', no, nh), ('正式的量法', L, ~nh)):
        e, V, c = Q.fit(J, q, l, h, nb) if nm == '官网公式' else Q.account(J, JV, own, q, l, h, nb); e = e[I]; V = V[np.ix_(I, I)]; t = t + w[I] @ (e - t) / w[I].sum();                     # 整体高低对“谁比谁强”没有意义，先对齐再比误差
        R = Q.read(Q.post(e, V, 3000, 500, seed=seed)); P = R['P'][i, j]; p = np.maximum(P, 1 - P); ok = np.where(P >= .5, t[i] > t[j], t[i] < t[j]); o = np.argsort(-R['best']); k = int(np.searchsorted(R['best'][o].cumsum(), .95)) + 1; pb = R['best']; pt = R['top10']
        out[nm] = dict(pair=[[((p >= lo) & (p < hi)).sum(), p[(p >= lo) & (p < hi)].sum(), ok[(p >= lo) & (p < hi)].sum()] for lo, hi in zip(BIN, BIN[1:])], z=float(((e - t) / np.sqrt(np.diag(V))).std()), cover=float(((t >= R['lo']) & (t <= R['hi'])).mean()), covtop=float(((t >= R['lo']) & (t <= R['hi']))[rt <= 30].mean()), rank=float(((rt >= R['rlo']) & (rt <= R['rhi'])).mean()), half=float((R['hi'] - R['lo']).mean() / 2 * B), say=float(pb.max()), hit=bool(o[0] == b), size=k, inset=bool(b in o[:k]), logs=float(np.log(max(pb[b], 1e-4))), brier=[[((pb >= lo) & (pb < hi)).sum(), pb[(pb >= lo) & (pb < hi)].sum(), ((pb >= lo) & (pb < hi))[b]] for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, 1.01))], ten=[[((pt >= lo) & (pt < hi)).sum(), pt[(pt >= lo) & (pt < hi)].sum(), ((pt >= lo) & (pt < hi))[rt <= 10].sum()] for lo, hi in ((.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95))], sure=float((p >= .95).mean()), wrong=float(1 - ok[p >= .95].mean()), sure30=float((p >= .95)[(rt[i] <= 30) & (rt[j] <= 30)].mean()), err=float(np.abs(R['mid'] - t).mean() * B), order=float((np.sign(e[i] - e[j]) == np.sign(t[i] - t[j])).mean()))
    return world, out


if __name__ == '__main__':
    t0 = time.time(); L0 = Z[KEY][m].astype(float); hs = np.ones(len(J), bool); gs = Q.fit(J, order, L0, hs, nb, seat=True, full=True)[3]; v, V, c, vv, VV, cv = Q.account(J, JV, own, order, L0, hs, nb, True); dv = vv - v[own]; dv *= np.clip(1 - np.diag(VV) / np.maximum(dv ** 2, 1e-12), 0, 1); dv -= (np.bincount(own, dv * cv, nb) / c)[own]; I = np.nonzero(c >= 2000)[0]; w = c / c.sum(); y = Q.PL[np.argsort(order, 1)]; f = lambda a: a - (np.bincount(J.ravel(), a.ravel(), nb) / np.maximum(c, 1))[J]; rest = (f(y - L0 @ Q.PL) ** 2).sum() / (f(y) ** 2).sum(); al = Q.alpha(rest, J); T = Q.post(v[I], V[np.ix_(I, I)], 4000, 800); base = np.where(c < 300, np.median(v), v); print('满 2000 场的账号', len(I), '；真实牌谱扣掉运气后剩 %.1f%%，虚拟联赛照这个来' % (100 * rest)); jobs = []
    for s in range(N):
        for k, wd in enumerate('甲乙丙'): th = base.copy(); th[I] = T[(s * 3 + k) * 4000 // (3 * N)]; jobs.append((wd, 200000 + 1000 * k + s + 1, th, al, I, w, gs, dv))
    with Pool(int(os.environ.get('PROCS', 8))) as p: R = p.map(league, jobs, chunksize=1)
    out = {}
    for wd in ('甲', '乙', '丙', '全部'):
        print('——世界', wd)
        for nm in ('官网公式', '正式的量法'):
            X = [r[1][nm] for r in R if wd in (r[0], '全部')]; a = np.array([x['pair'] for x in X]).sum(0); g = lambda k: float(np.mean([x[k] for x in X])); bb, tt = np.array([x['brier'] for x in X], float).sum(0), np.array([x['ten'] for x in X], float).sum(0); pc = lambda z: ' '.join('%.0f→%.0f' % (100 * q[1] / max(q[0], 1), 100 * q[2] / max(q[0], 1)) for q in z); out[f'{wd} {nm}'] = {k: g(k) for k in ('z', 'cover', 'covtop', 'rank', 'half', 'say', 'hit', 'size', 'inset', 'logs', 'sure', 'wrong', 'sure30', 'err', 'order')} | dict(pair=a.astype(float).tolist(), best=bb.tolist(), ten=tt.tolist()); print(' %s　两两把握 说→真（%%）：%s｜误差÷估计误差 %.2f｜95%% 范围盖住 %.1f%%（前 30 名 %.1f%%）｜名次范围盖住 %.1f%%｜范围半宽 %.1f 分\n　　　　　最强：排第一的说 %.0f%%，真是 %.0f%%；各档 说→真（%%）%s；圈 %.0f 个，圈中 %.0f%%｜进前十 说→真（%%）%s\n　　　　　说得出九成五以上的对子 %.1f%%（其中错 %.1f%%），真前 30 名之间 %.1f%%｜平均误差 %.1f 分｜两两排对 %.1f%%' % (nm, pc(a), g('z'), 100 * g('cover'), 100 * g('covtop'), 100 * g('rank'), g('half'), 100 * g('say'), 100 * g('hit'), pc(bb), g('size'), 100 * g('inset'), pc(tt), 100 * g('sure'), 100 * g('wrong'), 100 * g('sure30'), g('err'), 100 * g('order')))
    json.dump(out, open(W + '/把握检查_新.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(len(R), '个联赛', round(time.time() - t0), '秒')
