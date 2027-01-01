"""论文里“量得稳不稳、准不准”这一部分的全部数字，一次算齐，写成一份 JSON。复核时追加的三项（两半排反的比例、不筛选的比例、把挑人和比较分开）也在这里用我们自己的程序重算。
输出文件夹由环境变量 OUT 给出。用法：OUT=<文件夹> run.sh 62_论文数字.py"""
import importlib, json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); M = importlib.import_module('53_真牌谱谁量得准'); Q = M.Q; B = M.B; ct, n, nb, J, JV, own, order = M.ct, M.n, M.nb, M.J, M.JV, M.own, M.order
WAY = {'platform': '官网公式', 'luck': '只减运气', 'version': '只把换过权重的分段', 'full': '正式的量法（两样都做）', 'human': '正式的量法，运气用天凤网络'}; BIG = np.nonzero(ct >= 2000)[0]; IU = np.triu_indices(len(BIG), 1); TEN = np.nonzero(ct >= 10000)[0]; w = ct[BIG] / ct[BIG].sum(); C = np.eye(len(BIG)) - w


def half(a):
    """整桌随机分成互不重叠的两半，各量一次"""
    k, s = a; x = np.random.default_rng(s).random(n) < .5; (v1, V1), (v2, V2) = M.go(WAY[k], x), M.go(WAY[k], ~x); d = (v1 - v2)[BIG]; d = d - w @ d; s1 = np.sqrt(np.diag(V1)[BIG] + np.diag(V2)[BIG]); i, j = IU; flip = np.sign(v1[BIG][i] - v1[BIG][j]) != np.sign(v2[BIG][i] - v2[BIG][j]); t = np.triu_indices(len(TEN), 1); f2 = np.sign(v1[TEN][t[0]] - v1[TEN][t[1]]) != np.sign(v2[TEN][t[0]] - v2[TEN][t[1]]); return k, float(np.abs(d).mean() * B), float((d / s1).std()), int(flip.sum()), int(f2.sum()), float(np.corrcoef(v1[BIG], v2[BIG])[0, 1]), (d * B).round(2).tolist()


LAB = np.random.default_rng(710).integers(0, 10, n)
def tenth(f):
    """九份用平台的公式定参照，一份分别量"""
    s, r = LAB == f, LAB != f; vb, Vb = M.go('官网公式', r); i, j = IU; g = vb[BIG][i] - vb[BIG][j]; D = Vb[np.ix_(BIG, BIG)]; sd = np.sqrt(np.diag(D)[i] + np.diag(D)[j] - 2 * D[i, j]); known = np.abs(g) > 2.576 * sd; top = np.argsort(-vb[BIG]); t30 = np.isin(i, top[:30]) & np.isin(j, top[:30]); t10 = np.isin(i, top[:10]) & np.isin(j, top[:10]); ref = np.einsum('ij,jk,ik->i', C, D, C); W, E = {}, {}
    for k in WAY: v, _ = M.go(WAY[k], s); e = v[BIG]; W[k] = np.sign(e[i] - e[j]) != np.sign(g); d = e - vb[BIG]; E[k] = (d - w @ d) ** 2 * B * B
    return known, W, E, ref * B * B, np.abs(g) * B, t30, t10


def pick(f):
    """两份只用来挑出前 K 名（平台的公式），其余八份平分两半，各量一次，数排反几对"""
    a = np.isin(LAB, (f, (f + 1) % 10)); rest = [(f + 2 + q) % 10 for q in range(8)]; h1, h2 = np.isin(LAB, rest[:4]), np.isin(LAB, rest[4:]); v, _ = M.go('官网公式', a); o = BIG[np.argsort(-v[BIG])]; R = {k: (M.go(WAY[k], h1)[0], M.go(WAY[k], h2)[0]) for k in ('platform', 'luck', 'full')}; out = {}
    for K in (10, 30, 50): T = o[:K]; i, j = np.triu_indices(K, 1); out[K] = {k: int((np.sign(x[T][i] - x[T][j]) != np.sign(y[T][i] - y[T][j])).sum()) for k, (x, y) in R.items()}
    return out


if __name__ == '__main__':
    t0 = time.time(); O = os.environ['OUT']; os.makedirs(O, exist_ok=True); out = dict(games_clean=int(n), bots_clean=int(nb), accounts=len(BIG), segments=len(own), pairs=len(IU[0]), accounts_10k=len(TEN), pairs_10k=len(TEN) * (len(TEN) - 1) // 2)
    with Pool(9) as p: h = p.map_async(half, [(k, s) for s in range(4) for k in WAY], chunksize=1); t = p.map_async(tenth, range(10), chunksize=1); c = p.map_async(pick, (0, 2, 4, 6, 8), chunksize=1); h, t, c = h.get(), t.get(), c.get()
    out['halves'] = {k: dict(mean_abs=float(np.mean([x[1] for x in h if x[0] == k])), z=float(np.mean([x[2] for x in h if x[0] == k])), flips=int(sum(x[3] for x in h if x[0] == k)), flips_by_split=[x[3] for x in h if x[0] == k], flips_10k=int(sum(x[4] for x in h if x[0] == k)), corr=float(np.mean([x[5] for x in h if x[0] == k])), diffs=[y for x in h if x[0] == k and k in ('platform', 'full') for y in x[6]]) for k in WAY}; out['halves_total'] = 4 * len(IU[0]); out['halves_total_10k'] = 4 * out['pairs_10k']
    K = np.stack([x[0] for x in t]); G = np.stack([x[4] for x in t]); T30, T10 = np.stack([x[5] for x in t]), np.stack([x[6] for x in t]); W = {k: np.stack([x[1][k] for x in t]) for k in WAY}; seen = K.any(0); E = {k: np.stack([x[2][k] for x in t]).mean(0) for k in WAY}; ref = np.stack([x[3] for x in t]).mean(0); q = {}
    for k in WAY: q[k] = dict(screened=int(W[k][K].sum()), unscreened=int(W[k].sum()), by_fold=[float(W[k][f][K[f]].mean()) for f in range(10)], top30=int(W[k][T30].sum()), top10=int(W[k][T10].sum()), per_pair=float(((W[k] & K).sum(0)[seen] / K.sum(0)[seen]).mean()), rmse=float(np.sqrt((w * (E[k] - ref)).sum())), closer=int((E[k] < E['platform']).sum()), gained=int((W['platform'] & ~W[k] & K).sum()), lost=int((~W['platform'] & W[k] & K).sum()), by_gap={f'{lo}-{hi}': [int((K & (G >= lo) & (G < hi)).sum()), int((W[k] & K & (G >= lo) & (G < hi)).sum())] for lo, hi in ((0, 30), (30, 60), (60, 100), (100, 10 ** 6))})
    out['tenth'] = dict(total=int(K.size), screened=int(K.sum()), distinct=int(seen.sum()), always=int(K.all(0).sum()), top30_total=int(T30.sum()), top30_screened=int((T30 & K).sum()), top10_total=int(T10.sum()), top10_screened=int((T10 & K).sum()), games=float(ct[BIG].mean() / 10), methods=q)
    out['pick'] = {str(K): dict(total=5 * K * (K - 1) // 2, **{k: [x[K][k] for x in c] for k in ('platform', 'luck', 'full')}) for K in (10, 30, 50)}
    json.dump(out, open(O + '/repeatability.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); a = out['halves']; print('两半：', {k: (round(a[k]['mean_abs'], 2), a[k]['flips'], '%.2f%%' % (100 * a[k]['flips'] / out['halves_total']), a[k]['flips_10k'], round(a[k]['z'], 2)) for k in WAY}, '分母', out['halves_total'], out['halves_total_10k']); print('一成对九成：', {x: out['tenth'][x] for x in ('total', 'screened', 'distinct', 'always', 'top30_total', 'top30_screened', 'top10_total', 'top10_screened')})
    for k in WAY: x = q[k]; print('  %-9s 筛选 %d（%.2f%%） 不筛选 %d（%.2f%%） 按对子等权 %.2f%% 参照前 30 内部 %d 前 10 内部 %d 误差 %.1f 更接近 %d' % (k, x['screened'], 100 * x['screened'] / K.sum(), x['unscreened'], 100 * x['unscreened'] / K.size, 100 * x['per_pair'], x['top30'], x['top10'], x['rmse'], x['closer']))
    print('挑人和比较分开：', out['pick']); print(round(time.time() - t0), '秒')
