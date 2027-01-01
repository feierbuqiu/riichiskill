"""同一批半庄，换一种得分目标，排名会不会变？例如把平台的得分换成天凤、雀魂的 PT，或者米 AI 各型号训练时用的得分。
做法：每个半庄每一家记 y = 顺位得分 + 每 1000 点的得分 × (终局点数 − 25000) / 1000，减去牌运（各顺位可能性的改变 × 各顺位的平均得分），
再解 y − 同桌平均 = (这一家 − 同桌平均) + 座位；换过权重的账号分段，最后按半庄数合成。报告的数：和三个平均水平的对手同桌，平均每个半庄多得几分。
牌运：12 月 2 日以前用真人牌谱练的网络，以后用机器人牌谱练的网络（同 59 号）。用法：run.sh 67_换一种得分目标.py <起始日期> <输出 json>"""
import csv, glob, importlib.util, json, os, sys, zipfile
import numpy as np
from multiprocessing import Pool
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import 量 as Q
p = importlib.util.spec_from_file_location('m59', H + '/59_历任榜首_当天.py'); M = importlib.util.module_from_spec(p); p.loader.exec_module(M); D0 = sys.argv[1]; X = M.X
OBJ = {'平台公式的得分': ((.75, 5 / 12, -1 / 12, -13 / 12), 0), '米AI的A（争取首位）': ((45, 0, -15, -30), .1), '米AI的B（均衡顺位）': ((45, 15, -15, -45), .1), '米AI的C和H（末位回避）': ((30, 15, 0, -45), .1), '天凤七段': ((90, 45, 0, -135), 0), '天凤十段': ((90, 45, 0, -180), 0), '雀魂玉之间雀圣一': ((125, 60, -5, -225), 1), '雀魂王座之间雀圣一': ((135, 65, -5, -225), 1)}
OBJ |= {'第%d位的比例' % (r + 1): (tuple(100. * (r == k) for k in range(4)), 0) for r in range(4)} | {'终局点数': ((0, 0, 0, 0), 1000)}


def pts(f): return [(g['played_at'], *[q['bot_id'] for q in P], *[q['score'] for q in P]) for g in json.loads(zipfile.ZipFile(f).read('games.json'))['games'] if g['player_count'] == 4 for P in [sorted(g['players'], key=lambda q: q['seat'])] if all(q['bot_id'] is not None for q in P)]


class Fit:
    """y − 同桌平均 = φ(这一家) − 同桌四家 φ 的平均 + 座位。方程整体加一个常数不变，所以用广义逆（去掉那两个方向），否则误差算不准"""
    def __init__(s, JV, k):
        s.JV, s.k, s.m = JV, k, k + 4; n = len(JV); s.ix = np.concatenate([JV, np.broadcast_to(k + np.arange(4), (n, 4))], 1); s.at = [[(s.ix[:, a] * s.m + s.ix[:, b]) for b in range(8)] for a in range(8)]; C = np.eye(4) - .25; A = np.zeros(s.m ** 2)
        for a in range(8):
            for b in range(8): A += np.bincount(s.at[a][b], minlength=s.m ** 2) * C[a % 4, b % 4]
        w, U = np.linalg.eigh(A.reshape(s.m, s.m)); good = w > 1e-7 * w.max(); s.drop = int((~good).sum()); s.Ai = (U[:, good] / w[good]) @ U[:, good].T
    def point(s, y): u = y - y.mean(1, keepdims=True); s.u = u; return s.Ai @ np.bincount(s.ix.ravel(), np.concatenate([u, u], 1).ravel(), s.m)
    def resid(s, x): f = x[s.JV] + x[s.k:]; return s.u - (f - f.mean(1, keepdims=True))
    def cov(s, r1, r2):
        a1, a2, S = np.concatenate([r1, r1], 1), np.concatenate([r2, r2], 1), np.zeros(s.m ** 2)
        for a in range(8):
            for b in range(8): S += np.bincount(s.at[a][b], a1[:, a] * a2[:, b], s.m ** 2)
        return (s.Ai @ S.reshape(s.m, s.m) @ s.Ai)[:s.k, :s.k]


if __name__ == '__main__':
    M.luck(); d = M.day >= D0; day, bot, rank, L, has, tm = M.day[d], M.bot[d], M.rank[d], M.L[d], M.has[d], M.tm[d]; F = sorted({os.path.basename(f)[:10]: f for f in glob.glob(M.os.environ['D'] + '/牌谱_更早/2026-1*.zip') + glob.glob(M.os.environ['D'] + '/牌谱/2026-1*.zip') if os.path.basename(f)[:10] >= D0}.items())
    with Pool(8) as P: R = [r for a in P.map(pts, [f for _, f in F], chunksize=1) for r in a]
    at = {r[:5]: r[5:] for r in R}; sc = np.array([at.get((t, *map(int, b)), (-1,) * 4) for t, b in zip(tm.tolist(), bot.tolist())], float); ok = has & (sc[:, 0] != -1) & (abs(sc.sum(1) - 1e5) < 6000); print('半庄', len(tm), '；有点数又扣过牌运的', ok.sum()); day, bot, rank, L, sc = day[ok], bot[ok], rank[ok] - rank[ok].min(), L[ok], sc[ok]
    u, J = np.unique(bot, return_inverse=True); J = J.reshape(-1, 4); JV, own = Q.versions(u, J, day); k = len(own); c = np.bincount(JV.ravel(), minlength=k).astype(float); tot = np.bincount(own, c); z = (sc - 25000) / 1000; mr = np.array([z[rank == r].mean() for r in range(4)]); site = {x['bot_id']: x['bot_name'] for x in json.load(open(X + '官网每日榜/2026-12-31.json', encoding='utf8'))['entries']}; board = [i for i, a in enumerate(u) if int(a) in site]; out = {}; MI = {245: 'C', 833: 'H', 553: 'B', 885: 'Fork-L'}; T = {}
    A = np.zeros((len(u), k)); A[own, np.arange(k)] = c; A /= tot[:, None]; w = tot[board] / tot[board].sum(); G = Fit(JV, k); print('去掉的方向', G.drop); num = {a: int(np.nonzero(u == a)[0][0]) for a in MI}; keep = {}; cov = lambda r1, r2: .5625 * A @ G.cov(r1, r2) @ A.T
    for nm, (pt, kap) in OBJ.items():
        pt = np.array(pt, float); raw = pt[rank] + kap * z; y = raw - L @ (pt + kap * mr); E0 = .75 * A @ G.point(raw)[:k]; x = G.point(y); r = G.resid(x); E, C = .75 * A @ x[:k], cov(r, r); keep[nm] = (E, r); cen = np.average(E[board], weights=w); cen0 = np.average(E0[board], weights=w); o = np.argsort(-E[board]); rk = {int(u[board[i]]): j + 1 for j, i in enumerate(o)}; T[nm] = E[board]; row = {}
        # 表8报告相对榜单加权均值的差，误差也按同一个对比计算。两账号之差仍用原协方差阵。
        cov_mean = C[:, board] @ w
        centered_var = np.diag(C) - 2 * cov_mean + w @ cov_mean[board]
        for a, n in MI.items(): i = int(np.nonzero(u == a)[0][0]); row[n] = dict(得分=round(E[i] - cen, 3), 误差=round(1.96 * max(0., centered_var[i]) ** .5, 3), 没扣牌运=round(E0[i] - cen0, 3), 名次=rk.get(a))
        gap = {}
        for a, b in ((245, 553), (833, 553), (245, 833)): i, j = (int(np.nonzero(u == q)[0][0]) for q in (a, b)); s = (C[i, i] + C[j, j] - 2 * C[i, j]) ** .5; g = E[i] - E[j]; gap[MI[a] + '减' + MI[b]] = [round(g, 3), round(1.96 * s, 3), round(100 * float(.5 * (1 + __import__('math').erf(g / s / 2 ** .5))), 1)]
        out[nm] = dict(顺位得分=[round(float(x), 4) for x in pt], 每千点=kap, 米AI=row, 差=gap, 前十=[[site[int(u[board[i]])], int(u[board[i]]), round(float(E[board[i]] - cen), 3)] for i in o[:10]])
    # 一位、二位、三位得分不变，四位扣多少分，甲才会比乙强：差 = 常数 + 每多扣一分的变化 × 扣分
    def even(hi, lo, pt, kap):
        i, j = num[hi], num[lo]; f = lambda nm: keep[nm][0][i] - keep[nm][0][j]; q = [f('第%d位的比例' % r) / 100 for r in (1, 2, 3, 4)]; b = -q[3]; a0 = sum(p * x for p, x in zip(pt, q)) + kap * f('终局点数') / 1000; return round(float(-a0 / b), 1)
    out_even = {MI[a] + '比' + MI[b] + '强，四位至少要扣': even(a, b, (125, 60, -5), 1) for a, b in ((245, 553), (833, 553))}; print('玉之间的一二三位得分不变：', out_even)
    rho = lambda a, b: float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1]); base = T['平台公式的得分']; top = lambda a: set(np.argsort(-a)[:10])
    for nm in out: out[nm]['和平台公式得分的名次相关'] = round(rho(T[nm], base), 4); out[nm]['前十里相同的'] = len(top(T[nm]) & top(base))
    off = {int(r['编号']): -int(r['名次']) for r in csv.DictReader(open(X + '实力榜.csv', encoding='utf-8-sig'))}; main = np.array([off[int(u[i])] for i in board], float)                     # 第 5.6 节的正式排名
    for nm in out: out[nm]['和正式排名的名次相关'] = round(rho(T[nm], main), 4); out[nm]['和正式排名前十相同的'] = len(top(T[nm]) & top(main))
    res = dict(起始=D0, 半庄=int(ok.sum()), 各型号半庄数={n: int(tot[num[a]]) for a, n in MI.items()}, 四位扣分=out_even, 目标=out); json.dump(res, open(sys.argv[2], 'w', encoding='utf8'), ensure_ascii=False, indent=1); print('各型号半庄数', res['各型号半庄数'])
    for nm, r in out.items(): print('%-16s' % nm, {n: '%+.2f±%.2f（没扣 %+.2f）第%s' % (x['得分'], x['误差'], x['没扣牌运'], x['名次']) for n, x in r['米AI'].items()}, '｜', {a: '%+.2f±%.2f %.0f%%' % tuple(b) for a, b in r['差'].items()}, '｜相关 %.3f 前十同 %d' % (r['和平台公式得分的名次相关'], r['前十里相同的']))
