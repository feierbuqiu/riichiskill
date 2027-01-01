"""官网每日榜 28 天的榜首，登顶那一天有几分是运气、真是最强的把握有多大。每一天都用和官网相同的 30 天窗口、当天的名单重新量。
12 月 2 日以后的运气用机器人网络；11 月 6 日到 12 月 1 日的牌局机器人网络练过，改用天凤网络（一局没见过，平均同样是 0）。11 月 5 日没有算，只影响 12 月 4 日那一天的窗口。
用法：run.sh 59_历任榜首_当天.py　写数据文件夹：历任榜首_当天.csv"""
import csv, datetime as dt, glob, json, os, sys
import numpy as np, pyarrow.parquet as pq
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
B, W = Q.B, os.environ['RL_W']; X = os.environ['D'] + '/'; H1 = W + '/train/riichiskill'; z = dict(np.load(W + '/指纹.npz')); g = (z['time'] >= '2026-11-05') & (z['time'] < '2027-01-01'); tm, bot, rank = z['time'][g], z['ids'][g].astype(np.int64), z['rank'][g].astype(np.int64); day = np.array([t[:10] for t in tm]); L, has = np.zeros((len(tm), 4, 4)), np.zeros(len(tm), bool)


def luck():
    pos = {(t, *b): i for i, (t, b) in enumerate(zip(tm.tolist(), bot.tolist()))}; assert len(pos) == len(tm)
    def put(time, bots, l, ok): ix = np.array([pos.get((t, *b), -1) for t, b in zip(time.tolist(), bots.tolist())]); k = ok & (ix >= 0); L[ix[k]] = l[k]; has[ix[k]] = True
    R = dict(np.load(W + '/运气_30天.npz')); put(R['time'], R['bot'], R['B1'], R['ok'] & ~R['flag'])
    for y in (2016, 2017, 2018, 2019):
        gt = dict(np.load(f'{H1}/runs/luck_baseline/gtab/games_{y}.npz')); n = len(gt['game_id']); klo, khi = gt['klo'], gt['khi']; t = pq.read_table(f'{W}/train/对局_{y}.parquet'); p = {a: i for i, a in enumerate(t.column('game_id').to_pylist())}; ix = np.array([p[a] for a in gt['game_id'].astype(str)]); c = lambda k: np.array(t.column(k).to_pylist())[ix]; ok = gt['keep'].copy(); tot = np.zeros((n, 4, 4)); d = np.load(f'{H1}/runs/luck_big/corr/L5_{y}.npz'); per = lambda r, v: (lambda gi: (np.stack([np.bincount(gi, v[:, s, q].astype(float), n) for s in range(4) for q in range(4)], 1).reshape(n, 4, 4), np.bincount(gi, minlength=n) == khi - klo))(np.searchsorted(klo, r.astype(np.int64), side='right') - 1)
        for q in ('deal', 'ind', 'draw'): a, w = per(d['rows'], d[q].reshape(-1, 4, 4)); tot += a; ok &= w
        d = np.load(f'{H1}/runs/luck_baseline/ura/{y}.npz'); tot += per(d['rows'], d['L'])[0]; put(c('played_at'), np.stack([c(f'bot{i}') for i in range(4)], 1), tot, ok)


def one(f):
    e = json.load(open(f, encoding='utf8')); d1 = e['date']; d0 = (dt.date.fromisoformat(d1) - dt.timedelta(29)).isoformat(); m = (day >= d0) & (day <= d1); site = {x['bot_id']: x for x in e['entries']}; u, J = np.unique(bot[m], return_inverse=True); J = J.reshape(-1, 4); nb = len(u); order = np.argsort(rank[m], 1); l, h = L[m], has[m]; JV, own = Q.versions(u, J, day[m]); c = np.bincount(J.ravel(), minlength=nb); v0, V0, _ = Q.fit(J, order, l * 0, h & False, nb); v1, V1, _, vv, VV, cv = Q.account(J, JV, own, order, l, h, nb, True); b0 = Q.fit(JV, order, l * 0, h & False, len(own)); seg = np.bincount(own, b0[0] * b0[2], nb) / c
    lim = min(x['games'] for x in site.values()); I = np.nonzero(c >= min(lim, 2000))[0]; on = np.array([int(x) in site for x in u[I]]); top = min(site.values(), key=lambda x: x['rank']); T = Q.post(v1[I], V1[np.ix_(I, I)], 4000, 800)[:, on]; I = I[on]; R = Q.read(T); k = int(np.nonzero(u[I] == top['bot_id'])[0][0]); o = np.argsort(-R['mid']); best = np.argsort(-R['best'])[0]; a = own == I[k]; return dict(日=d1, 名=top['bot_name'], 号=top['bot_id'], 场=int(c[I[k]]), 官网把握=100 * top['p_top1'], 运气=B * (seg[I[k]] - v1[I[k]]), 名次=int(np.nonzero(o == k)[0][0]) + 1, 把握=100 * R['best'][k], 前十=100 * R['top10'][k], 范围='%d–%d' % (R['rlo'][k], R['rhi'][k]), 最可能=site[int(u[I[best]])]['bot_name'], 最可能把握=100 * R['best'][best], 覆盖=100 * h.mean(), 人数=len(I))


if __name__ == '__main__':
    luck(); print('扣过运气', '%.1f%%' % (100 * has.mean())); F = sorted(glob.glob(X + '官网每日榜/2026-*.json'))
    with Pool(9) as p: R = p.map(one, F, chunksize=1)
    with open(X + '历任榜首_当天.csv', 'w', encoding='utf-8-sig', newline='') as h: w = csv.writer(h); w.writerow(['日期', '官网榜首', '编号', '当时场数', '官网给的第一把握%', '当天有几分是运气', '我们量出来排第几', '名次范围', '真是最强的把握%', '进前十的把握%', '我们认为最可能最强的', '它的把握%', '窗口里扣过运气的%', '名单人数']); w.writerows([[r['日'], r['名'], r['号'], r['场'], round(r['官网把握'], 1), round(r['运气'], 1), r['名次'], r['范围'], round(r['把握'], 1), round(r['前十'], 1), r['最可能'], round(r['最可能把握'], 1), round(r['覆盖'], 1), r['人数']] for r in R])
    for r in R: print(r['日'][5:], '%-12s #%d 场数 %d｜官网 %.0f%%｜运气 %+.1f｜我们排第 %d（%s）｜最强 %.0f%%｜前十 %.0f%%｜最可能的是 %s %.0f%%｜覆盖 %.0f%%' % (r['名'], r['号'], r['场'], r['官网把握'], r['运气'], r['名次'], r['范围'], r['把握'], r['前十'], r['最可能'], r['最可能把握'], r['覆盖']))
    a = np.array([[r['官网把握'], r['运气'], r['把握'], r['名次']] for r in R]); print('28 天平均：官网给榜首的第一把握 %.0f%%，我们给的 %.0f%%；当天的运气平均 %+.1f 分，正的 %d 天；我们也排第一的 %d 天' % (a[:, 0].mean(), a[:, 2].mean(), a[:, 1].mean(), (a[:, 1] > 0).sum(), (a[:, 3] == 1).sum()))
