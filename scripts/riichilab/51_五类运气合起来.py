"""把 30 天（12 月 2–31 日）每一场的四类运气（配牌、宝牌指示牌、摸牌、里宝牌）合到一起，比较哪一种扣法去掉的起伏最多。两套网络：L5 = 天凤真人牌谱练的；B1 = 机器人自己的牌谱练的，这 30 天一局都没见过。
起家座位不当运气扣：RiichiLab 的座位并不随机（有的账号 75% 的对局坐起家），名次网络又会把“弱的账号常坐起家”误当成“坐起家吃亏”。座位的高低改在量实力时和账号一起解（量.py 的 seat）。
每一类运气乘多大的系数，用一段日子定、在另一段日子上用（前 11 天和后 19 天互换），所以系数和被修正的对局无关，平均仍然是 0。
写 $RL_W/运气_30天.npz：time、bot、rank、ok、flag，以及每种扣法的 (n,4,4)。用法：run.sh 51_五类运气合起来.py"""
import os, sys, json
import numpy as np, pyarrow.parquet as pq
RS, W = os.environ['RS'], os.environ['RL_W']; sys.path.insert(0, RS + '/src')
from riichiskill.value.grp import load_grp
from riichiskill.value.features import make_states
R4 = np.arange(1, 5.); PL = np.array([-.75, -5 / 12, 1 / 12, 13 / 12]); H0, H1 = W + '/home/riichiskill', W + '/train/riichiskill'; X0 = make_states([0], [1], [0], [0], [0], np.full((1, 4), 25000)); S = {'L5': load_grp('G3', root=RS + '/results/grp/models').seat_rank_probs(X0)[0] - .25, 'B1': load_grp('G3', root=H1 + '/runs/grp').seat_rank_probs(X0)[0] - .25}; print('起家到北家的起跑优势（平均顺位）：天凤网络', (S['L5'] @ R4).round(4), '机器人网络', (S['B1'] @ R4).round(4)); M, A = {k: [] for k in ('time', 'bot', 'rank', 'ok', 'flag')}, {}
for base, ys in ((H1, (2020, 2021, 2022)), (H0, (2021, 2022, 2023, 2024))):
    for y in ys:
        gt = np.load(f'{base}/runs/luck_baseline/gtab/games_{y}.npz'); n = len(gt['game_id']); klo, khi = gt['klo'], gt['khi']; f = f'{W}/对局_{y}.parquet' if base == H0 else f'{W}/train/对局_{y}.parquet'; t = pq.read_table(f); pos = {g: i for i, g in enumerate(t.column('game_id').to_pylist())}; ix = np.array([pos[g] for g in gt['game_id'].astype(str)]); c = lambda k: np.array(t.column(k).to_pylist())[ix]; ok = gt['keep'].copy()
        M['time'].append(c('played_at')); M['bot'].append(np.stack([c(f'bot{i}') for i in range(4)], 1)); M['rank'].append(np.stack([c(f'rank{i}') for i in range(4)], 1)); M['flag'].append(c('disconnected') | c('penalized')); assert (M['rank'][-1][ok] - 1 == gt['ranks'][ok]).all()
        def per_game(rows, v, full=False):
            rows = rows.astype(np.int64); gi = np.searchsorted(klo, rows, side='right') - 1; assert (rows < khi[gi]).all() and len(np.unique(rows)) == len(rows); a = np.stack([np.bincount(gi, v[:, s, r].astype(np.float64), n) for s in range(4) for r in range(4)], 1).reshape(n, 4, 4).astype(np.float32); return (a, np.bincount(gi, minlength=n) == khi - klo) if full else a
        for k in ('L5', 'B1'):
            z = np.load(f'{base}/runs/luck_big/corr/{k}_{y}.npz')
            for q in ('deal', 'ind', 'draw'): a, whole = per_game(z['rows'], z[q].reshape(-1, 4, 4), True); ok &= whole; A.setdefault((k, q), []).append(a)
            A.setdefault((k, 'start'), []).append(np.repeat(S[k][None], n, 0).astype(np.float32))
        z = np.load(f'{base}/runs/luck_baseline/ura/{y}.npz'); A.setdefault(('', 'ura'), []).append(per_game(z['rows'], z['L'])); M['ok'].append(ok)
M = {k: np.concatenate(v) for k, v in M.items()}; A = {k: np.concatenate(v) for k, v in A.items()}; m = M['ok'] & ~M['flag']; bot, rank = M['bot'][m], M['rank'][m]; late = M['time'][m] >= '2026-12-13'; u, b = np.unique(bot, return_inverse=True); b = b.reshape(-1, 4); nb = len(u); print('半庄', len(m), '可用', m.sum(), '其中 12-13 以后', late.sum(), '账号', nb)
ct = np.array([np.bincount(b[x].ravel(), minlength=nb) for x in (~late, late)]); day = np.unique(np.array([t[:10] for t in M['time'][m]]), return_inverse=True)[1]


def rest(y, x=slice(None)): j = b[x]; c = np.bincount(j.ravel(), minlength=nb); a = np.bincount(j.ravel(), y.ravel(), nb) / np.maximum(c, 1); return y - a[j]


hour = np.unique(np.array([t[:13] for t in M['time'][m]]), return_inverse=True)[1]; V0 = np.bincount(hour, (rest(PL[rank - 1]) ** 2).sum(1)); N0 = np.bincount(hour, (rest(rank.astype(float)) ** 2).sum(1))
def line(nm, L, base=None):
    """每一场先记成官网公式给的分（势均力敌时四个名次各值多少），扣掉运气，再看同一个账号内部的起伏剩多少；误差按小时分块"""
    e = np.bincount(hour, (rest(PL[rank - 1] - L @ PL) ** 2).sum(1)); q = np.bincount(hour, (rest(rank - L @ R4) ** 2).sum(1)); J = lambda a, B: np.sqrt((len(B) - 1) / len(B) * (((a.sum() - a) / (B.sum() - B) - a.sum() / B.sum()) ** 2).sum()); print('%-34s 剩 %.2f%% ± %.2f（按平均顺位算 %.2f%%），相当于场数 %.3f 倍' % (nm, 100 * e.sum() / V0.sum(), 196 * J(e, V0), 100 * q.sum() / N0.sum(), V0.sum() / e.sum()) + ('' if base is None else '；比“%s” %+.2f ± %.2f 个百分点' % (base[0], 100 * (e.sum() - base[1].sum()) / V0.sum(), 196 * J(e - base[1], V0)))); return nm, e


P = {k: v[m].astype(np.float64) for k, v in A.items()}; tot = lambda k, ura=True: sum(P[k, q] for q in ('deal', 'ind', 'draw')) + (P['', 'ura'] if ura else 0); out = {}
print('——一类一类看（单独扣）'); [line(f'只扣{nm}（{k}）', P[k, q]) for k, q, nm in [('', 'ura', '里宝牌')] + [(k, q, nm) for q, nm in (('deal', '配牌'), ('ind', '宝牌指示牌'), ('draw', '摸牌')) for k in ('L5', 'B1')]]
print('——合起来'); a0 = line('天凤网络，三类（原来用的）', tot('L5', False)); a1 = line('天凤网络，加里宝牌', tot('L5'), a0); b0 = line('机器人网络，三类', tot('B1', False), a0); b1 = line('机器人网络，加里宝牌', tot('B1'), a1); line('两套取平均，加里宝牌', (tot('L5') + tot('B1')) / 2, a1); out['L5'] = tot('L5'); out['B1'] = tot('B1'); out['平均'] = (out['L5'] + out['B1']) / 2


def cross(parts):
    """系数：一段定，另一段用"""
    Y = PL[rank - 1]; X = [p @ PL for p in parts]; L = np.zeros((len(rank), 4, 4)); co = []
    for fit, use in ((late, ~late), (~late, late)): Z = np.stack([rest(x[fit], fit).ravel() for x in X], 1); be = np.linalg.lstsq(Z, rest(Y[fit], fit).ravel(), rcond=None)[0]; co.append(be.round(3)); L[use] = sum(w * p[use] for w, p in zip(be, parts))
    return L, co


print('——每一类的系数由另一段日子定'); q5 = ('deal', 'ind', 'draw'); Lb, co = cross([P['B1', q] for q in q5] + [P['', 'ura']]); line('机器人网络，加里宝牌，配系数', Lb, b1); print('   系数（配牌、指示牌、摸牌、里宝）：后段定', co[0], '前段定', co[1]); La, co = cross([P['L5', q] for q in q5] + [P['', 'ura']]); line('天凤网络，加里宝牌，配系数', La, a1); print('   系数：后段定', co[0], '前段定', co[1]); Lc, co = cross([P['B1', q] for q in q5] + [P['', 'ura']] + [P['L5', q] for q in q5]); line('两套一起，配系数', Lc, b1); print('   系数（机器人配牌、指示牌、摸牌、里宝，天凤配牌、指示牌、摸牌）：后段定', co[0], '前段定', co[1]); out['B1配系数'] = Lb; out['两套配系数'] = Lc
for nm, L in (('天凤网络', out['L5']), ('机器人网络', out['B1']), ('机器人网络配系数', Lb)):
    x = L @ PL; c = ct.sum(0); mu = np.bincount(b.ravel(), x.ravel(), nb) / np.maximum(c, 1); sd = np.sqrt(np.bincount(b.ravel(), (x ** 2).ravel(), nb) / np.maximum(c, 1)); s = (mu / (sd / np.sqrt(np.maximum(c, 1))))[c >= 1000]; print('%s：给每个账号扣的运气，平均 ÷ 误差 的标准差 %.2f（不偏向谁时接近 1），超过 1.96 的占 %.1f%%，最大 %.1f' % (nm, s.std(), 100 * (np.abs(s) > 1.96).mean(), np.abs(s).max()))
print('两套网络对同一场算出来的运气，相关 %.3f' % np.corrcoef((out['L5'] @ PL).ravel(), (out['B1'] @ PL).ravel())[0, 1]); k0 = np.nonzero(m)[0]; full = lambda L: (lambda z: (z.__setitem__(k0, L), z)[1])(np.zeros((len(m), 4, 4), np.float32)); np.savez(W + '/运气_30天.npz', **{k: v for k, v in M.items()}, **{k: full(v) for k, v in out.items()}); np.save(W + '/里宝_30天.npy', full(P['', 'ura'])); print('写好', W + '/运气_30天.npz')
