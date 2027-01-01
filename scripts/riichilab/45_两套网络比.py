"""天凤真人练的估值网络（L5）和机器人自己练的（B1），谁把运气扣得更干净。同一批牌局：12 月 2 到 31 日，机器人网络一局都没见过。
量什么：扣掉运气以后，同一个账号每一场名次的起伏还剩多少（越少越干净）；平均会不会偏向谁。两套都把每一场的修正存下来：$RL_W/两套运气_30天.npz（只在本机）。
用法：run.sh 45_两套网络比.py"""
import glob, os, sys
import numpy as np, pyarrow.parquet as pq
RS, W = os.environ['RS'], os.environ['RL_W']; sys.path.insert(0, RS + '/src')
from riichiskill.value.grp import load_grp
from riichiskill.value.features import make_states
R4 = np.arange(1, 5); H0, H1 = W + '/home/riichiskill', W + '/train/riichiskill'; X0 = make_states(np.zeros(1, int), np.ones(1, int), np.zeros(1, int), np.zeros(1, int), np.zeros(1, int), np.full((1, 4), 25000)); S = {'L5': load_grp('G3', root=RS + '/results/grp/models').seat_rank_probs(X0)[0] - .25, 'B1': load_grp('G3', root=H1 + '/runs/grp').seat_rank_probs(X0)[0] - .25}; print('起家到北家的起跑优势（平均顺位）：天凤网络', (S['L5'] @ R4).round(4), '机器人网络', (S['B1'] @ R4).round(4)); out = {k: [] for k in ('time', 'bot', 'rank', 'ok', 'flag', 'L5', 'B1', 'L5d', 'B1d')}
for base, ys in ((H1, (2020, 2021, 2022)), (H0, (2021, 2022, 2023, 2024))):
    for y in ys:
        gt = np.load(f'{base}/runs/luck_baseline/gtab/games_{y}.npz'); n = len(gt['game_id']); klo, keep = gt['klo'], gt['keep']; T = None; f = f'{W}/对局_{y}.parquet' if base == H0 else f'{W}/train/对局_{y}.parquet'; t = pq.read_table(f); pos = {g: i for i, g in enumerate(t.column('game_id').to_pylist())}; ix = np.array([pos[g] for g in gt['game_id'].astype(str)]); c = lambda k: np.array(t.column(k).to_pylist())[ix]; out['time'].append(c('played_at')); out['bot'].append(np.stack([c(f'bot{i}') for i in range(4)], 1)); out['rank'].append(np.stack([c(f'rank{i}') for i in range(4)], 1)); fl = c('disconnected') | c('penalized'); out['flag'].append(fl); ok = keep.copy()
        for k in ('L5', 'B1'):
            z = np.load(f'{base}/runs/luck_big/corr/{k}_{y}.npz'); gi = np.searchsorted(klo, z['rows'].astype(np.int64), side='right') - 1; tot = np.repeat(S[k][None], n, 0)
            for q in ('deal', 'ind', 'draw'):
                a = np.zeros((n, 16)); np.add.at(a, gi, z[q].reshape(-1, 16).astype(np.float64)); a = a.reshape(n, 4, 4); tot = tot + a
                if q == 'draw': out[k + 'd'].append(a)
            out[k].append(tot); g = np.zeros(n, bool); g[np.unique(gi)] = True; ok &= g
        out['ok'].append(ok)
Z = {k: np.concatenate(v) for k, v in out.items()}; m = Z['ok'] & ~Z['flag']; np.savez(W + '/两套运气_30天.npz', **{k: (v.astype(np.float32) if v.dtype == float else v) for k, v in Z.items()}); print('半庄', len(m), '可用', m.sum()); bot, rank = Z['bot'][m], Z['rank'][m].astype(float); u, b = np.unique(bot, return_inverse=True); b = b.reshape(-1, 4); ct = np.bincount(b.ravel())


def rest(y):
    """同一个账号内部的起伏（已减去账号平均和桌平均的影响）"""
    a = np.bincount(b.ravel(), y.ravel()) / ct; return y - a[b]


half = np.random.default_rng(0).integers(0, 200, len(rank)); V0 = (rest(rank) ** 2).sum(1); late = np.array([x >= '2026-12-13' for x in Z['time'][m]])
def line(nm, L, base=None):
    e = (rest(rank - L @ R4) ** 2).sum(1); r = e.sum() / V0.sum(); j = np.array([(e.sum() - e[half == k].sum()) / (V0.sum() - V0[half == k].sum()) for k in range(200)]); s = np.sqrt(199 / 200 * ((j - j.mean()) ** 2).sum()); t = '%-26s 剩下 %.2f%% ± %.2f，相当于场数 %.3f 倍；12-02 到 12-12 %.2f%%，12-13 以后 %.2f%%' % (nm, 100 * r, 196 * s, 1 / r, 100 * e[~late].sum() / V0[~late].sum(), 100 * e[late].sum() / V0[late].sum())
    if base is not None: d = np.array([(e.sum() - e[half == k].sum() - base.sum() + base[half == k].sum()) / (V0.sum() - V0[half == k].sum()) for k in range(200)]); t += '；和天凤那套相差 %+.2f ± %.2f 个百分点' % (100 * (e.sum() - base.sum()) / V0.sum(), 196 * np.sqrt(199 / 200 * ((d - d.mean()) ** 2).sum()))
    print(t); return e


L5, B1 = Z['L5'][m].astype(float), Z['B1'][m].astype(float); e5 = line('天凤真人练的', L5); e1 = line('机器人练的', B1, e5); line('两套取平均', (L5 + B1) / 2, e5); print('只看摸牌那一部分：'); line('  天凤真人练的', Z['L5d'][m].astype(float)); line('  机器人练的', Z['B1d'][m].astype(float))
for nm, L in (('天凤真人练的', L5), ('机器人练的', B1)):
    x = L @ R4; s = np.array([x[b == i].mean() / (x[b == i].std() / np.sqrt(ct[i])) for i in range(len(u)) if ct[i] >= 1000]); print('%s：给每个账号扣的运气，平均 ÷ 误差 的标准差 %.2f（不偏向谁时应当接近 1），超过 1.96 的占 %.1f%%，最大 %.1f' % (nm, s.std(), 100 * (np.abs(s) > 1.96).mean(), np.abs(s).max()))
g = np.corrcoef((L5 @ R4).ravel(), (B1 @ R4).ravel())[0, 1]; print('两套网络对同一场算出来的运气，相关 %.3f' % g)
