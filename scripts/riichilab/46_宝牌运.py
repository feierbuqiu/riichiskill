"""一把和估值网络完全无关的“运气标尺”：每个账号每一场多摸到几张宝牌（宝牌和赤五）。
起手：手里的宝牌数减去按概率应有的数；摸牌：每摸一张，是宝牌记 1，再减去当时牌山里宝牌所占的比例。牌是随机的，所以这个数平均为 0，和谁强谁弱没有关系。
用它来检验量实力的办法：同一个账号，宝牌运好的一半对局和差的一半，实力当然一样；量出来要是不一样，那差出来的就是运气。
用法：run.sh 46_宝牌运.py　写 $RL_W/宝牌运_30天.npz"""
import glob, gzip, json, os, re, time, zipfile
import numpy as np
from multiprocessing import Pool
from numba import njit
KIND = {f'{r}{s}': i * 9 + r - 1 for i, s in enumerate('mps') for r in range(1, 10)} | {f'5{s}r': 34 + i for i, s in enumerate('mps')} | {c: 27 + i for i, c in enumerate('ESWNPFC')}; KB = {k.encode(): v for k, v in KIND.items()}


@njit
def kernel(hands, mark, lo, ev, out):
    """ev (n, 3)：类型 1 摸牌、2 翻新宝牌指示牌；谁；牌。out (4, 4)：起手多几张、摸牌多几张、起手局数、摸牌次数"""
    def nxt(m):
        if m >= 34: m = (m - 34) * 9 + 4
        return m // 9 * 9 + (m % 9 + 1) % 9 if m < 27 else 27 + (m - 26) % 4 if m < 31 else 31 + (m - 30) % 3
    for k in range(len(hands)):
        w = np.full(37, 4); w[4] = w[13] = w[22] = 3; w[34:] = 1; w[mark[k]] -= 1; dora = np.zeros(34, np.int64); dora[nxt(mark[k])] = 1; good = lambda t: 1 if t >= 34 or dora[t] else 0
        g0 = 0
        for t in range(37): g0 += w[t] * (1 if t >= 34 or dora[t] else 0)
        n = 135
        for s in range(4):
            c = 0
            for t in hands[k, s]: c += 1 if t >= 34 or dora[t] else 0
            out[s, 0] += c - 13 * g0 / n; out[s, 2] += 1
        for s in range(4):
            for t in hands[k, s]: w[t] -= 1
        n = 135 - 52
        for i in range(lo[k], lo[k + 1]):
            ty, s, t = ev[i]
            if ty == 2: w[t] -= 1; n -= 1; dora[nxt(t)] = 1; continue
            g = 0
            for x in range(37): g += w[x] * (1 if x >= 34 or dora[x] else 0)
            out[s, 1] += (1 if t >= 34 or dora[t] else 0) - g / n; out[s, 3] += 1; w[t] -= 1; n -= 1


def one(a):
    path, part, K = a; z = zipfile.ZipFile(path); G = [g for g in json.loads(z.read('games.json'))['games'] if g['player_count'] == 4][part::K]; R = []
    for g in G:
        P = sorted(g['players'], key=lambda p: p['seat'])
        if any(p['is_disconnected'] or p['is_penalized'] or p['bot_id'] is None for p in P): continue
        hd, mk, lo, ev = [], [], [0], []; on = False
        for l in gzip.decompress(z.read('logs/%s.jsonl.gz' % g['game_uuid'])).split(b'\n'):
            if l.endswith(b'"tsumo"}'): ev.append((1, l[9] - 48, KB[l[18:l.index(b'"', 18)]]))
            elif l.endswith(b'start_kyoku"}'):
                if on: lo.append(len(ev))
                s = json.loads(l); hd.append([[KIND[x] for x in h] for h in s['tehais']]); mk.append(KIND[s['dora_marker']]); on = True
            elif l.endswith(b'"dora"}'): ev.append((2, 0, KIND[json.loads(l)['dora_marker']]))
        lo.append(len(ev)); out = np.zeros((4, 4)); kernel(np.array(hd, np.int64), np.array(mk, np.int64), np.array(lo, np.int64), np.array(ev, np.int64).reshape(-1, 3), out); R.append((g['played_at'], [p['bot_id'] for p in P], [p['rank'] for p in P], out))
    return R


if __name__ == '__main__':
    t0 = time.time(); D = os.environ['D']; F = sorted(glob.glob(D + '/牌谱/2026-12-*.zip')) + [f'{D}/牌谱_更早/2026-12-{d:02d}.zip' for d in range(2, 13)]; J = [(f, k, K) for f in F for K in [max(1, os.path.getsize(f) // 15_000_000)] for k in range(K)]
    with Pool(9) as p: R = [r for x in p.imap_unordered(one, J) for r in x]
    R.sort(key=lambda r: r[0]); O = np.array([r[3] for r in R]); np.savez(os.environ['RL_W'] + '/宝牌运_30天.npz', time=np.array([r[0] for r in R]), bot=np.array([r[1] for r in R]), rank=np.array([r[2] for r in R]), deal=O[:, :, 0], draw=O[:, :, 1]); rk = np.array([r[2] for r in R]).ravel(); print('半庄', len(R), round(time.time() - t0), '秒；起手多几张 平均 %.4f 标准差 %.2f；摸牌多几张 平均 %.4f 标准差 %.2f' % (O[:, :, 0].mean(), O[:, :, 0].std(), O[:, :, 1].mean(), O[:, :, 1].std()), '；和名次的相关 起手 %.3f 摸牌 %.3f' % (np.corrcoef(O[:, :, 0].ravel(), rk)[0, 1], np.corrcoef(O[:, :, 1].ravel(), rk)[0, 1]))
