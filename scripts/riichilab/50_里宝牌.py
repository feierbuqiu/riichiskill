"""补上第五类运气：里宝牌。立直和牌以后才翻里宝牌，中几张全凭运气，RiichiSkill 原来就扣这一项，搬到机器人牌谱上时漏了。这一项不用网络猜，能把每一种可能的指示牌都列出来精确算。
第一步　从官方牌谱重算每一次和牌的番数、符数，用真实点数变动逐条核对；　第二步　交给 RiichiSkill 原来的程序（luck/ura.py）列举。
用法：run.sh 50_里宝牌.py <标签年> [G3]　　12 月 13 日以后（2021–2024）；　run_training.sh 50_里宝牌.py <标签年>　12 月 2–12 日（2020–2022）。写 $HOME/riichiskill/runs/luck_baseline/ura/<标签年>.npz"""
import glob, gzip, json, os, sys, time, zipfile
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ['RS'] + '/src')
from 番符 import GREEN, YAO, base_of, score
KIND = {f'{r}{s}': i * 9 + r - 1 for i, s in enumerate('mps') for r in range(1, 10)} | {f'5{s}r': 34 + i for i, s in enumerate('mps')} | {c: 27 + i for i, c in enumerate('ESWNPFC')}; KB = {k.encode(): v for k, v in KIND.items()}; FIVE = (4, 13, 22); to34 = lambda t: FIVE[t - 34] if t >= 34 else t
def nxt(t): t = to34(t); return t // 9 * 9 + (t % 9 + 1) % 9 if t < 27 else 27 + (t - 26) % 4 if t < 31 else 31 + (t - 30) % 3
up = lambda x: -(-x // 100) * 100; COD = {0: lambda t: ((t // 9 * 7 + t % 9) * 3) << 10 | 4, 1: lambda t: (t * 3) << 9 | 8, 2: lambda t: (t * 4) << 8, 3: lambda t: (t * 4) << 8}


def game(b):
    """一个半庄。逐局跟踪手牌，和牌时算番符并和真实点数核对。返回 rows（和牌明细）和 (核对次数, 不符次数)"""
    rows, n, bad, kyo = [], 0, 0, -1
    for l in b.split(b'\n'):
        if l.endswith(b'"tsumo"}'):
            a = l[9] - 48; p = KB[l[18:l.index(b'"', 18)]]; H[a].append(p); draws += 1; rin = kan; kan = False; src = (a, p)
            if kk: ipp = [False] * 4; kk = False
        elif l.endswith(b'"dahai"}'):
            a = l[9] - 48; p = KB[l[18:l.index(b'"', 18)]]; H[a].remove(p); src = (a, p); rin = False; ipp[a] = False; turn[a] += 1
            if dec == a: ipp[a] = True
        elif l.endswith(b'start_kyoku"}'):
            e = json.loads(l); kyo += 1; H = [[KIND[x] for x in h] for h in e['tehais']]; M = [[] for _ in range(4)]; marks = [KIND[e['dora_marker']]]; oya, hon, stk, rw = e['oya'], e['honba'], e['kyotaku'], 27 + 'ESW'.index(e['bakaze']); rch = [0] * 4; ipp = [False] * 4; turn = [0] * 4; call = rin = kan = kk = False; dec = -1; draws = 0; seq = 0; stk0 = stk
        elif l.endswith(b'"reach"}'): dec = l[9] - 48; dbl = turn[dec] == 0 and not call
        elif l.endswith(b'"reach_accepted"}'): rch[dec] = 2 if dbl else 1; stk += 1; dec = -1
        elif l.endswith(b'"dora"}'): marks.append(KIND[json.loads(l)['dora_marker']])
        elif b'"type":"hora"' in l:
            e = json.loads(l); w, x = e['actor'], e['target']; ts = w == x; h = H[w] if ts else H[w] + [src[1]]; c = np.zeros(34, np.int64)
            for t in h: c[to34(t)] += 1
            mk = np.array([m[0] for m in M[w]] + [0], np.int64); mt = np.array([m[1] for m in M[w]] + [0], np.int64); al = [t for t in h] + [t for m in M[w] for t in m[2]]; ura = [KIND[y] for y in e['ura_markers']] if rch[w] else []
            dn = sum(t >= 34 for t in al) + sum(to34(t) == nxt(q) for q in marks for t in al); un = sum(to34(t) == nxt(q) for q in ura for t in al); ex = rch[w] + (rch[w] and ipp[w]) + (1 if ts and rin else 0) + (1 if not ts and kk else 0) + (1 if draws == 70 and not (ts and rin) and not kk else 0)
            han, fu, yk = score(c, len(M[w]), mk, mt, to34(h[-1]), ts, 27 + (w - oya) % 4, rw, int(ex), dn + un, ts and turn[w] == 0 and not call, YAO, GREEN); n += 1; d = e['deltas']; B = base_of(han + dn + un, fu) if han else 0; first = seq == 0; hb, st = (hon, stk) if first else (0, 0); want = [0] * 4
            if ts:
                for s in range(4):
                    if s != w: q = up(B * (2 if oya in (s, w) else 1)) + 100 * hb; want[s] -= q; want[w] += q
            else: q = up(B * (6 if w == oya else 4)) + 300 * hb; want[x] -= q; want[w] += q
            want[w] += 1000 * st
            if not yk and want != d: bad += 1; BAD.append((kyo, w, x, han, fu, dn, un, ex, want, d, sorted(al))) if len(BAD) < 30 else None
            rows.append((kyo, seq, oya, w, None if ts else x, ts, None, hon, stk, int(fu), int(han + dn + un), un, [40] if yk else [], rch[w] > 0, marks[:], h, [COD[m[0]](m[1]) for m in M[w]], *d)); seq += 1
        elif l[:9] == b'{"actor":' and b'"consumed"' in l:
            e = json.loads(l); a, ty, cs = e['actor'], e['type'], [KIND[y] for y in e['consumed']]; call = True
            if ty == 'kakan': p = KIND[e['pai']]; H[a].remove(p); m = next(m for m in M[a] if m[0] == 1 and m[1] == to34(p)); m[0] = 2; m[2].append(p); src = (a, p); kan = kk = True; rin = False; continue
            for y in cs: H[a].remove(y)
            if ty == 'ankan': M[a].append([3, to34(cs[0]), cs]); kan = True
            else: al = cs + [KIND[e['pai']]]; M[a].append([{'chi': 0, 'pon': 1, 'daiminkan': 2}[ty], min(map(to34, al)), al]); kan = ty == 'daiminkan'
            ipp = [False] * 4; rin = False
    return rows, n, bad


BAD = []; COL = ['kyoku', 'seq', 'dealer', 'winner', 'loser', 'is_tsumo', 'pao', 'honba', 'sticks', 'fu', 'han', 'han_ura', 'yakuman_ids', 'riichi', 'dora_ind_t37', 'hand_t37', 'meld_codes', 'delta0', 'delta1', 'delta2', 'delta3']
def one(a):
    path, part, K, gid, clean = a; z = zipfile.ZipFile(path); G = [g for g in json.loads(z.read('games.json'))['games'] if g['player_count'] == 4 and not (clean and any(p['is_disconnected'] or p['is_penalized'] or p['bot_id'] is None for p in g['players']))]; R, N, X = [], 0, 0; BAD.clear(); assert len(G) == len(gid)
    for i in range(part, len(G), K): r, n, b = game(gzip.decompress(z.read('logs/%s.jsonl.gz' % G[i]['game_uuid']))); R += [(gid[i], *x) for x in r]; N += n; X += b
    return pa.table({k: pa.array([x[j] for x in R], ty) for j, (k, ty) in enumerate(zip(['game_id'] + COL, [pa.string()] + [pa.int64()] * 5 + [pa.bool_()] + [pa.int64()] * 6 + [pa.list_(pa.int64())] + [pa.bool_()] + [pa.list_(pa.int64())] * 3 + [pa.int64()] * 4))}), N, X, list(BAD)


if __name__ == '__main__':
    t0 = time.time(); Y = int(sys.argv[1]); gn = 'G3'; D, HM, W = os.environ['D'], os.environ['HOME'], os.environ['RL_W']; train = HM.endswith('/train'); np_ = int(os.environ.get('PROCS', 8))
    if train: F = json.load(open(HM + '/plan.json'))[str(Y)]; g = pq.read_table(f'{HM}/名次_{Y}.parquet', columns=['game_id'])['game_id'].to_pylist()
    else: F = [glob.glob(f'{D}/牌谱/2026-12-{d:02d}.*.zip')[0] for d in {2021: range(13, 18), 2022: range(18, 23), 2023: range(23, 28), 2024: range(28, 32)}[Y]]; g = pq.read_table(f'{W}/对局_{Y}.parquet', columns=['game_id'])['game_id'].to_pylist()
    cnt = [sum(x['player_count'] == 4 and not (train and any(p['is_disconnected'] or p['is_penalized'] or p['bot_id'] is None for p in x['players'])) for x in json.loads(zipfile.ZipFile(f).read('games.json'))['games']) for f in F]; off = np.r_[0, np.cumsum(cnt)]; assert off[-1] == len(g), (off[-1], len(g)); J = [(f, k, K, g[off[i]:off[i + 1]], train) for i, f in enumerate(F) for K in [4] for k in range(K)]
    with Pool(np_) as p: R = p.map(one, J, chunksize=1)
    T = pa.concat_tables([r[0] for r in R]); N, X = sum(r[1] for r in R), sum(r[2] for r in R); d = HM + '/riichiskill/catalog/hora'; os.makedirs(d, exist_ok=True); pq.write_table(T, f'{d}/{Y}.parquet'); print(Y, '和牌', N, '点数和真实牌谱不符', X, '其中役满', sum(len(x) > 0 for x in T['yakuman_ids'].to_pylist()), round(time.time() - t0), '秒', flush=True); [print('   ', b) for r in R for b in r[3][:1]][:6]
    if '--只核对' in sys.argv: sys.exit()
    from riichiskill.value import grp
    man = '--真人名次网络' in sys.argv; grp._LOADED[('G3', str(None))] = grp.load_grp('G3', root=os.environ['RS'] + '/results/grp/models' if man else W + '/train/riichiskill/runs/grp', cache=False); print('名次网络：', '天凤真人练的（只用来核对 11 月那几天，那时的牌局机器人网络练过）' if man else '机器人牌谱练的')                      # 两段日子都用机器人自己的名次网络，不用天凤的
    from riichiskill.luck import ura as U
    from riichiskill.luck.prep import YearData
    yd = YearData(Y, need_feats=False); r = U.ura_year(yd, np.ones(yd.n_games, bool), gn, procs=np_, device='cpu'); print(Y, r['stats'], round(time.time() - t0), '秒', flush=True); o = HM + '/riichiskill/runs/luck_baseline/ura'; os.makedirs(o, exist_ok=True); np.savez(f'{o}/{Y}.npz', rows=r['rows'], L=r['L']); L = r['L'] @ np.arange(1, 5); print('   修正量：条数 %d，平均 %.5f ± %.5f，标准差 %.4f' % (len(L), L[:, 0].mean(), 1.96 * L[:, 0].std() / len(L) ** .5, L.std()))
