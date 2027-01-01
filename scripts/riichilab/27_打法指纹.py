"""打法指纹：每个机器人每天一行计数，用来查它的打法哪天变过。只看公开牌谱里的动作。
只取不受对手强弱影响的部分：每一局前三巡打出的牌（在有人吃碰杠、立直之前），以及前五巡里有机会碰、吃时碰没碰、吃没吃。
牌是随机发的，同一套权重不管哪天打、和谁打，这些比例都应该不变。
格子：第一巡 = 手里有没有单张客风 × 有没有单张役牌 × 有没有孤立的 1、9 × 有没有孤立的 2、8（16 种手牌情况）× 打出的牌属于 18 类里的哪一类；第二、三巡 = 前两项（4 种）× 18 类；
      碰：役牌对子、客风对子、1/9 对子、2～8 对子，吃：含 1/9 的、其他的，各记“做了”和“没做”。
用法：run.sh 27_打法指纹.py　读 牌谱/ 和 牌谱_更早/，写 $RL_W/指纹.npz（只留在本机）"""
import glob, gzip, json, os, sys, time, zipfile
import numpy as np
from multiprocessing import Pool
from numba import njit
KIND = {f'{r}{s}': i * 9 + r - 1 for i, s in enumerate('mps') for r in range(1, 10)} | {f'5{s}r': 34 + i for i, s in enumerate('mps')} | {c: 27 + i for i, c in enumerate('ESWNPFC')}; KB = {k.encode(): v for k, v in KIND.items()}; WIND = {'E': 27, 'S': 28, 'W': 29, 'N': 30}; NC = 288 + 144 + 12


@njit
def kernel(hands, meta, lo, ev, out):
    """hands (局, 4, 13) 牌号（34–36 是赤五）；meta (局, 3) 庄家、场风、宝牌；ev (n, 3) 类型 1 摸 2 打 3 碰 4 吃 5 其他停；动作人；牌；out (4, 格子)"""
    for k in range(len(hands)):
        H = np.zeros((4, 34), np.int64); R = np.zeros((4, 3), np.int64); oya, bak, dora = meta[k]
        for s in range(4):
            for t in hands[k, s]:
                if t >= 34: R[s, t - 34] += 1; t = (t - 34) * 9 + 4
                H[s, t] += 1
        nd = np.zeros(4, np.int64); called = False; opened = np.zeros(4, np.bool_)
        for i in range(lo[k], lo[k + 1]):
            ty, a, t = ev[i]
            if ty == 5: break
            red = t >= 34
            if red: t = (t - 34) * 9 + 4
            if ty == 1:
                H[a, t] += 1
                if red: R[a, t // 9] += 1
                continue
            if ty == 6:                                                            # 鸣牌用掉的牌
                H[a, t] -= 1; called = True; opened[a] = True
                continue
            if ty != 2: continue
            own = 27 + (a - oya) % 4; h = H[a]
            if nd[a] < 3 and not called:
                guest = val = e19 = e28 = False
                for z in range(27, 34):
                    if h[z] == 1:
                        if z == own or z == bak or z >= 31: val = True
                        else: guest = True
                for z in range(27):
                    if h[z] == 1:
                        r = z % 9; iso = not ((r >= 1 and h[z - 1]) or (r >= 2 and h[z - 2]) or (r <= 7 and h[z + 1]) or (r <= 6 and h[z + 2]))
                        if iso and (r == 0 or r == 8): e19 = True
                        if iso and (r == 1 or r == 7): e28 = True
                if red or t == dora: c = 17
                elif t >= 27:
                    if h[t] >= 2: c = 7
                    elif t >= 31: c = 6
                    elif t == own and t == bak: c = 5
                    elif t == own: c = 3
                    elif t == bak: c = 4
                    else: c = (t - own) % 4 - 1                                     # 下家、对家、上家的风
                elif h[t] >= 2: c = 16
                else:
                    r = t % 9; iso = not ((r >= 1 and h[t - 1]) or (r >= 2 and h[t - 2]) or (r <= 7 and h[t + 1]) or (r <= 6 and h[t + 2])); g = 0 if r in (0, 8) else 1 if r in (1, 7) else 2 if r in (2, 6) else 3; c = 8 + g + (0 if iso else 4)
                if nd[a] == 0: out[a, (guest + 2 * val + 4 * e19 + 8 * e28) * 18 + c] += 1
                else: out[a, 288 + ((nd[a] - 1) * 4 + guest + 2 * val) * 18 + c] += 1
            H[a, t] -= 1
            if red: R[a, t // 9] -= 1
            nd[a] += 1
            nx, na = (ev[i + 1, 0], ev[i + 1, 1]) if i + 1 < lo[k + 1] else (0, -1)
            for j in range(4):
                if j == a or opened[j]: continue
                if H[j, t] >= 2:
                    oj = 27 + (j - oya) % 4; c = 0 if t >= 31 or t == oj or t == bak else 1 if t >= 27 else 2 if t % 9 in (0, 8) else 3; out[j, 432 + 2 * c + (1 if nx == 3 and na == j else 0)] += 1
                if j == (a + 1) % 4 and t < 27 and not (nx == 3):
                    r = t % 9; can = (r >= 2 and H[j, t - 1] and H[j, t - 2]) or (1 <= r <= 7 and H[j, t - 1] and H[j, t + 1]) or (r <= 6 and H[j, t + 1] and H[j, t + 2])
                    if can: c = 4 if r in (0, 8) else 5; out[j, 432 + 2 * c + (1 if nx == 4 and na == j else 0)] += 1


def one(a):
    path, part, K = a; z = zipfile.ZipFile(path); G = [g for g in json.loads(z.read('games.json'))['games'] if g['player_count'] == 4][part::K]; acc, rows = {}, []; day = os.path.basename(path)[:10]
    for g in G:
        P = sorted(g['players'], key=lambda p: p['seat']); ids = [p['bot_id'] for p in P]; flag = any(p['is_disconnected'] or p['is_penalized'] for p in P); rows.append((g['played_at'], *[-1 if b is None else b for b in ids], *[p['rank'] for p in P], flag))
        if None in ids: continue
        L = gzip.decompress(z.read('logs/%s.jsonl.gz' % g['game_uuid'])).split(b'\n'); hd, mt, lo, ev = [], [], [0], []; n = len(L)
        for i, l in enumerate(L):
            if not l.endswith(b'start_kyoku"}'): continue
            s = json.loads(l); m = KIND[s['dora_marker']]; m = (m - 34) * 9 + 4 if m >= 34 else m; dora = (m // 9 * 9 + (m % 9 + 1) % 9) if m < 27 else 27 + (m - 26) % 4 if m < 31 else 31 + (m - 30) % 3; hd.append([[KIND[x] for x in h] for h in s['tehais']]); mt.append((s['oya'], WIND[s['bakaze']], dora)); q = i + 1; d = 0
            while q < n and d < 20:
                l = L[q]; q += 1; t = l[-7:-2]
                if t == b'tsumo': ev.append((1, l[9] - 48, KB[l[18:l.index(b'"', 18)]]))
                elif t == b'dahai': ev.append((2, l[9] - 48, KB[l[18:l.index(b'"', 18)]])); d += 1
                elif t[2:] == b'pon' or t[2:] == b'chi': e = json.loads(l); ev.append((3 if t[2:] == b'pon' else 4, e['actor'], 0)); ev.extend((6, e['actor'], KIND[x]) for x in e['consumed'])
                else: ev.append((5, 0, 0)); break
            lo.append(len(ev))
        if not hd: continue
        out = np.zeros((4, NC), np.int32); kernel(np.array(hd, np.int64), np.array(mt, np.int64), np.array(lo, np.int64), np.array(ev, np.int64).reshape(-1, 3), out)
        for s in range(4): acc[ids[s]] = acc[ids[s]] + out[s] if ids[s] in acc else out[s].copy()
    return day, acc, rows


if __name__ == '__main__':
    t0 = time.time(); D = os.environ['D']; F = sorted(glob.glob(D + '/牌谱/2026-*.zip') + glob.glob(D + '/牌谱_更早/2026-*.zip'), key=lambda f: -os.path.getsize(f)); J = [(f, k, K) for f in F for K in [max(1, os.path.getsize(f) // 15_000_000)] for k in range(K)]; A, rows = {}, []
    with Pool(13) as p:
        for d, acc, r in p.imap_unordered(one, J):
            rows += r
            for b, v in acc.items(): A[b, d] = A[b, d] + v if (b, d) in A else v
    K = sorted(A); rows.sort(); W = os.environ['RL_W']; np.savez_compressed(W + '/指纹.npz', bot=np.array([k[0] for k in K]), day=np.array([k[1] for k in K]), C=np.array([A[k] for k in K], np.int32), time=np.array([r[0] for r in rows]), ids=np.array([r[1:5] for r in rows], np.int32), rank=np.array([r[5:9] for r in rows], np.int8), flag=np.array([r[9] for r in rows])); C = np.array([A[k] for k in K]); print('日包', len(F), '四麻', len(rows), '行（机器人 × 天）', len(K), '第一巡打牌', C[:, :288].sum(), '碰吃机会', C[:, 432:].sum(), '用时', round(time.time() - t0), '秒'); x = C.sum(0)[432:].reshape(6, 2); print('碰吃率 役牌/客风/幺九/中张/吃幺九/吃其他：', (x[:, 1] / x.sum(1)).round(3)); y = C[:, :288].sum(0).reshape(16, 18).sum(0); print('第一巡打出的牌（下客 对客 上客 自风 场风 连风 三元 字牌对 孤19 孤28 孤37 孤456 连19 连28 连37 连456 数牌对 宝牌）%：', (100 * y / y.sum()).round(1))
