"""后半局的动作：每个机器人每天一行计数。摸切还是手切（按巡目、有没有副露；自己立直以后不算）、一局里什么时候立直、鸣牌几次、这一局怎么收场。
这些会受对手影响，所以门槛要用从来没变过的机器人来定。掉线、受罚的半庄不算。
用法：run.sh 31_后半局指纹.py　写 $RL_W/后半局.npz"""
import glob, gzip, json, os, time, zipfile
import numpy as np
from multiprocessing import Pool
NL = 16 + 5 + 4 + 4; BT = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2] + [3] * 20; BR = [0] * 6 + [1] * 3 + [2] * 3 + [3] * 25                 # 巡目 → 第几段


def one(a):
    path, part, K = a; z = zipfile.ZipFile(path); G = [g for g in json.loads(z.read('games.json'))['games'] if g['player_count'] == 4][part::K]; acc = {}; day = os.path.basename(path)[:10]
    for g in G:
        P = sorted(g['players'], key=lambda p: p['seat']); ids = [p['bot_id'] for p in P]
        if None in ids or any(p['is_disconnected'] or p['is_penalized'] for p in P): continue
        o = [[0] * NL for _ in range(4)]; nd = [0] * 4; op = [0] * 4; ri = [-1] * 4; on = False
        for l in gzip.decompress(z.read('logs/%s.jsonl.gz' % g['game_uuid'])).split(b'\n'):
            t = l[-7:-2]
            if t == b'tsumo': continue
            if t == b'dahai':
                s = l[9] - 48; n = nd[s] = nd[s] + 1
                if ri[s] < 0 and n > 1: o[s][(BT[n] * 2 + (op[s] > 0)) * 2 + (b'"tsumogiri":true' in l)] += 1
            elif t[2:] == b'pon' or t[2:] == b'chi': op[l[9] - 48] += 1
            elif t == b'reach': s = l[9] - 48; ri[s] = nd[s] + 1
            elif t == b'inkan': op[l[9] - 48] += 1                                              # 大明杠
            elif t == b'kyoku' and on:
                for s in range(4): o[s][16 + (4 if ri[s] < 0 else BR[ri[s]])] += 1; o[s][21 + min(op[s], 3)] += 1; o[s][28] += 1
                nd = [0] * 4; op = [0] * 4; ri = [-1] * 4; on = False
            elif l.endswith(b'start_kyoku"}'): on = True
            elif b'"type":"hora"' in l:
                e = json.loads(l); s, q = e['actor'], e['target']
                if s == q: o[s][26] += 1
                else: o[s][25] += 1; o[q][27] += 1
        for s in range(4): v = np.array(o[s], np.int64); acc[ids[s]] = acc[ids[s]] + v if ids[s] in acc else v
    return day, acc


if __name__ == '__main__':
    t0 = time.time(); D = os.environ['D']; F = sorted(glob.glob(D + '/牌谱/2026-*.zip') + glob.glob(D + '/牌谱_更早/2026-*.zip'), key=lambda f: -os.path.getsize(f)); J = [(f, k, K) for f in F for K in [max(1, os.path.getsize(f) // 12_000_000)] for k in range(K)]; A = {}
    with Pool(13) as p:
        for d, acc in p.imap_unordered(one, J):
            for b, v in acc.items(): A[b, d] = A[b, d] + v if (b, d) in A else v
    K = sorted(A); C = np.array([A[k] for k in K]); np.savez_compressed(os.environ['RL_W'] + '/后半局.npz', bot=np.array([k[0] for k in K]), day=np.array([k[1] for k in K]), C=C); t = C.sum(0); print('行', len(K), '用时', round(time.time() - t0), '秒；摸切率（各巡段 门清/副露）', (t[1:16:2] / (t[0:16:2] + t[1:16:2])).round(3), '立直率 %.3f' % (1 - t[20] / t[16:21].sum()), '副露率 %.3f' % (1 - t[21] / t[21:25].sum()), '荣和 %.3f 自摸 %.3f 放铳 %.3f' % tuple(t[25:28] / t[28]))
