"""每个机器人的打法哪天变过。逐天指纹上做分段：在一段日子里找一个切点，让前后两边的打法差得最多；超出 Z 个标准差就切开，两边再各自接着找。切完以后，把测不出差别的段认成同一套权重（包括换回旧版的）。
写 $D/打法分段.json。用法：run.sh 29_查哪天变过.py [Z]"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 指纹 as Z
ZC = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0; MINN = 1200; bot, day, C, z = Z.load(); KINDS = ('第一巡', '二三巡')
T1 = np.sort(np.unique(day))


def cut(c, d, a, b, out):
    """在 [a, b) 天里找切点"""
    n = c[a:b, :288].sum(1).cumsum(); S = c[a:b].cumsum(0); best = (0, None)
    for s in range(1, b - a):
        if n[s - 1] < MINN or n[-1] - n[s - 1] < MINN: continue
        q = Z.score(S[s - 1], S[-1] - S[s - 1], KINDS)
        if q[1] > best[0]: best = (q[1], s, q[0])
    if best[0] >= ZC: m = a + best[1]; cut(c, d, a, m, out); out.append((m, round(best[0], 1), round(best[2], 2))); cut(c, d, m, b, out)


def one(b):
    i = np.nonzero(bot == b)[0]; i = i[np.argsort(day[i])]; c, d = C[i], day[i]; out = []
    if c[:, :288].sum() < 2 * MINN: return int(b), None
    cut(c, d, 0, len(i), out); e = [0] + sorted(x[0] for x in out) + [len(i)]; seg = [dict(起=str(d[p]), 止=str(d[q - 1]), 天数=int(q - p), 第一巡=int(c[p:q, :288].sum()), c=c[p:q].sum(0)) for p, q in zip(e, e[1:])]; how = {x[0]: x for x in out}
    for k, p in enumerate(e[1:-1], 1): seg[k]['和前一段差'] = how[p][1:]
    ver = []                                                                                                    # 把测不出差别的段认成同一套
    for s in seg:
        for v in ver:
            if Z.score(v['c'], s['c'], KINDS)[1] < 4: v['c'] = v['c'] + s['c']; s['版'] = v['号']; break
        else: ver.append(dict(号=len(ver) + 1, c=s['c'].copy())); s['版'] = len(ver)
    for s in seg: s.pop('c')
    return int(b), seg


if __name__ == '__main__':
    B = [int(b) for b in np.unique(bot) if b > 0]
    with Pool(13) as p: R = dict(p.map(one, B, chunksize=4))
    json.dump(dict(标准差门槛=ZC, 分段={str(k): v for k, v in R.items() if v}), open(os.environ['D'] + '/打法分段.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); ok = {k: v for k, v in R.items() if v}; print('机器人', len(B), '够数的', len(ok), '从没测出变化的', sum(len(v) == 1 for v in ok.values()), '变过一次', sum(len(v) == 2 for v in ok.values()), '两到四次', sum(3 <= len(v) <= 5 for v in ok.values()), '五次以上', sum(len(v) > 5 for v in ok.values()))
    for b in (1, 2, 4, 3, 203, 391, 408, 407, 350, 339, 299, 435, 351, 358, 894, 780, 552, 245, 833, 357, 842, 551, 172, 877, 762, 78, 765, 770): v = ok.get(b); print(b, '｜'.join('%s→%s 第%d版 %d 场%s' % (s['起'][5:], s['止'][5:], s['版'], s['第一巡'] // 9, '（差 %.0fσ T %.1f）' % s['和前一段差'] if '和前一段差' in s else '') for s in v) if v else '场数不够')
