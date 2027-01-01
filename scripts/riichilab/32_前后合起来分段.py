"""前三巡指纹（27 号）加后半局动作（31 号）合起来，重查每个机器人哪天变过。
前三巡：不受对手影响，按随机误差判断，超出 6 个标准差算变了。
后半局（摸切比例、立直时机、鸣牌次数，和不和得到牌、放不放铳）：会受对手影响，所以看变化有多大，不看显不显著：W = 卡方减去自由度、再除以局数。门槛取“从没变过的长跑机器人”自己出现过的最大 W 的两倍，并且至少超出 8 个标准差。
用法：run.sh 32_前后合起来分段.py <起始日期> <输出 json>"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 指纹 as Z
D0 = sys.argv[1]; z = np.load(os.environ['RL_W'] + '/指纹.npz'); y = np.load(os.environ['RL_W'] + '/后半局.npz'); pos = {(int(b), str(d)): i for i, (b, d) in enumerate(zip(y['bot'], y['day']))}; bot, day, E = z['bot'], z['day'], z['C'].astype(float); L = np.zeros((len(bot), y['C'].shape[1])); K2 = ('第一巡', '二三巡'); MINN = 1200
for i, (b, d) in enumerate(zip(bot, day)):
    j = pos.get((int(b), str(d)))
    if j is not None: L[i] = y['C'][j]
LG = [(2 * k, 2 * k + 2) for k in range(8)] + [(16, 21), (21, 25)]; WMAX = [None]


def late(a, b):
    """返回 W（效应大小）、超出几个标准差"""
    x2 = df = 0
    for lo, hi in LG:
        p, q = a[lo:hi], b[lo:hi]; s, t = p.sum(), q.sum(); r = p + q; m = r > 0
        if min(s, t) < 50 or m.sum() < 2: continue
        ea, eb = r[m] * s / (s + t), r[m] * t / (s + t); x2 += ((p[m] - ea) ** 2 / ea + (q[m] - eb) ** 2 / eb).sum(); df += m.sum() - 1
    n = 1 / (1 / max(a[28], 1) + 1 / max(b[28], 1))
    for g in ((25, 26), (27,)):                                                        # 和牌（荣和加自摸）、放铳：占局数的比例
        if min(a[28], b[28]) < 300: continue
        p, q = a[list(g)].sum(), b[list(g)].sum(); m = (p + q) / (a[28] + b[28]); m = min(max(m, 1e-6), 1 - 1e-6); x2 += (p / a[28] - q / b[28]) ** 2 * n / (m * (1 - m)); df += 1
    return ((x2 - df) / n, (x2 - df) / (2 * df) ** .5) if df else (0, 0)


def differ(ea, la, eb, lb):
    q = Z.score(ea, eb, K2)[1]; w, s = late(la, lb); return max(q / 6, min(w / (2 * W0), s / 8)), q, w


def cut(e, l, a, b, out):
    n = e[a:b, :288].sum(1).cumsum(); S, R = e[a:b].cumsum(0), l[a:b].cumsum(0); best = (0, None)
    for s in range(1, b - a):
        if n[s - 1] < MINN or n[-1] - n[s - 1] < MINN: continue
        q = differ(S[s - 1], R[s - 1], S[-1] - S[s - 1], R[-1] - R[s - 1])
        if q[0] > best[0]: best = (q[0], s, q[1], q[2])
    if best[0] >= 1: m = a + best[1]; cut(e, l, a, m, out); out.append((m, round(float(best[2]), 1), round(float(best[3]), 4))); cut(e, l, m, b, out)


def one(b):
    i = np.nonzero((bot == b) & (day >= D0))[0]; i = i[np.argsort(day[i])]; e, l, d = E[i], L[i], day[i]; out = []
    if e[:, :288].sum() < 2 * MINN: return int(b), None
    cut(e, l, 0, len(i), out); g = [0] + sorted(x[0] for x in out) + [len(i)]; how = {x[0]: x for x in out}; seg, ver = [], []
    for k, (p, q) in enumerate(zip(g, g[1:])):
        s = dict(起=str(d[p]), 止=str(d[q - 1]), 第一巡=int(e[p:q, :288].sum())); A, B_ = e[p:q].sum(0), l[p:q].sum(0)
        if k: s['和前一段差'] = how[p][1:]
        for v in ver:
            if differ(v['e'], v['l'], A, B_)[0] < .7: v['e'] = v['e'] + A; v['l'] = v['l'] + B_; s['版'] = v['号']; break
        else: ver.append(dict(号=len(ver) + 1, e=A, l=B_)); s['版'] = len(ver)
        seg.append(s)
    return int(b), seg


STABLE = [(4, '2026-04-01', '2026-12-31'), (391, '2026-09-24', '2026-12-31'), (339, '2026-09-20', '2026-12-31'), (203, '2026-09-10', '2026-12-31'), (1, '2026-11-06', '2026-12-31'), (2, '2026-11-06', '2026-12-31'), (350, '2026-09-06', '2026-12-03')]; ws = []
for b, a, c in STABLE:
    i = np.nonzero((bot == b) & (day >= a) & (day <= c))[0]; i = i[np.argsort(day[i])]
    for s in range(7, len(i) - 7, 3): w, sd = late(L[i[:s]].sum(0), L[i[s:]].sum(0)); ws.append((w, b, str(day[i[s]]), sd))
ws.sort(reverse=True); W0 = ws[0][0]


if __name__ == '__main__':
    print('没变过的长跑机器人，后半局的 W 最大的几次：', [(b, d, round(w, 4), round(s, 1)) for w, b, d, s in ws[:6]], '→ 门槛', round(2 * W0, 4)); B = [int(b) for b in np.unique(bot) if b > 0]
    with Pool(13) as p: R = dict(p.map(one, B, chunksize=4))
    ok = {k: v for k, v in R.items() if v}; json.dump(dict(起始=D0, 分段={str(k): v for k, v in ok.items()}), open(sys.argv[2], 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(D0, '起：够数的', len(ok), '没测出变化', sum(len(v) == 1 for v in ok.values()), '变过', sum(len(v) > 1 for v in ok.values()), '；分段总数', sum(len(v) for v in ok.values()))
    for b in (526, 388, 594, 323, 160, 9, 78, 4, 391, 339, 203, 1, 2, 3, 894, 780, 552, 245, 551, 833, 842, 172, 357, 877, 762, 358): v = ok.get(b); print(b, '｜'.join('%s→%s 第%d版 %d 场%s' % (s['起'][5:], s['止'][5:], s['版'], s['第一巡'] // 10, '（前 %.0fσ 后 %.3f）' % tuple(s['和前一段差']) if '和前一段差' in s else '') for s in v) if v else '场数不够')
