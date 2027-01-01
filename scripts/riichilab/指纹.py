"""打法指纹的比较：两段时间的计数是不是同一套权重打出来的。"""
import os
import numpy as np
G = [(18 * c, 18 * c + 18, '第一巡') for c in range(16)] + [(288 + 18 * c, 306 + 18 * c, '二三巡') for c in range(8)] + [(432 + 2 * c, 434 + 2 * c, '碰吃') for c in range(6)]


def load(): z = np.load(os.environ['RL_W'] + '/指纹.npz'); return z['bot'], z['day'], z['C'].astype(float), z


def test(a, b, kind=None):
    """a、b 两段的计数。每种手牌情况下，比较打出各类牌的比例；期望不到 5 次的类并在一起。返回 卡方、自由度、差得最多的几格"""
    x2 = df = 0; top = []
    for lo, hi, k in G:
        if kind and k not in kind: continue
        p, q = a[lo:hi], b[lo:hi]; s, t = p.sum(), q.sum()
        if min(s, t) < 20: continue
        e = (p + q) * min(s, t) / (s + t); big = e >= 5
        if (~big).any(): p, q = np.append(p[big], p[~big].sum()), np.append(q[big], q[~big].sum()); m = p + q > 0; p, q = p[m], q[m]
        if len(p) < 2: continue
        r = p + q; ea, eb = r * s / (s + t), r * t / (s + t); x2 += ((p - ea) ** 2 / ea + (q - eb) ** 2 / eb).sum(); df += len(p) - 1
    return x2, df


def score(a, b, kind=None): x, d = test(a, b, kind); return (x / d, (x - d) / (2 * d) ** .5) if d else (np.nan, np.nan)
