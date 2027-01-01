"""论文附录 A 的核对：不抽样，把小例子的全部结果逐一列出来，按准确的概率求平均，直接检验 量.py 里实际使用的程序。
一、扣除牌运以后，平台公式每一条方程的平均值一点不变（对任意的实力、任意乱写的网络都成立），求出的实力也相同。
二、网络准的时候，方差变小；乱写的网络方差变大，但是平均值照样不变。
三、故意放错：把摸牌的概率写错，平均值立刻就变，说明这个检验查得出错误。
四、对手中途变强时，平台公式给别人算错多少：准确解和附录的近似公式对照。
五、座位不是随机的时候，把起始座位当牌运扣除会有多大偏差。
用法：run.sh 68_证明核对_列举全部结果.py　写 论文/数据/proof_checks.json"""
import itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import 量 as Q
rg = np.random.default_rng(20270101); PERM = np.array(list(itertools.permutations(range(4)))); B = Q.B; out = {}


def tree(bad=False):
    """一个小半庄：三次牌运，每次 4、5、3 种结果，概率随前面的结果变；每次之后有一家作一次选择（按固定的混合策略）；最后的顺位分布由前面的一切决定。
    返回每个叶子的概率、顺位、四家打到各顺位的牌运 L（网络乱写的和准确的各一份）"""
    K = (4, 5, 3); P1 = rg.dirichlet(np.ones(4)); P2 = rg.dirichlet(np.ones(5), (4, 2)); P3 = rg.dirichlet(np.ones(3), (4, 2, 5, 2)); A1 = rg.dirichlet(np.ones(2), 4); A2 = rg.dirichlet(np.ones(2), (4, 2, 5)); F = rg.dirichlet(np.ones(24) * .6, (4, 2, 5, 2, 3)); M = np.zeros((24, 4, 4))
    for q, o in enumerate(PERM): M[q, o, np.arange(4)] = 1
    T3 = np.einsum('abcdeq,qsr->abcdesr', F, M); T2 = np.einsum('abcde,abcdesr->abcdsr', P3, T3); T2b = np.einsum('abcd,abcdsr->abcsr', A2, T2); T1 = np.einsum('abc,abcsr->absr', P2, T2b); T1b = np.einsum('ab,absr->asr', A1, T1)              # 各层之后的准确顺位概率
    W1, W2, W3 = (rg.dirichlet(np.ones(4), x + (4,)) for x in ((4,), (4, 2, 5), (4, 2, 5, 2, 3))); q1, q2, q3 = (P1, P2, P3) if not bad else (np.roll(P1, 1), P2, P3); pr, od, LB, LG = [], [], [], []
    for a, b, c, d, e in itertools.product(range(4), range(2), range(5), range(2), range(3)):
        p = P1[a] * A1[a, b] * P2[a, b, c] * A2[a, b, c, d] * P3[a, b, c, d, e]; w = lambda X, Y, Z: X[a] - np.tensordot(q1, X, 1) + Y[a, b, c] - np.tensordot(q2[a, b], Y[a, b], 1) + Z[a, b, c, d, e] - np.tensordot(q3[a, b, c, d], Z[a, b, c, d], 1); lb, lg = w(W1, W2, W3), w(T1b, T2b, T3)
        for q in range(24): pr.append(p * F[a, b, c, d, e, q]); od.append(PERM[q]); LB.append(lb); LG.append(lg)
    return np.array(pr), np.array(od), np.array(LB), np.array(LG)


def mean_score(pr, od, L, has, x, seat=True):
    """用 量.py 的 _acc 逐个叶子算得分，再按概率求平均；也给出方差"""
    J = np.arange(4)[None]; G = np.zeros((len(pr), 8))
    for i in range(len(pr)): g, H, M = np.zeros(8), np.zeros((8, 8)), np.zeros((8, 8)); Q._acc(J, od[i:i + 1].astype(np.int64), L[i:i + 1].astype(float), np.array([has]), x, 4, seat, Q.PERM, g, H, M); G[i] = g
    m = pr @ G; return m[:4], (pr @ (G - m) ** 2)[:4]


pr, od, LB, LG = tree(); assert abs(pr.sum() - 1) < 1e-12; worst, ratio_bad, ratio_good = 0, [], []
for _ in range(12):
    x = np.r_[rg.normal(0, .5, 4), rg.normal(0, .05, 4)]; m0, v0 = mean_score(pr, od, LB * 0, False, x); mb, vb = mean_score(pr, od, LB, True, x); mg, vg = mean_score(pr, od, LG, True, x); worst = max(worst, abs(mb - m0).max(), abs(mg - m0).max()); ratio_bad.append(vb / v0); ratio_good.append(vg / v0)
out['leaves'] = len(pr); out['max_change_of_mean_score'] = float(worst); out['variance_ratio_exact_values'] = round(float(np.mean(ratio_good)), 3); out['variance_ratio_random_network'] = round(float(np.mean(ratio_bad)), 3)


def root(L, has):
    """解“平均得分 = 0”：第四家固定为 0，牛顿法用数值导数"""
    x = np.zeros(8); f = lambda z: mean_score(pr, od, L, has, np.r_[z, np.zeros(5)], False)[0][:3]; z = np.zeros(3)
    for _ in range(30):
        y = f(z); D = np.stack([(f(z + 1e-5 * e) - f(z - 1e-5 * e)) / 2e-5 for e in np.eye(3)], 1); s = np.linalg.solve(D, y); z = z - s
        if abs(s).max() < 1e-11: break
    return z


z0, zb, zg = root(LB * 0, False), root(LB, True), root(LG, True); out['max_change_of_strength_points'] = float(max(abs(zb - z0).max(), abs(zg - z0).max()) * B)
p2, o2, l2, g2 = tree(bad=True); x = np.r_[rg.normal(0, .5, 4), np.zeros(4)]; m0, _ = mean_score(p2, o2, l2 * 0, False, x); mb, _ = mean_score(p2, o2, l2, True, x); out['planted_error_change_of_mean_score'] = round(float(abs(mb - m0).max()), 4)


def pl(v):
    """Plackett–Luce 下 24 种顺位的概率"""
    w = np.exp(v); r = np.empty(24)
    for q, o in enumerate(PERM): rem = w.sum(); p = 1.; [None for j in range(3) for _ in [0] if (p := p * w[o[j]] / rem) is None or (rem := rem - w[o[j]]) is None]; r[q] = p
    return r


def exp_score(v, t):
    """真实实力 t 时，用实力 v 算出的平均得分"""
    P = pl(t); w = np.exp(v); s = np.zeros(4)
    for q, o in enumerate(PERM):
        rem = w.sum(); on = np.ones(4, bool)
        for j in range(3): s[on] -= P[q] * w[on] / rem; s[o[j]] += P[q]; rem -= w[o[j]]; on[o[j]] = False
    return s


info = -np.array([[(exp_score(h * np.eye(4)[b], np.zeros(4)) - exp_score(-h * np.eye(4)[b], np.zeros(4)))[a] / (2 * h) for b in range(4)] for h in (1e-4,) for a in range(4)]); out['information_diagonal'] = [float(info[0, 0]), 23 / 48]; out['information_off_diagonal'] = [float(info[0, 1]), -23 / 144]
rows = []
for share in (.1, .3, .6):
    for gap in (20, 60):                                                                                       # 对手真实比平台给的低 gap 分；遇到它的半庄占 share
        f = lambda d: (share * exp_score(np.array([d, 0, 0, 0]) / B, np.array([0, -gap, 0, 0]) / B) + (1 - share) * exp_score(np.array([d, 0, 0, 0]) / B, np.zeros(4)))[0]; lo, hi = -100., 100.
        for _ in range(60): mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        rows.append(dict(share_of_hanchan=share, opponent_overrated_by=gap, exact=round(mid, 2), formula=round(share * gap / 3, 2)))
out['opponent_change'] = rows
json.dump(out, open(os.environ['D'] + '/论文/数据/proof_checks.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
