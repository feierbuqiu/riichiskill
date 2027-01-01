"""量实力的公用部分。
fit(J, order, L, has, k, seat)　官网的公式（整批 Plackett–Luce），可以减去运气、可以把座位的高低一起解；同时给出误差（按桌算的稳健方差，含账号之间的牵连）。
account(...)　正式的量法：在 fit 上再加一样，中途换过权重的账号分段解，最后按场数合成账号的实力。
post(e, V)　把“量出来的数”变成“实力可能在哪里”：全体账号的实力怎么散开，由数据自己定（几个正态混合，连同它的不确定一起算），得到许多份可能的真实实力。
            谁比谁强、进前十、名次范围、误差范围，都从这同一批里数出来。只有“谁是最强”另外把误差放大 1.3 倍再数（排第一的往往有一部分是碰巧），这个 1.3 是用 48 个虚拟联赛定的。"""
import math, os, sys
import numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PERM = np.array([[a, b, c, 6 - a - b - c] for a in range(4) for b in range(4) for c in range(4) if len({a, b, c}) == 3])
B = 20 * 25 / 3 * 2 * 2 ** .5                                                                                  # 官网分数 ÷ 公式里的强弱 = 471.4（四个日期的官网分数拟合出 472 上下）；官网把 1、2、4 号三个账号的平均分固定在 1652


@njit(cache=True)
def _acc(J, order, L, has, x, k, seat, PERM, g, H, M):
    """逐桌累加：得分 g、信息量 H、得分外积 M。参数 x：前 k 个是账号的实力，后 4 个是座位（0 起家 … 3 北家）的高低；seat 为假时不看座位，就是官网的公式"""
    ix = np.empty(8, np.int64); m = 8 if seat else 4; lam = np.empty(4); s = np.empty(4); C = np.empty((4, 4)); P = np.empty((4, 4)); A = np.empty((4, 4)); sc = np.empty(4); on = np.ones(4, np.bool_)
    for t in range(len(J)):
        for a in range(4): ix[a] = J[t, a]; ix[4 + a] = k + a; lam[a] = math.exp(x[J[t, a]] + (x[k + a] if seat else 0.0)); s[a] = 0; on[a] = True
        C[:] = 0; rem = lam.sum(); tot = rem
        for j in range(3):
            for a in range(4):
                if on[a]:
                    p = lam[a] / rem; s[a] -= p; C[a, a] += p
                    for b in range(4):
                        if on[b]: C[a, b] -= p * lam[b] / rem
            w = order[t, j]; s[w] += 1; rem -= lam[w]; on[w] = False
        if has[t]:
            P[:] = 0; A[:] = 0
            for q in range(24):
                rem = tot; pr = 1.0; cum = 0.0
                for j in range(3): w = PERM[q, j]; cum += 1 / rem; sc[w] = 1 - lam[w] * cum; pr *= lam[w] / rem; rem -= lam[w]
                sc[PERM[q, 3]] = -lam[PERM[q, 3]] * cum
                for j in range(4): w = PERM[q, j]; P[w, j] += pr; A[w, j] += pr * sc[w]
            for a in range(4):
                for r in range(4): s[a] -= L[t, a, r] * A[a, r] / P[a, r]
        for a in range(m):
            g[ix[a]] += s[a % 4]
            for b in range(m): H[ix[a], ix[b]] += C[a % 4, b % 4]; M[ix[a], ix[b]] += s[a % 4] * s[b % 4]


def fit(J, order, L, has, k, seat=False, iters=80, tol=1e-8, full=False):
    """官网的公式（整批 Plackett–Luce）；has 为真的桌先减去运气 L；seat=True 时把座位的高低和账号实力一起解。返回 v（越大越强，按出场次数加权平均为 0）、V（方差阵，按桌算的稳健方差）、出场次数；full 时另给座位的高低和误差"""
    n = k + (4 if seat else 0); x = np.zeros(k + 4)
    for _ in range(iters):
        g, H, M = np.zeros(k + 4), np.zeros((k + 4, k + 4)), np.zeros((k + 4, k + 4)); _acc(J, order, L, has, x, k, seat, PERM, g, H, M); d = np.linalg.solve(H[:n, :n] + np.eye(n), g[:n] - x[:n]); x[:n] += np.clip(d, -1, 1)
        if np.abs(d).max() < tol: break
    c = np.bincount(J.ravel(), minlength=k).astype(float); w = c / c.sum(); Hi = np.linalg.inv(H[:n, :n] + np.eye(n)); V = Hi @ M[:n, :n] @ Hi; C = np.eye(k) - np.outer(np.ones(k), w); v = x[:k] - w @ x[:k]; Vk = C @ V[:k, :k] @ C.T
    if not full: return v, Vk, c
    D = np.eye(4) - .25; return v, Vk, c, D @ x[k:], np.sqrt(np.diag(D @ V[k:, k:] @ D.T)) if seat else np.zeros(4)


def versions(u, J, day, path=None):
    """中途换过权重的账号拆成几段（哪天换的由开头几巡的打法和后半局动作查出，见 32 号），每一段当成一个不同的对手。u 账号编号表，J 每桌四家在表里的位置，day 每桌的日期。
    返回 JV 每桌四家是哪一段、own 每一段属于哪个账号"""
    import json
    cut = json.load(open(path or os.environ['D'] + '/打法分段_前后合起来.json', encoding='utf8'))['分段']; ver = np.zeros_like(J)
    for a, v in cut.items():
        b = np.searchsorted(u, int(a))
        if b < len(u) and u[b] == int(a):
            for k, x in enumerate(v): ver[(J == b) & (day >= x['起'])[:, None]] = k
    vu, JV = np.unique(J * 100 + ver, return_inverse=True); return JV.reshape(-1, 4), vu // 100


def account(J, JV, own, order, L, has, k, full=False):
    """正式的量法：官网的公式，减去运气，换过权重的分段解，座位的高低一起解；账号的实力 = 各段按场数平均。返回账号的实力、方差阵、场数；full 时另给每一段的"""
    n = len(own); v, V, c = fit(JV, order, L, has, n, True); A = np.zeros((k, n)); A[own, np.arange(n)] = c; t = A.sum(1); A /= np.maximum(t, 1)[:, None]; return (A @ v, A @ V @ A.T, t) + ((v, V, c) if full else ())


@njit(cache=True)
def _gibbs(e, W, n, burn, K, seed, m0, s0, b0, out, hc):
    """W = V 的逆。实力 ~ K 个正态的混合（比例、中心、宽度都不固定）；量出来的数 ~ 正态(实力, V)。hc：每一团的宽度用半柯西先验，允许一团人几乎一样强"""
    np.random.seed(seed); N = len(e); th = e.copy(); We = W @ e; q = np.sort(e); mu = np.array([q[int((k + .5) * N / K)] for k in range(K)]); t2 = np.full(K, (s0 / K) ** 2); w = np.full(K, 1 / K); z = np.zeros(N, np.int64); bb = b0; au = np.full(K, 1 / b0)
    for it in range(n + burn):
        for i in range(N):
            p = np.empty(K)
            for k in range(K): p[k] = math.log(w[k] + 1e-300) - .5 * math.log(t2[k]) - .5 * (th[i] - mu[k]) ** 2 / t2[k]
            p = np.exp(p - p.max()); c = p.cumsum(); z[i] = min(np.searchsorted(c, np.random.random() * c[-1]), K - 1)
        sb = 0.0; gm = np.empty(K)
        for k in range(K):
            x = th[z == k]; nk = len(x); pr = 1 / s0 ** 2 + nk / t2[k]; mu[k] = (m0 / s0 ** 2 + x.sum() / t2[k]) / pr + np.random.normal() / math.sqrt(pr); ss = .5 * ((x - mu[k]) ** 2).sum()
            if hc: t2[k] = max((1 / au[k] + ss) / np.random.gamma(.5 + .5 * nk, 1.0), 1e-9); au[k] = (1 / t2[k] + 1 / (4 * b0)) / np.random.gamma(1.0, 1.0)
            else: t2[k] = (bb + ss) / np.random.gamma(2 + .5 * nk, 1.0)
            sb += 1 / t2[k]
            gm[k] = np.random.gamma(1.0 / K + nk, 1.0) + 1e-300
        w = gm / gm.sum(); bb = np.random.gamma(.5 + 2 * K, 1.0) / (.5 / b0 + sb); Q = W.copy(); r = We.copy()
        for i in range(N): Q[i, i] += 1 / t2[z[i]]; r[i] += mu[z[i]] / t2[z[i]]
        C = np.linalg.cholesky(Q); y = np.linalg.solve(C, r) + np.random.normal(0.0, 1.0, N); th = np.linalg.solve(C.T, y)
        if it >= burn: out[it - burn] = th
    return out


HC = os.environ.get('PRIOR', '逆伽马') == '柯西'
def post(e, V, n=4000, burn=800, K=int(os.environ.get('K', 6)), seed=1): s0 = e.std() * 1.5; return _gibbs(e.copy(), np.linalg.inv(V), n, burn, K, seed, float(np.median(e)), float(s0), float((e.std() / 8) ** 2), np.empty((n, len(e))), HC)


WIDE = 1.3                                                                                                     # 只用于“谁是最强”：排在第一的往往有一部分是碰巧，模拟里把误差放大 1.3 倍，这一项才老实（1、1.15、1.3、1.5 里对数得分最好；另一批联赛验收见 52 号）
def read(T):
    """T (份数, 账号)：同一批可能的实力 → 各种把握"""
    n, N = T.shape; rk = (-T).argsort(1).argsort(1) + 1; P = np.empty((N, N)); mid = T.mean(0); first = np.bincount((mid + WIDE * (T - mid)).argmax(1), minlength=N) / n
    for i in range(N): P[i] = (T[:, i:i + 1] > T).mean(0)
    P[np.diag_indices(N)] = .5; return dict(mid=T.mean(0), lo=np.percentile(T, 2.5, 0), hi=np.percentile(T, 97.5, 0), P=P, best=first, top10=(rk <= 10).mean(0), rlo=np.percentile(rk, 2.5, 0), rhi=np.percentile(rk, 97.5, 0), rank=rk)


@njit(cache=True)
def _play(J, th, gs, al, seed, PERM, L, order):
    """照 Plackett–Luce 打一批，真实实力 th。一场的起伏拆成两块：看得见的运气（S）和其余的；L 是势均力敌时凭这份运气各家拿 1–4 位的机会减四分之一"""
    np.random.seed(seed)
    for t in range(len(J)):
        ls = np.empty(4); u = np.empty(4)
        for s in range(4):
            U = np.random.random() * math.pi; W = -math.log(1 - np.random.random()); ls[s] = math.log(math.sin(al * U)) - math.log(math.sin(U)) / al + (1 - al) / al * (math.log(math.sin((1 - al) * U)) - math.log(W)); u[s] = (th[J[t, s]] + gs[s]) / al + ls[s] - math.log(-math.log(1 - np.random.random()))
        q = np.argsort(-u); lam = np.exp(ls - ls.max()); tot = lam.sum(); L[t] = -.25
        for s in range(4): order[t, s] = q[s]
        for p in range(24):
            rem = tot; pr = 1.0
            for j in range(3): w = PERM[p, j]; pr *= lam[w] / rem; rem = max(rem - lam[w], 1e-300)
            for j in range(4): L[t, PERM[p, j], j] += pr


def play(J, th, al, seed, gs=np.zeros(4)): L, q = np.empty((len(J), 4, 4)), np.empty((len(J), 4), np.int64); _play(J, th, gs, al, seed, PERM, L, q); return q, L


PL = np.array([.75, 5 / 12, -1 / 12, -13 / 12])
def alpha(target, J):
    """扣掉运气以后要剩下 target 这么多起伏，S 那一块该占多大"""
    lo, hi = .2, .999
    for _ in range(14): a = (lo + hi) / 2; q, L = play(J[:80000], np.zeros(J.max() + 1), a, 5); y = PL[np.argsort(q, 1)]; r = ((y - L @ PL) ** 2).mean() / (y ** 2).mean(); lo, hi = (a, hi) if r < target else (lo, a)
    return (lo + hi) / 2
