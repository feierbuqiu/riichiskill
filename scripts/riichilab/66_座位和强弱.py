"""座位不是随机的，而且训练时期最弱的一批账号更常坐起家：网络看不到坐的是谁，就把这些账号较差的成绩算到座位头上。论文第 4.4 节的数字。
用法：run.sh 66_座位和强弱.py　写 论文/数据/seats.json"""
import json, os, sys
import numpy as np
W, RS = os.environ['RL_W'], os.environ['RS']; z = np.load(W + '/指纹.npz'); T, B, R = z['time'], z['ids'].astype(int), z['rank'].astype(int); R = R + (1 - R.min()); out = {}
for nm, a, b in (('training', '2026-03-01', '2026-12-02'), ('evaluation', '2026-12-02', '2027-01-01')):
    g = (T >= a) & (T < b); u, J = np.unique(B[g], return_inverse=True); J, rk = J.reshape(-1, 4), R[g]; n = np.bincount(J.ravel()); e = np.bincount(J[:, 0], minlength=len(u)) / n; m = np.bincount(J.ravel(), rk.ravel()) / n; k = n >= 1000; E = e[k][np.argsort(m[k])]; N = len(E); big = n >= 2000
    out[nm] = dict(hanchan=int(g.sum()), accounts_1000=int(N), first_dealer_share_better_half=round(100 * float(E[:N // 2].mean()), 1), first_dealer_share_worst_20=round(100 * float(E[-20:].mean()), 1), average_rank_by_seat_minus_mean=[round(float(x), 4) for x in rk.mean(0) - rk.mean()], first_dealer_share_min_2000=round(100 * float(e[big].min()), 1), first_dealer_share_max_2000=round(100 * float(e[big].max()), 1))
sys.path.insert(0, RS + '/src')
try:
    from riichiskill.value.grp import load_grp
    from riichiskill.value.features import make_states
    X0 = make_states(np.zeros(1, int), np.ones(1, int), np.zeros(1, int), np.zeros(1, int), np.zeros(1, int), np.full((1, 4), 25000)); q = load_grp('G3', root=W + '/train/riichiskill/runs/grp').seat_rank_probs(X0)[0]; out['network_first_dealer_minus_mean'] = round(float((q @ np.arange(1, 5.))[0] - 2.5), 4)
    # 如果照旧把起始座位当牌运扣除：坐各座位的比例不是四分之一的账号，扣除部分的平均就不是零。换成评分，是 −Σ(坐这个座位的比例 × 这个座位的修正) ÷ 一个半庄的信息量（23/48），再乘 471.4
    A4 = np.array([.75, 5 / 12, -1 / 12, -13 / 12]); g = T >= '2026-12-02'; u, J = np.unique(B[g], return_inverse=True); J = J.reshape(-1, 4); n = np.bincount(J.ravel()); share = np.stack([np.bincount(J[:, k], minlength=len(u)) for k in range(4)], 1) / n[:, None]; bias = -(share @ ((q - .25) @ A4)) / (23 / 48) * (20 * 25 / 3 * 2 * 2 ** .5); k = n >= 2000; i = np.nonzero(k)[0][np.argmax(share[k, 0])]; out['if_seat_removed_as_luck'] = dict(largest_first_dealer_share=round(100 * float(share[i, 0]), 1), its_rating_error=round(float(bias[i]), 1), largest_error_2000=round(float(np.abs(bias[k]).max()), 1), median_abs_error_2000=round(float(np.median(np.abs(bias[k]))), 1))
    # 上面是“四家实力相近”时的近似，只算直接影响。准确的办法：用正式程序各跑一遍，一遍照旧把起始座位当牌运扣除，一遍不扣，两次结果相减
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import 量 as Q
    order = np.argsort(R[g], 1); K = len(u); N0 = np.zeros((len(J), 4, 4)); S0 = np.broadcast_to(q - .25, (len(J), 4, 4)).copy(); yes = np.ones(len(J), bool); v0 = Q.fit(J, order, N0, ~yes, K)[0]; v1 = Q.fit(J, order, S0, yes, K)[0]; h = (v1 - v0) * Q.B; out['if_seat_removed_as_luck'] |= dict(exact_by_two_fits=round(float(h[i]), 1), exact_largest_2000=round(float(np.abs(h[k]).max()), 1), exact_median_2000=round(float(np.median(np.abs(h[k]))), 1), accounts_over_5_points=int((np.abs(h[k]) > 5).sum()), accounts_2000=int(k.sum()))
except Exception as x: print('网络这一项没有算', type(x).__name__, x)
json.dump(out, open(os.environ['D'] + '/论文/数据/seats.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False))
