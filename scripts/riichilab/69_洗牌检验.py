"""洗牌是否均匀：12 月 13–31 日的牌谱里，每一次由运气决定的事情，按局面分成 225 种、按牌分成 37 种（含赤五），比较实际出现的次数和按概率应当出现的次数。
01 号重放时已经逐次累加好三样：实际次数、应有次数、方差（每次 p(1−p) 之和）。这里汇总成标准差的个数；应有方差不到 5 的格子太少，不用。
用法：run.sh 69_洗牌检验.py　写 论文/数据/shuffle_check.json 和 shuffle_check_cells.csv"""
import csv, json, os
import numpy as np
from math import erfc
W, D = os.environ['RL_W'], os.environ['D'] + '/论文/数据/'; Z = [np.load(f'{W}/log/重放_{y}_均匀.npz') for y in (2021, 2022, 2023, 2024)]; A = sum(z['acc'] for z in Z); N = sum(z['nc'] for z in Z); o, e, v = A; k = v >= 5; z = (o[k] - e[k]) / np.sqrt(v[k]); tail = lambda t: erfc(t / 2 ** .5) * k.sum()
out = dict(events=int(N.sum()), events_by_kind=[int(x) for x in N], cells=int(k.sum()), minimum_variance=5, mean=round(float(z.mean()), 4), standard_deviation=round(float(z.std()), 4), above_3=int((abs(z) > 3).sum()), expected_above_3=round(tail(3), 2), above_4=int((abs(z) > 4).sum()), expected_above_4=round(tail(4), 2), largest=round(float(abs(z).max()), 2)); json.dump(out, open(D + 'shuffle_check.json', 'w'), indent=1); print(out)
with open(D + 'shuffle_check_cells.csv', 'w', newline='') as h:
    w = csv.writer(h); w.writerow(['situation', 'tile', 'observed', 'expected', 'variance', 'z']); [w.writerow([i, j, int(o[i, j]), round(float(e[i, j]), 2), round(float(v[i, j]), 2), round(float((o[i, j] - e[i, j]) / v[i, j] ** .5), 3)]) for i, j in zip(*np.nonzero(k))]
