"""账号 new_1（351 号）在 11 月 22 日换过权重。评分上升，是因为留在 30 天范围里的版本比移出去的版本强，还是只因为场数变少？
把 11 月 6 日到 12 月 31 日的对局放在一起，各版本分开解，减去运气（12 月 2 日以前用真人牌谱练的网络，以后用机器人牌谱练的网络），直接比较它的旧版本和新版本。
用法：run.sh 65_new_1_旧版本和新版本.py　写 论文/数据/new_1_versions.json"""
import importlib.util, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import 量 as Q
p = importlib.util.spec_from_file_location('m59', os.path.join(os.path.dirname(os.path.abspath(__file__)), '59_历任榜首_当天.py')); M = importlib.util.module_from_spec(p); p.loader.exec_module(M); M.luck(); B = Q.B
m = M.day >= '2026-11-06'; day, bot, rank, L, has = M.day[m], M.bot[m], M.rank[m], M.L[m], M.has[m]; u, J = np.unique(bot, return_inverse=True); J = J.reshape(-1, 4); JV, own = Q.versions(u, J, day); _, _, _, v, V, c = Q.account(J, JV, own, np.argsort(rank, 1), L, has, len(u), True); i = np.nonzero(own == np.nonzero(u == 351)[0][0])[0]; out = dict(games_all=int(m.sum()), luck_removed=round(float(has.mean()), 4), versions=[])
for k in i: d = np.sort(day[(JV == k).any(1)]); out['versions'].append(dict(first=str(d[0]), last=str(d[-1]), games=int(c[k]), strength=round(float(v[k] * B), 1), margin=round(float(1.96 * B * V[k, k] ** .5), 1)))
def gap(new, old): a = np.zeros(len(own)); a[new] = c[new] / c[new].sum(); a[old] -= c[old] / c[old].sum(); return [round(float(a @ v * B), 1), round(float(1.96 * B * (a @ V @ a) ** .5), 1)]
old = [k for k, x in zip(i, out['versions']) if x['last'] < '2026-11-22']; new = [k for k, x in zip(i, out['versions']) if x['first'] >= '2026-11-22']; w = (day >= '2026-11-24') & (day <= '2026-12-23') & (bot == 351).any(1); out['new_minus_old'] = gap(new, old); out['games_by_day'] = {str(d): int(n) for d, n in zip(*np.unique(day[(bot == 351).any(1)], return_counts=True)) if d >= '2026-11-18'}; out['window_12_23'] = int(w.sum())
json.dump(out, open(os.environ['D'] + '/论文/数据/new_1_versions.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
