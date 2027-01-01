"""把天凤上练好的三个运气网络（L5：摸牌、配牌、指示牌）用在这批牌谱上，每个运气点算出修正量，按小局累加。网络原样使用，不在这里调任何参数。

用法：run.sh 04_网络.py <标签年> <cpu|cuda> [--games 只算前几个对局] [--part k/n] [--threads 线程数]
写 corr/<网络>_<标签年>[_k-n].npz，格式同 RiichiSkill 的 51_apply3.py
"""
import argparse, json, os, sys, time
import numpy as np
RS = os.environ['RS']; sys.path.insert(0, RS + '/src')
ap = argparse.ArgumentParser(); ap.add_argument('year', type=int); ap.add_argument('dev'); ap.add_argument('--games', type=int, default=0); ap.add_argument('--part', default='0/1'); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--batch', type=int, default=8192); ap.add_argument('--try', dest='try_', action='store_true'); ap.add_argument('--nets', default='L5', help='用哪一套网络：L5 = 天凤真人牌谱练的；B1 = 机器人牌谱练的'); a = ap.parse_args()
import torch
torch.set_num_threads(a.threads)
from riichiskill.luck2 import common as C, net3 as N3, nets as NT
from riichiskill.luck2.apply3 import apply_year3
from riichiskill.luck2.prep import YearData
d = C.run_dir('nets', a.nets, 'main'); load = lambda p: (lambda z: (N3.load_net3(p, a.dev), True) if 'cls' in z else (NT.load_net(p, a.dev), False))(torch.load(p, map_location='cpu', weights_only=False))
draw = N3.load_net3(str(d / 'draw.pt'), a.dev); ind, i_new = load(str(d / 'ind.pt')); deal, d_new = load(str(d / 'deal.pt')); old = NT.ValueFunction(None, None if i_new else ind, None if d_new else deal, a.dev, half=a.dev == 'cuda'); vf = N3.ValueFunction3(draw, ind, deal, level='L2', ind_new=i_new, deal_new=d_new, leak=False, device=a.dev, old=old)
yd = YearData(a.year); k, n = map(int, a.part.split('/')); sel = np.zeros(yd.n_games, bool); sel[yd.n_games * k // n:yd.n_games * (k + 1) // n] = True
if a.games: ix = np.nonzero(sel & yd.gt['keep'])[0][:a.games]; sel[:] = False; sel[ix] = True
t = time.time(); r = apply_year3(yd, vf, sel, workers=a.workers, device=a.dev, node_batch=a.batch, null_twin=True); st = r.pop('stats'); tag = f'{a.year}' + (f'_{k}-{n}' if n > 1 else '') + ('_try' if a.try_ else ''); p = C.run_dir('corr') / f'{a.nets}_{tag}.npz'; np.savez(p, stats=json.dumps(st), **r); print(tag, a.dev, st, round(time.time() - t, 1), 's', flush=True)
