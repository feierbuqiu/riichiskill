"""机器人专用估值网络，第二步：名次网络（每一局开头，看点数、亲家、本场、供托，猜四家最后的名次）。用机器人牌谱从零训练，结构和原来的 G3 一样；再用它给每一局算出训练目标。
用法：run_training.sh 42_练_名次网络.py"""
import json, os, sys, time
import numpy as np, pyarrow.parquet as pq
from multiprocessing import get_context
RS, T = os.environ['RS'], os.environ['HOME']; sys.path.insert(0, RS + '/src')
from riichiskill.luck2 import common as C
from riichiskill.replay.cache import YearCache
from riichiskill.value.data import is_val_game
from riichiskill.value.features import FEATURE_GROUPS, make_states
from riichiskill.value.perms import PERM_INDEX
YS, TR = range(2009, 2023), range(2009, 2020);          # 2020–2022 这三份 = 12 月 2 到 12 日，不进训练：整个 30 天窗口（12 月 2 到 31 日）新网络都没见过
OUT = C.BASE_ROOT / 'gtab'; GD = T + '/riichiskill/runs/grp'


def table(y):
    yc = YearCache(y); R = pq.read_table(f'{T}/名次_{y}.parquet').to_pydict(); pos = {g: i for i, g in enumerate(R['game_id'])}; ids = yc.game_ids; ix = [pos[g] for g in ids]; ranks = np.stack([np.array(R[f'rank{i}'])[ix] for i in range(4)], 1).astype(np.int64) - 1; klo, khi, st = yc.g['kyoku_lo'].astype(np.int64), yc.g['kyoku_hi'].astype(np.int64), yc.g['status']; kt = yc.kyoku_table(['err', 'bakaze', 'kyoku', 'honba', 'kyotaku', 'oya', 'score0', 'score1', 'score2', 'score3']); k = {c: kt.column(c).to_numpy() for c in kt.column_names}; keep = (st == 0) & ~(np.add.reduceat((k['err'] != 0).astype(np.int64), klo) > 0) & (np.sort(ranks, 1) == [0, 1, 2, 3]).all(1); val = np.array([is_val_game(g) for g in ids]); X = make_states(k['bakaze'], k['kyoku'], k['honba'], k['kyotaku'], k['oya'], np.stack([k[f'score{i}'] for i in range(4)], 1)); g = np.repeat(np.arange(len(ids)), khi - klo); return ids, keep, val, ranks, klo, khi, X, g


def first(y): ids, keep, val, ranks, klo, khi, X, g = table(y); m = keep[g]; return X[m & ~val[g]], PERM_INDEX[(ranks[g] * [1, 4, 16, 64]).sum(1)][m & ~val[g]], X[m & val[g]], PERM_INDEX[(ranks[g] * [1, 4, 16, 64]).sum(1)][m & val[g]], int(keep.sum()), len(ids)


def second(y):
    from riichiskill.value.grp import load_grp
    ids, keep, val, ranks, klo, khi, X, g = table(y); G = load_grp('G3', root=GD); n = len(X); ms = np.concatenate([G.seat_rank_probs(X[a:a + (1 << 17)]).astype(np.float32) for a in range(0, n, 1 << 17)]); me = np.empty_like(ms); me[:-1] = ms[1:]; h = np.zeros((len(ids), 4, 4), np.float32); h[np.arange(len(ids))[:, None], np.arange(4)[None], np.where(keep[:, None], ranks, 0)] = 1; me[khi - 1] = h; np.savez(OUT / f'games_{y}.npz', keep=keep, val=val, ranks=np.where(keep[:, None], ranks, 0).astype(np.int8), klo=klo, khi=khi, game_id=np.array(ids, dtype='S40'), n_total=np.int64(len(ids)), rank_mismatch=np.int64(0), excl_count=np.int64(0), err_count=np.int64((~keep).sum())); np.savez(OUT / f'G3_{y}.npz', m_start=ms, m_end=me); p = OUT / f'G2_{y}.npz'; p.exists() and p.unlink(); os.link(OUT / f'G3_{y}.npz', p); return y, n


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); ctx = get_context('fork')
    with ctx.Pool(7) as p: R = p.map(first, TR, chunksize=1)
    print('半庄', sum(r[5] for r in R), '可用', sum(r[4] for r in R)); X, y, Xv, yv = (np.concatenate([r[i] for r in R]) for i in range(4)); del R
    code = f'''import sys,json; sys.path.insert(0,{RS + '/src'!r}); import numpy as np
from riichiskill.value.train import TrainConfig, fit, to_grp
from riichiskill.value.features import FEATURE_GROUPS
z=np.load({T + '/g_train.npz'!r}); cfg=TrainConfig(width=256,depth=3,groups=tuple(FEATURE_GROUPS),epochs=16,batch=16384,lr=3e-3,weight_decay=0.0,seed=0,amp=True,ema=0.0); r=fit(cfg,z['X'],z['y'],z['Xv'],z['yv'],log=lambda s:None); to_grp('G3',cfg,r,dict(data='RiichiLab 2026-03-01..12-01, bots only')).save({GD + '/G3'!r}); print('名次网络：训练局数',len(z['y']),'验证对数损失 %.4f'%r.val_nll,'用时 %.0f 秒'%r.seconds)'''
    np.savez(T + '/g_train.npz', X=X, y=y.astype(np.int64), Xv=Xv, yv=yv.astype(np.int64)); del X, y; import subprocess; subprocess.run([sys.executable, '-c', code], check=True); os.remove(T + '/g_train.npz')
    with ctx.Pool(7) as p: print('训练目标写好', sum(x[1] for x in p.imap_unordered(second, YS)), '局')
