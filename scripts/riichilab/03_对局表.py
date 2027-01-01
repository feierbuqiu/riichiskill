"""对局表和名次预测表：照 RiichiSkill 的 luck2/gtab.py 的格式写，名次和终局点数用官方 games.json（已从事件重算核对过）。

games_<标签>.npz：keep（参与）、val（全假）、ranks（0 = 一位）、klo/khi（小局行区间）、game_id；G3_<标签>.npz：每一局开头和结束时，名次预测 G3 给出的四家各拿 1–4 位的机会。
用法：run.sh 03_对局表.py <标签年>
"""
import os, sys
import numpy as np, pyarrow.parquet as pq
RS, W = os.environ['RS'], os.environ['RL_W']; sys.path.insert(0, RS + '/src')
from riichiskill.luck2 import common as C
from riichiskill.replay.cache import YearCache
from riichiskill.value.features import make_states
from riichiskill.value.grp import load_grp
from riichiskill.value.perms import ranks_from_points
Y = int(sys.argv[1]); out = C.BASE_ROOT / 'gtab'; out.mkdir(parents=True, exist_ok=True); yc = YearCache(Y); T = pq.read_table(f'{W}/对局_{Y}.parquet').to_pydict(); pos = {g: i for i, g in enumerate(T['game_id'])}; ids = yc.game_ids; ix = np.array([pos[g] for g in ids]); col = lambda c: np.array(T[c])[ix]
ranks = np.stack([col(f'rank{i}') for i in range(4)], 1).astype(np.int64) - 1; pts = np.stack([col(f'pts{i}') for i in range(4)], 1).astype(np.int64); klo, khi, st = yc.g['kyoku_lo'].astype(np.int64), yc.g['kyoku_hi'].astype(np.int64), yc.g['status']
kt = yc.kyoku_table(['err', 'bakaze', 'kyoku', 'honba', 'kyotaku', 'oya', 'score0', 'score1', 'score2', 'score3']); k = {c: kt.column(c).to_numpy() for c in kt.column_names}; bad = np.add.reduceat((k['err'] != 0).astype(np.int64), klo) > 0; odd = (ranks_from_points(pts).astype(np.int64) != ranks).any(1)
keep = (st == 0) & ~bad & ~odd; print(Y, '对局', len(ids), '引擎状态非零', int((st != 0).sum()), '小局有错', int(bad.sum()), '名次和点数不符', int(odd.sum()), '可用', int(keep.sum())); flag = col('disconnected') | col('penalized'); print('  其中没有掉线受罚的可用', int((keep & ~flag).sum()), '/', int((~flag).sum()))
np.savez(out / f'games_{Y}.npz', keep=keep, val=np.zeros(len(ids), bool), ranks=np.where(keep[:, None], ranks, 0).astype(np.int8), klo=klo, khi=khi, game_id=np.array(ids, dtype='S40'), n_total=np.int64(len(ids)), rank_mismatch=np.int64(odd.sum()), excl_count=np.int64(0), err_count=np.int64(bad.sum()))
X = make_states(k['bakaze'], k['kyoku'], k['honba'], k['kyotaku'], k['oya'], np.stack([k[f'score{i}'] for i in range(4)], 1)); g = load_grp('G3', root=RS + '/results/grp/models'); n = len(X); ms = np.empty((n, 4, 4), np.float32)
for a in range(0, n, 1 << 18): ms[a:a + (1 << 18)] = g.seat_rank_probs(X[a:a + (1 << 18)]).astype(np.float32)
me = np.empty_like(ms); me[:-1] = ms[1:]; h = np.zeros((len(ids), 4, 4), np.float32); h[np.arange(len(ids))[:, None], np.arange(4)[None], np.where(keep[:, None], ranks, 0)] = 1; me[khi - 1] = h; np.savez(out / f'G3_{Y}.npz', m_start=ms, m_end=me)
e = ms[klo]; r = np.arange(1, 5); print('  开局时名次预测给的平均顺位（起家到北家）', (e @ r).mean(0).round(4), '实际', (ranks[keep] + 1).mean(0).round(4))
