"""机器人专用估值网络，第一步：把 3 月 1 日到 12 月 12 日的机器人牌谱重放成训练缓存。一点不用天凤的牌谱。
RiichiSkill 的训练程序按年份读 2009–2022 当训练集，这里把 282 天按时间分成 14 份，借这 14 个年份当文件夹名；最后三份（2020–2022）正好是 12 月 2 到 12 日，留着不练。有人掉线或受罚的半庄不用。
用法：run_training.sh 41_练_分天和重放.py plan　先分天；　run_training.sh 41_练_分天和重放.py <标签年>　重放这一份。只写 $HOME（$D/work/train）。"""
import glob, gzip, json, os, re, sys, time, zipfile
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
RS, D, T = os.environ['RS'], os.environ['D'], os.environ['HOME']; sys.path.insert(0, RS + '/src'); clean = lambda g: g['player_count'] == 4 and not any(p['is_disconnected'] or p['is_penalized'] or p['bot_id'] is None for p in g['players'])
if sys.argv[1] == 'plan':
    F = sorted(glob.glob(D + '/牌谱_更早/2026-*.zip')); n = np.array([sum(map(clean, json.loads(zipfile.ZipFile(f).read('games.json'))['games'])) for f in F]); k = np.minimum((n.cumsum() - n / 2) * 14 // n.sum(), 13).astype(int); plan = {str(2009 + i): [f for f, q in zip(F, k) if q == i] for i in range(14)}; json.dump(plan, open(T + '/plan.json', 'w')); print('天数', len(F), '干净的四麻', int(n.sum()), '每份', [int(n[k == i].sum()) for i in range(14)], '天数', [len(v) for v in plan.values()]); sys.exit()
from riichiskill.replay import runner
from riichiskill.replay.cache import CacheWriter
Y = int(sys.argv[1]); HEAD = b'{"type":"start_game","names":["0","1","2","3"],"kyoku_first":0,"aka_flag":true}\n'; rows = []; H = rb'(\{"actor":\d,"deltas":\[[^\]]*\],"target":\d,"type":"hora","ura_markers":)(\[[^\]]*\])(\}\n)'; TWO = re.compile(H + H)


def same(m):
    a, b = m.group(2), m.group(5)
    if a == b or (a != b'[]' and b != b'[]'): return m.group(0)
    u = max(a, b, key=len); return m.group(1) + u + m.group(3) + m.group(4) + u + m.group(6)                              # 双响时把里宝补成同一份，同 01 号


def feed(_):
    n = 0
    for f in json.load(open(T + '/plan.json'))[str(Y)]:
        z = zipfile.ZipFile(f)
        for g in json.loads(z.read('games.json'))['games']:
            if not clean(g): continue
            b = gzip.decompress(z.read('logs/%s.jsonl.gz' % g['game_uuid'])); i = b.index(b'\n'); t = g['played_at']; gid = f'{Y}{t[5:7]}{t[8:10]}{t[11:13]}gm-00a9-0000-{n:08x}'; Q = sorted(g['players'], key=lambda p: p['seat']); n += 1; rows.append((gid, *[p['rank'] for p in Q])); yield gid + '.mjai.json.zst', HEAD + TWO.sub(same, b[i + 1:])


runner.iter_tar_members = feed; runner.decompress = lambda raw: raw; runner.tar_path_for_year = lambda y, r=None: 'riichilab'; t0 = time.time(); r = runner.run_year(Y, writer=CacheWriter(Y)); pq.write_table(pa.table({k: [x[i] for x in rows] for i, k in enumerate(['game_id'] + [f'rank{i}' for i in range(4)])}), f'{T}/名次_{Y}.parquet'); print(Y, {k: int(r[k]) for k in ('games', 'ok', 'parse_err', 'engine_err', 'kyoku')}, round(time.time() - t0), '秒', flush=True)
