"""给 12 月 2 到 12 日三份（标签 2020–2022）补一张对局表：对局编号、时间、四家账号、名次、有没有掉线受罚。次序和 41 号完全相同。用法：run_training.sh 41b_练_补对局表.py"""
import json, os, zipfile
import pyarrow as pa, pyarrow.parquet as pq
T = os.environ['HOME']; clean = lambda g: g['player_count'] == 4 and not any(p['is_disconnected'] or p['is_penalized'] or p['bot_id'] is None for p in g['players'])
import sys
for Y in (map(int, sys.argv[1:]) if len(sys.argv) > 1 else (2020, 2021, 2022)):
    rows, n = [], 0
    for f in json.load(open(T + '/plan.json'))[str(Y)]:
        for g in json.loads(zipfile.ZipFile(f).read('games.json'))['games']:
            if not clean(g): continue
            t = g['played_at']; Q = sorted(g['players'], key=lambda p: p['seat']); rows.append((f'{Y}{t[5:7]}{t[8:10]}{t[11:13]}gm-00a9-0000-{n:08x}', t, *[p['bot_id'] for p in Q], *[p['rank'] for p in Q], False, False)); n += 1
    pq.write_table(pa.table({k: [x[i] for x in rows] for i, k in enumerate(['game_id', 'played_at'] + [f'bot{i}' for i in range(4)] + [f'rank{i}' for i in range(4)] + ['disconnected', 'penalized'])}), f'{T}/对局_{Y}.parquet'); print(Y, n)
