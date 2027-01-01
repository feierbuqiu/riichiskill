"""把官方牌谱直接送进 RiichiSkill 的重放引擎，建缓存。不落中间文件，RiichiSkill 的程序一个字不改。

RiichiSkill 按年份存放，而且只认 2009–2024；这里把 19 天分成四份，借用 2021–2024 四个年份当标签（只是文件夹名，和真实年份无关）：
  2019 = 12 月 2–7 日，2020 = 8–12 日（这两份来自研究专区，不分发）；
  2021 = 12 月 13–17 日，2022 = 18–22 日，2023 = 23–27 日，2024 = 28–31 日。
对局编号也写成它认得的样子：标签年 + 月日时 + gm-00a9-0000- + 八位序号，和官方对局键的对照存在 对局_<标签>.parquet。
用法：run.sh 01_重放.py <标签年>
"""
import glob, gzip, json, os, re, sys, time, zipfile
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
RS, D, W = os.environ['RS'], os.environ['D'], os.environ['RL_W']; sys.path.insert(0, RS + '/src')
from riichiskill.replay import consts as C, runner
from riichiskill.replay.cache import CACHE_ROOT, CacheWriter
Y = int(sys.argv[1]); DAYS = {2021: range(13, 18), 2022: range(18, 23), 2023: range(23, 28), 2024: range(28, 32), 2019: range(2, 8), 2020: range(8, 13)}[Y]; HEAD = b'{"type":"start_game","names":["0","1","2","3"],"kyoku_first":0,"aka_flag":true}\n'; rows = []
# 双响时官方牌谱给没立直的那家写空的里宝；RiichiSkill 的引擎约定两家写同一份，这里补齐。不补就会被当成错局丢掉，而丢掉双响等于按结果挑牌谱。
H = rb'(\{"actor":\d,"deltas":\[[^\]]*\],"target":\d,"type":"hora","ura_markers":)(\[[^\]]*\])(\}\n)'; TWO = re.compile(H + H); fixed = [0]


def same(m):
    a, b = m.group(2), m.group(5)
    if a == b: return m.group(0)
    assert a == b'[]' or b == b'[]', m.group(0); u = max(a, b, key=len); fixed[0] += 1; return m.group(1) + u + m.group(3) + m.group(4) + u + m.group(6)


def feed(_path):
    n = 0
    for d in DAYS:
        z = zipfile.ZipFile((glob.glob(f'{D}/牌谱/2026-12-{d:02d}.*.zip') or [f'{D}/牌谱_更早/2026-12-{d:02d}.zip'])[0])
        for g in json.loads(z.read('games.json'))['games']:
            if g['player_count'] != 4: continue
            b = gzip.decompress(z.read('logs/%s.jsonl.gz' % g['game_uuid'])); i = b.index(b'\n'); assert b'"start_game"' in b[:i]; t = g['played_at']; gid = f'{Y}{t[5:7]}{t[8:10]}{t[11:13]}gm-00a9-0000-{n:08x}'; P = sorted(g['players'], key=lambda p: p['seat']); n += 1
            rows.append((gid, g['game_uuid'], t, *[p['bot_id'] for p in P], *[p['rank'] for p in P], *[p['score'] for p in P], any(p['is_disconnected'] for p in P), any(p['is_penalized'] for p in P)))
            yield gid + '.mjai.json.zst', HEAD + TWO.sub(same, b[i + 1:])


runner.iter_tar_members = feed; runner.decompress = lambda raw: raw; runner.tar_path_for_year = lambda y, r=None: 'riichilab'
t0 = time.time(); w = CacheWriter(Y); r = runner.run_year(Y, writer=w)
names = ['game_id', 'uuid', 'played_at'] + [f'bot{i}' for i in range(4)] + [f'rank{i}' for i in range(4)] + [f'pts{i}' for i in range(4)] + ['disconnected', 'penalized']; pq.write_table(pa.table({k: [x[i] for x in rows] for i, k in enumerate(names)}), f'{W}/对局_{Y}.parquet')
json.dump(dict({k: int(r[k]) for k in ('games', 'ok', 'parse_err', 'engine_err', 'events', 'kyoku', 'bad_names')}, err=[int(x) for x in r['errcnt']], errors=r['errors'][:400], results=[int(x) for x in r['result_counts']]), open(f'{W}/log/重放_{Y}.json', 'w'), ensure_ascii=False); np.savez(f'{W}/log/重放_{Y}_均匀.npz', acc=r['acc'], nc=r['nc'])
print(Y, {k: r[k] for k in ('games', 'ok', 'parse_err', 'engine_err', 'events', 'kyoku')}, 'errcnt', {i: int(x) for i, x in enumerate(r['errcnt']) if x}, '补齐双响里宝', fixed[0], round(time.time() - t0), 's', CACHE_ROOT, flush=True)
