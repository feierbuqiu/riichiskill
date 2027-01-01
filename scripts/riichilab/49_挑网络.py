"""练完以后把三个网络合成一套 B1：摸牌网络在中号（BA）和大号（BB）里挑验证误差小的，配牌用 BD，指示牌用 L1；拷到两个工作夹。用法：run_training.sh 49_挑网络.py"""
import json, os, shutil
from pathlib import Path
W = Path(os.environ['RL_W']); N = W / 'train/riichiskill/runs/luck_big/nets'; c = {}
for k in ('BA', 'BB'):
    f = N / k / 'main/draw_curve.json'
    if f.exists(): j = json.load(open(f)); e = min(j['curve'], key=lambda x: x['val_mse']); c[k] = e['val_mse']; print(k, '轮数', len(j['curve']), '最佳验证误差 %.6f，R2 %.5f' % (e['val_mse'], e['val_r2']))
b = min(c, key=c.get); print('摸牌网络用', b)
for H in (W / 'train', W / 'home'):
    d = H / 'riichiskill/runs/luck_big/nets/B1/main'; d.mkdir(parents=True, exist_ok=True); shutil.copy2(N / b / 'main/draw.pt', d / 'draw.pt'); shutil.copy2(N / 'BD/main/deal.pt', d / 'deal.pt'); shutil.copy2(N / 'L1/main/ind.pt', d / 'ind.pt')
d = W / 'train/riichiskill/runs/luck_big/nets/L5/main'; d.mkdir(parents=True, exist_ok=True); [shutil.copy2(W / 'home/riichiskill/runs/luck_big/nets/L5/main' / f, d / f) for f in ('draw.pt', 'deal.pt', 'ind.pt')]; print('拷好')
