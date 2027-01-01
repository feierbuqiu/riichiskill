"""机器人专用估值网络，第三步：从牌谱里取训练样本（每次摸牌、翻指示牌、配牌之前的整张牌桌，和这一局最后的结果）。用法：run_training.sh 43_练_取样.py <摸牌抽样率> [进程数]"""
import os, sys, time
from multiprocessing import get_context
sys.path.insert(0, os.environ['RS'] + '/src')
from riichiskill.luck2 import common as C, pool as PL
f = .105                                                             # 摸牌抽一成：大约两千万个样本（命令行里的数不再用）
def go(y): return y, PL.write_year(y, f, 1.0, 1.0)
if __name__ == '__main__':
    t = time.time(); C.run_dir('pool')
    with get_context('fork').Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 7) as p: list(p.imap_unordered(go, range(2009, 2020)))
    n = {}
    for y in range(2009, 2020):
        for l in open(C.run_dir('pool') / f'done_{y}.txt'): a, b, c = l.split(); n[a, b] = n.get((a, b), 0) + int(c)
    print('取样完成', n, round(time.time() - t), '秒')
