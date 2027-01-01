"""机器人专用估值网络，第四步：训练。直接跑 RiichiSkill 的训练程序，参数原样传过去；训练集只取 3 月 1 日到 12 月 1 日（标签 2009–2019），12 月 2 日以后的一局不用；日志改写到自己的文件夹。
用法：run_training.sh 44_练_训练.py <scripts/luck2 里的程序名> <它的参数…>"""
import os, runpy, sys
from pathlib import Path
RS = os.environ['RS']; sys.path.insert(0, RS + '/src')
from riichiskill.luck2 import common as C
C.SETS['main']['train'] = tuple(range(2009, 2020)); C.PROGRESS = Path(os.environ['HOME']) / 'train_log.txt'; s = sys.argv[1]; sys.argv = sys.argv[1:]; runpy.run_path(f'{RS}/scripts/luck2/{s}', run_name='__main__')
