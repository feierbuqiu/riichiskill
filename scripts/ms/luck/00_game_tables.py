"""MS-4：为 A 通道每个（房间，年份）建对局表（keep、era、fold、val、名次），写 ~/riichiskill/ms/runs/ms4/gtab/，打印各排除原因的计数。"""
import sys
import time

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D


def main():
    force = "--force" in sys.argv
    tot = dict(n=0, keep=0)
    for room, year in C.ROOM_YEARS:
        t0 = time.time()
        gt = D.game_table(room, year, force=force)
        k = gt["keep"]
        era0 = int((gt["era"][k] == 0).sum())
        C.note(f"00_game_tables {room}-{year}: 对局 {int(gt['n_total'])}，保留 {int(k.sum())}（指定牌时期 {era0}，真实摸牌时期 {int(k.sum()) - era0}）；"
               f"排除原因计数（可重叠）：缓存状态非 0 {int(gt['n_status_bad'])}，小局 err {int(gt['n_err'])}，名次不是排列 {int(gt['n_not_perm'])}，"
               f"小局数不符 {int(gt['n_kyoku_mismatch'])}，名次与点数不符 {int(gt['n_rank_mismatch'])}，第一局不是东一局亲家 0 号四家 25000 {int(gt['n_first_bad'])}；"
               f"折 0 {int((gt['fold'][k] == 0).sum())}，折 1 {int((gt['fold'][k] == 1).sum())}，验证用 {int(gt['val'][k].sum())}；{time.time() - t0:.0f} 秒")
        tot["n"] += int(gt["n_total"])
        tot["keep"] += int(k.sum())
    C.note(f"00_game_tables 合计：对局 {tot['n']}，保留 {tot['keep']}")


if __name__ == "__main__":
    main()
