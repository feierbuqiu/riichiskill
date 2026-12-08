"""MS-4：为 A 通道各（房间，年份）算 G 值表与素点变动表（ms/luck/gtab.py）。用法：run.sh 01_gtab.py [--rooms ...]"""
import argparse
import time

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import gtab as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ry = C.ROOM_YEARS
    if a.rooms:
        from riichiskill.ms.luck.cli import parse_rooms
        ry = parse_rooms(a.rooms)
    for room, year in ry:
        t0 = time.time()
        g = G.g_tables(room, year, force=a.force)
        d = g["dpts"]
        C.note(f"01_gtab {room}-{year}: 小局行 {len(d)}，m_start 均值范围 {float(g['m_start'].min()):.3f}..{float(g['m_start'].max()):.3f}，"
               f"用时 {time.time() - t0:.0f} 秒", progress=False)


if __name__ == "__main__":
    main()
