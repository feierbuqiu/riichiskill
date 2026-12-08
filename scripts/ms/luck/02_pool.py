"""MS-4 第二步：抽取微调用的训练样本池（ms/luck/pool.py）。用法：run.sh 02_pool.py [--rooms ...] [--draw-frac 0.03] [--force]"""
import argparse

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import pool as P
from riichiskill.ms.luck.cli import parse_rooms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", default=None)
    ap.add_argument("--draw-frac", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    ry = parse_rooms(a.rooms) if a.rooms else C.ROOM_YEARS
    for room, year in ry:
        r = P.build_year(room, year, draw_frac=a.draw_frac, workers=a.workers, force=a.force, log=lambda m: C.note(m, progress=False))
        C.note(f"02_pool {room}-{year}: {r}", progress=False)
    C.note("02_pool 完成")


if __name__ == "__main__":
    main()
