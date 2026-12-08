"""MS-4 里宝修正项：对 A 通道的（房间，年份）或天凤某一年的前若干个保留对局计算里宝修正项（ura.py），保存为
~/riichiskill/ms/runs/ms4/ura/<标签>_<房间>-<年份>.npz（rows 整年小局行号、L (n,4,4) 名次修正、ref、nrc、stats）。

用法（run.sh 13_ura.py ...）：
  --tag U0 --rooms throne:2019-2024,jade:2019-2020      A 通道全部
  --tag UT --tenhou 2023 --max-games 3000                天凤 2023 年前 3000 个保留对局（与 11_tenhou_check.py 配合）
  --ankan 1|0                                            暗杠是否打断一发（雀魂取值由 12_hora_check/13 的比较决定）
"""
import argparse
import json
import os
import time

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import ura as U


def parse_rooms(txt):
    out = []
    for part in txt.split(","):
        room, yrs = part.split(":")
        lo, hi = (int(x) for x in yrs.split("-")) if "-" in yrs else (int(yrs), int(yrs))
        out += [(room, y) for y in range(lo, hi + 1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="U0")
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    ap.add_argument("--tenhou", type=int, default=None)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--ankan", type=int, default=1)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=3000)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_dir = C.run_dir("ura")
    if a.tenhou:
        from riichiskill.luck2.prep import YearData
        jobs = [("tenhou", a.tenhou)]
    else:
        jobs = parse_rooms(a.rooms)
    for room, year in jobs:
        name = f"{room}-{year}"
        p = out_dir / f"{a.tag}_{name}.npz"
        if p.exists() and not a.force:
            continue
        t0 = time.time()
        yd = YearData(year, need_feats=False) if room == "tenhou" else D.MsYear(room, year, need_feats=False)
        res = U.ura_year(yd, np.ones(yd.n_games, bool), "G3", procs=a.procs, chunk_games=a.chunk, ankan_breaks=bool(a.ankan),
                         max_games=a.max_games, log=lambda m: C.note(m, progress=False))
        st = res.pop("stats")
        st["room"], st["year"], st["ankan_breaks"] = room, year, a.ankan
        tmp = p.with_suffix(".tmp.npz")
        np.savez(tmp, stats=json.dumps(st), **res)
        os.replace(tmp, p)
        C.note(f"13_ura {a.tag} {name}: 候选小局 {st['candidates']}，进入枚举 {st['jobs']}，成功 {st['ok_rows']}，"
               f"模型点数变动等于牌谱 {st['delta_equals_real']}，役满跳过 {st['yakuman_skipped']}，模型失败跳过 {st['model_fail_skipped']}，"
               f"用时 {time.time() - t0:.0f} 秒")
        C.note(f"   统计：{json.dumps(st, ensure_ascii=False)}", progress=False)


if __name__ == "__main__":
    main()
