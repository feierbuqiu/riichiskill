"""IND-4 第一步（计算）：合成分 S、S₀ 的人群表。每个家族（王座之间；玉之间 p = 主值、低值、高值）× 变体（S、S₀）的逐格统计与平滑拟合，
存成 ~/riichiskill/ms/runs/ind4/syn/syn_<房间>_<p>_<变体>.json（只有人群汇总，没有个别账号的数）。已有的跳过，加 --force 重算。
用法：v7_run.sh v7_31_build_syn.py [throne] [jade] [--force]
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_pop as PS
from riichiskill.ms.ind import p_syn as SY
from riichiskill.ms.ind import w_pop as PP
from riichiskill.ms.ind import w_tests as TT

B = 200
SEED = 20261216


def main():
    force = "--force" in sys.argv
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    t0 = time.time()
    for room in rooms:
        sdir = P4.syn_dir(room)                        # 扩展技术分就绪 → syn_ext；否则 syn
        psets = [""] if room == "throne" else ["main", "low", "high"]
        todo = [(ps, v) for ps in psets for v in ("S", "S0") if force or not (sdir / f"syn_{room}_{ps or 'all'}_{v}.json").exists()]
        if not todo:
            P4.note(f"[v7_31] {room}：已有，跳过", progress=False)
            continue
        rec = SY.PRec(room, with_tech=True)
        gm = SY.group_offsets(rec)
        Wm = PP.weight_matrix(rec, B, SEED)
        P4.note(f"[v7_31] {room}：账号 {rec.n_acc:,} {P4.rss_mb()}", progress=False)
        for ps, v in todo:
            t1 = time.time()
            coefs = SY.CoefSet(json.loads((sdir / f"coefs_{room}_{v}.json").read_text(encoding="utf-8")))
            pop_all = TT.load_pop(room, ps)
            sp = PP.spec(room, ps or "main")
            d = PS.build_syn_family(rec, sp, v, coefs, Wm, gm, pop_all, splits=("day", "par") if room == "throne" else ("day",), log=lambda s: P4.note("[v7_31] " + s, progress=False))
            d["coef_mode"] = coefs.mode
            (sdir / f"syn_{room}_{ps or 'all'}_{v}.json").write_text(json.dumps(d), encoding="utf-8")
            P4.note(f"[v7_31] {room} {ps} {v}：{len(d['cells'])} 格，{time.time() - t1:.0f} 秒 {P4.rss_mb()}", progress=False)
        del rec, Wm
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
