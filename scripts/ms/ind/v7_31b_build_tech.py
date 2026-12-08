"""IND-4（扩展技术分）：技术分版（IND-3 的二元正态）的人群表，记录长度档放宽到扩展覆盖（p_techext.build_tech_ext），存 ~/riichiskill/ms/runs/ind4/syn_ext/tech_<房间>.json。
只有人群汇总；已有的跳过，加 --force 重算；只对扩展技术分就绪的房间做。
用法：v7_run.sh v7_31b_build_tech.py [throne] [jade] [--force]
"""
import json
import sys
import time

from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_syn as SY
from riichiskill.ms.ind import p_techext as TX
from riichiskill.ms.ind import w_pop as PP
from riichiskill.ms.ind import w_tests as TT

B = 200
SEED = 20261222


def main():
    force = "--force" in sys.argv
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    t0 = time.time()
    for room in rooms:
        if not P4.tech_ext_active(room):
            P4.note(f"[v7_31b] {room}：扩展技术分还没就绪，跳过", progress=False)
            continue
        out = P4.syn_dir(room) / f"tech_{room}.json"
        if out.exists() and not force:
            P4.note(f"[v7_31b] {room}：已有，跳过", progress=False)
            continue
        rec = SY.PRec(room, with_tech=True)
        Wm = PP.weight_matrix(rec, B, SEED)
        pop_all = TT.load_pop(room, "" if room == "throne" else "main")
        d = TX.build_tech_ext(rec, pop_all, Wm)
        out.write_text(json.dumps(d), encoding="utf-8")
        ns = {lab: [(a, b) for a, b in lst] for lab, lst in d["series"].items()}
        P4.note(f"[v7_31b] {room}：技术分版人群表 {len(d['cells'])} 格，窗口 {list(ns)}，ρ_w = {d['rho_w']:.3f}（{time.time() - t0:.0f} 秒）{P4.rss_mb()}", progress=False)
        del rec, Wm
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
