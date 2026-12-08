"""IND-3 第一步（计算）：人群表。每个家族（王座之间；玉之间 p = 主值、低值、高值）的逐格统计、平滑拟合、全房间混合分布，存成
~/riichiskill/ms/runs/ind3/pop/pop_<房间>_<p>.json（个别账号的数不存；只有人群汇总）。已有的文件跳过，加 --force 重算。
用法：v6_run.sh v6_20_population.py [throne] [jade] [--force]（不写房间名 = 两个房间；IND-FINAL 只重算玉之间：v6_20_population.py jade --force）
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_pop as PP
from riichiskill.ms.ind.w_rec import Rec

B = 300
SEED = 20261206


def room_stats(rec: Rec) -> dict:
    a, z = rec.start, rec.start + rec.G
    S = lambda P: P[z] - P[a]
    m = rec.G >= 2
    ss_c = (S(rec.cs2) - S(rec.cs0) ** 2 / rec.G)[m].sum()
    ss_y = (S(rec.ys2) - S(rec.ys0) ** 2 / rec.G)[m].sum()
    dof = float((rec.G[m] - 1).sum())
    # 玉之间终局成绩的表有 vf（最后一局的残余方差）：原始成绩的账号内方差 = ŷ 的账号内方差 + vf 的平均（真实终局成绩 = ŷ + 残余）；没有 vf 的表（王座之间）加 0
    mean_vf = float(rec.vf_mean)
    return dict(n_acc=int(rec.n_acc), n_games=int(rec.n_row), n_dropped=int(rec.n_dropped), c_mean=rec.c_mean, y_mean=rec.y_mean,
                s2_pooled_c=float(ss_c / dof), s2_pooled_y=float(ss_y / dof + mean_vf), s2_pooled_yhat=float(ss_y / dof), mean_vf=mean_vf,
                G_quantiles={str(q): float(np.quantile(rec.G, q)) for q in (0.1, 0.5, 0.9, 0.99)})


def main():
    force = "--force" in sys.argv
    outdir = WP.run_dir("pop")
    want = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    for room, psets in (("throne", [""]), ("jade", ["main", "low", "high"])):
        if room not in want:
            continue
        names = {ps: outdir / f"pop_{room}_{ps or 'all'}.json" for ps in psets}
        todo = [ps for ps in psets if force or not names[ps].exists()]
        if not todo:
            WP.note(f"[v6_20] {room}: 已有，跳过", progress=False)
            continue
        t0 = time.time()
        rec = Rec(room, with_tech=False)
        rs = room_stats(rec)
        WP.note(f"[v6_20] {room}: 账号 {rec.n_acc:,}，半庄 {rec.n_row:,}，s² 合并 修正 {rs['s2_pooled_c']:.0f} 原始 {rs['s2_pooled_y']:.0f}", progress=False)
        Wm = PP.weight_matrix(rec, B, SEED)
        for ps in todo:
            t1 = time.time()
            sp = PP.spec(room, ps or "main")
            d = PP.build_family(rec, sp, Wm)
            d["room_stats"] = rs
            names[ps].write_text(json.dumps(d), encoding="utf-8")
            WP.note(f"[v6_20] {room} {ps}: {len(d['cells'])} 格，{time.time() - t1:.0f} 秒 → {names[ps].name}", progress=False)
        del Wm, rec
        WP.note(f"[v6_20] {room} 完成，共 {time.time() - t0:.0f} 秒", progress=False)


if __name__ == "__main__":
    main()
