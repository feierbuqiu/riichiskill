"""MS-4 导出：把分片（10_apply.py）与里宝文件（13_ura.py）合成每（对局，座位）一行的修正项表，
写 ~/riichiskill/ms/runs/ms4/corrections/<输出标签>_<房间>_<年份>.parquet（列与天凤的 L5_main_<年>.parquet 相同）。

用法（run.sh 20_export.py ...）：
  --tag A0 --ura-tag U0 --out-tag A0 --rooms throne:2019-2024,jade:2019-2020
  --apply-tags A1f0,A1f1   分片的标签（逗号分隔，缺省同 --tag）：交叉拟合时两折各用另一折训练的网络，分片按折分开存，这里并起来导出
  分片里有 pts_* 数组（素点部分，10_apply.py --pts-dir）时并入 <类别>_pts 列，里宝的素点修正项取自里宝文件的 pts 数组
同时检查：分片覆盖的对局恰为保留的对局；每个类别、每个名次分量四个座位的合计为 0；每个座位四个名次分量的合计为 0。
"""
import argparse
import glob
import json

import numpy as np

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import export as X


def parse_rooms(txt):
    out = []
    for part in txt.split(","):
        room, yrs = part.split(":")
        lo, hi = (int(x) for x in yrs.split("-")) if "-" in yrs else (int(yrs), int(yrs))
        out += [(room, y) for y in range(lo, hi + 1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="A0")
    ap.add_argument("--ura-tag", default="U0")
    ap.add_argument("--out-tag", default=None)
    ap.add_argument("--apply-tags", default=None)
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    ap.add_argument("--only-fold", type=int, default=None, help="分片只覆盖这一折的对局时（微调后的评价）：只导出这一折")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_tag = a.out_tag or a.tag
    out_dir = C.run_dir("corrections")
    rep = []
    for room, year in parse_rooms(a.rooms):
        name = C.ry_name(room, year)
        path = out_dir / f"{out_tag}_{room}_{year}.parquet"
        if path.exists() and not a.force:
            continue
        files = []
        for tg in (a.apply_tags or a.tag).split(","):
            files += sorted(glob.glob(str(C.RUN / "apply" / f"{tg}_{name}_s*.npz")), key=lambda f: int(f.rsplit("_s", 1)[1][:-4]))
        if not files:
            C.note(f"20_export {a.tag} {name}: 没有分片，跳过")
            continue
        yd = D.MsYear(room, year, need_feats=False)
        gt = yd.gt
        sel = gt["keep"].copy()
        if a.only_fold is not None:
            sel &= gt["fold"] == a.only_fold
        if a.skip_val:
            sel &= ~gt["val"]
        gi_expected = np.nonzero(sel)[0]
        if a.max_games:
            gi_expected = gi_expected[:a.max_games]
        sh = X.load_shards(files)
        gi = np.unique(sh["games"])
        if not np.array_equal(gi, gi_expected):
            raise SystemExit(f"{name}: 分片覆盖的对局（{len(gi)}）与应有的保留对局（{len(gi_expected)}）不同")
        klo = yd.g["kyoku_lo"].astype(np.int64)
        sums = {}
        for c in ("deal", "ind", "draw"):
            sums[c] = X.game_sums(sh["rows"], sh[c], klo, gi, strict=True)
        sums["start"] = X.start_matrix(yd.yc, gi) - 0.25
        u = np.load(C.RUN / "ura" / f"{a.ura_tag}_{name}.npz")
        sums["ura"] = X.game_sums(u["rows"].astype(np.int64), u["L"], klo, gi, strict=False)
        pts = None
        if "pts_draw" in sh:
            pts = {c: X.game_sums(sh["rows"], sh[f"pts_{c}"], klo, gi, strict=True) for c in ("deal", "ind", "draw")}
            pts["start"] = X.start_pts(gt, gi)
            pts["ura"] = X.game_sums(u["rows"].astype(np.int64), u["pts"], klo, gi, strict=False) if "pts" in u.files else np.zeros((len(gi), 4))
        ids = [x.decode() for x in gt["game_id"][gi]]
        meta = dict(task="MS-4", tag=out_tag, apply_tag=a.apply_tags or a.tag, ura_tag=a.ura_tag, room=room, year=year, games=len(gi),
                    ura_model="mahjong-lib fixed han0/fu model; E[L|I]=0 by construction", era_rule="dealer first draw before 2023-05-24 per game (kyoku_eras)")
        X.write_parquet(path, ids, gt["ranks"][gi].astype(np.int64), yd.cnt[gi], sums, meta, pts=pts)
        chk = {}
        for c in C.CATS:
            s = sums[c]
            chk[c] = dict(max_seat_sum=float(np.abs(s.sum(axis=1)).max()), max_rank_sum=float(np.abs(s.sum(axis=2)).max()),
                          max_abs=float(np.abs(s).max()))
        st_sum = {k: sum(int(s.get(k, 0)) for s in sh["stats"] if isinstance(s.get(k, 0), (int, float))) for k in
                  ("nodes_draw", "nodes_ind", "nodes_deal", "first_dropped", "ind_adjusted", "deal_nodes_desig", "deal_perms_removed",
                   "kernel_bad_kyoku", "overflow")}
        rep.append(dict(room=room, year=year, games=int(len(gi)), checks=chk, stats=st_sum))
        C.note(f"20_export {out_tag} {name}: 对局 {len(gi)}；四座位合计最大绝对值 "
               + "，".join(f"{c} {chk[c]['max_seat_sum']:.1e}" for c in C.CATS) + "；四名次分量合计最大绝对值 "
               + "，".join(f"{c} {chk[c]['max_rank_sum']:.1e}" for c in C.CATS))
    (C.RUN / "logs" / f"20_export_{out_tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
