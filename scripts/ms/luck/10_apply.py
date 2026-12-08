"""MS-4：把估值函数（默认 VAL-3a 的最终模型 L5，原样）用在雀魂 A 通道的（房间，年份）上，或用在天凤某一年的前若干个对局上（复现检验）。

用法（run.sh 10_apply.py ...）：
  --tag A0                    结果标签；输出 ~/riichiskill/ms/runs/ms4/apply/<标签>_<房间>-<年份>_s<分片号>.npz
  --rooms throne:2019-2024,jade:2019-2020   处理哪些（房间，年份）（默认全部 A 通道）
  --shard 20000               每个分片的对局数（断点续跑以分片为单位：已有文件的分片跳过）
  --max-games N               只处理每个（房间，年份）里前 N 个保留的对局（植入错误、小试验用）
  --only-fold F --skip-val    只处理折 F 的对局（交叉拟合的评价：用在“没有训练过”的那一折），--skip-val 去掉验证用对局
  --plant badcnt|sign|leak    植入错误；--null-twin 同时算零假设孪生
  --draw-path / --ind-path / --deal-path  换网络（默认 L5）
  --pts-dir D                 另算素点部分的修正项（ptshead.py）：头取自目录 D 下的 {draw,ind,deal}_pts.pt（交叉拟合检查同网络）
  --tenhou 2023               天凤复现：用本流水线算天凤 2023 年前 --max-games 个保留对局，标签 --tag，输出 tenhou-2023_s0
"""
import argparse
import json
import os
import time

import numpy as np
import torch

if os.environ.get("RS_GPU_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["RS_GPU_FRACTION"]))

from riichiskill.ms.luck import apply as A
from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import nets as N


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
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    ap.add_argument("--shard", type=int, default=20000)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--only-fold", type=int, default=None)
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--plant", default="none", choices=["none", "badcnt", "sign", "leak"])
    ap.add_argument("--null-twin", action="store_true")
    ap.add_argument("--draw-path", default=None)
    ap.add_argument("--ind-path", default=None)
    ap.add_argument("--deal-path", default=None)
    ap.add_argument("--pts-dir", default=None, help="素点头所在目录（含 draw_pts.pt、ind_pts.pt、deal_pts.pt）；给出时另算 pts_* 修正项")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--node-batch", type=int, default=16384)
    ap.add_argument("--tenhou", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_dir = C.run_dir("apply")
    # 交叉拟合：微调网络（不在天凤网络目录下）只能用在它没有训练过的折上
    folds = {a.only_fold} if a.only_fold is not None else {0, 1}
    pts_paths = [os.path.join(a.pts_dir, f"{k}_pts.pt") for k in ("draw", "ind", "deal")] if a.pts_dir else []
    fold_info = N.check_crossfit([p for p in (a.draw_path, a.ind_path, a.deal_path) if p] + pts_paths, folds if not a.tenhou else set())
    nets_used = {k: (str(p) if p else "L5（天凤原样）") for k, p in (("draw", a.draw_path), ("ind", a.ind_path), ("deal", a.deal_path))}
    if a.pts_dir:
        # 素点头是挂在某一组冻结的躯干网络上训练的：这里给出的网络必须与头训练时的躯干相同（头里记着 body_paths；天凤原样时没有路径）
        import torch
        for k in ("draw", "ind", "deal"):
            meta = (torch.load(os.path.join(a.pts_dir, f"{k}_pts.pt"), map_location="cpu", weights_only=False).get("extra") or {})
            want = (meta.get("body_paths") or {}).get(k)
            have = {"draw": a.draw_path, "ind": a.ind_path, "deal": a.deal_path}[k]
            if (want or None) != (str(have) if have else None):
                raise SystemExit(f"素点头 {k}_pts.pt 是挂在躯干 {want or 'L5（天凤原样）'} 上训练的，现在给的网络是 {have or 'L5（天凤原样）'}")
    nets_fold = {k: (fold_info.get(str(p)) if p else None) for k, p in (("draw", a.draw_path), ("ind", a.ind_path), ("deal", a.deal_path))}
    vf = N.load_vf(a.draw_path, a.ind_path, a.deal_path, leak=a.plant == "leak")
    pts_fn = None
    if a.pts_dir:
        from riichiskill.ms.luck import ptshead as PH
        pts_fn = PH.PtsFunction(vf, {k: PH.load_head(os.path.join(a.pts_dir, f"{k}_pts.pt")) for k in ("draw", "ind", "deal")})
    t_all = time.time()
    if a.tenhou:
        from riichiskill.luck2.prep import YearData
        yd = YearData(a.tenhou)
        jobs = [("tenhou", a.tenhou, yd)]
    else:
        jobs = [(r, y, None) for r, y in parse_rooms(a.rooms)]
    for room, year, yd in jobs:
        name = f"{room}-{year}"
        if yd is None:
            yd = D.MsYear(room, year)
        gt = yd.gt
        sel = gt["keep"].copy()
        if a.only_fold is not None:
            sel &= gt["fold"] == a.only_fold
        if a.skip_val:
            sel &= ~gt["val"]
        idx = np.nonzero(sel)[0]
        if a.max_games:
            idx = idx[:a.max_games]
        era = gt["era"] if "era" in gt else None
        shards = [idx[i:i + a.shard] for i in range(0, len(idx), a.shard)]
        for k, ids in enumerate(shards):
            p = out_dir / f"{a.tag}_{name}_s{k}.npz"
            if p.exists() and not a.force:
                continue
            gs = np.zeros(yd.n_games, bool)
            gs[ids] = True
            t0 = time.time()
            res = A.apply_year(yd, vf, gs, era=era, plant=None if a.plant == "none" else a.plant, workers=a.workers,
                               node_batch=a.node_batch, null_twin=a.null_twin, pts_fn=pts_fn, log=lambda m: C.note(m, progress=False))
            st = res.pop("stats")
            st["shard"] = k
            st["nets"], st["net_train_fold"] = nets_used, nets_fold
            if a.pts_dir:
                st["pts_heads"] = {k: fold_info.get(os.path.join(a.pts_dir, f"{k}_pts.pt")) for k in ("draw", "ind", "deal")}
            st["game_folds"] = sorted(set(int(x) for x in gt["fold"][ids])) if "fold" in gt else []
            st["g_lo"], st["g_hi"] = int(ids[0]), int(ids[-1]) + 1
            tmp = p.with_suffix(".tmp.npz")
            np.savez(tmp, stats=json.dumps(st), games=ids.astype(np.int64), **res)
            os.replace(tmp, p)
            C.note(f"10_apply {a.tag} {name} 分片 {k}/{len(shards)}: 对局 {len(ids)}，摸牌节点 {st['nodes_draw']}，指示牌节点 {st['nodes_ind']}，"
                   f"配牌节点 {st['nodes_deal']}，丢掉的庄家第一摸 {st['first_dropped']}，调整的开局指示牌 {st['ind_adjusted']}，"
                   f"指定牌时期配牌节点 {st['deal_nodes_desig']}（去掉分配 {st['deal_perms_removed']}），内核异常小局 {st['kernel_bad_kyoku']}，"
                   f"用时 {time.time() - t0:.0f} 秒（等内核 {st['wait_for_kernel_seconds']} 秒）")
    C.note(f"10_apply {a.tag} 完成，用时 {time.time() - t_all:.0f} 秒")


if __name__ == "__main__":
    main()
