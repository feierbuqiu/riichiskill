"""MS-5：把 MS-4 的交叉微调网络（FT2 + PTS1）用在 A 通道（装作旧格式）或 B 通道（玉之间旧格式）的对局上，按（对局，槽）累计修正项。

用法（run.sh 10_apply.py ...）
  --channel A --tag A5 --fold-job F          A 通道：折 F 上训练的网络评价折 1 − F 的对局（交叉拟合）；--rooms 缺省全部 A 通道
  --channel B --tag B5 --tier p1|p2|p3 --net-fold F   B 通道：第 tier 档的对局里折号为 1 − F 的对局用折 F 的网络（B 的对局两折的网络都没见过，这里仍按 MS-4 的折号分开，
                                          使 A、B 两边的修正项构成方式完全相同）；--net-fold both = 两个折作业都做
  --shard N                                  每个分片的对局数（断点续跑以分片为单位：已有文件的分片跳过）
  --max-games N                              只处理前 N 个对局（小试验）
  --plant badcnt                             植入错误“他家手牌当作未见牌”（只算摸牌节点，不要孪生）
输出 ~/riichiskill/ms/runs/ms5/apply/<标签>_<名字>_f<网络折>_s<分片号>.npz
  A 通道保存全部 24 槽（含开杠之后、最后小局两个维度）；B 通道只保存“开杠之前”的槽（把最后小局维度合并），个数 cnt 含略去的开杠之后节点。
"""
import argparse
import json
import os
import time

import numpy as np
import torch

if os.environ.get("RS_GPU_FRACTION") and torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["RS_GPU_FRACTION"]))

from riichiskill.ms.luck import b5apply as BA
from riichiskill.ms.luck import b5common as C
from riichiskill.ms.luck import b5data as BD
from riichiskill.ms.luck import b5net as BN


def parse_rooms(txt):
    out = []
    for part in txt.split(","):
        room, yrs = part.split(":")
        lo, hi = (int(x) for x in yrs.split("-")) if "-" in yrs else (int(yrs), int(yrs))
        out += [(room, y) for y in range(lo, hi + 1)]
    return out


def tier_games(year: int, tier: str, keep: np.ndarray) -> np.ndarray:
    w = C.run_dir("work")
    p1 = np.load(w / f"p1_B_{year}.npy")
    p2 = np.load(w / f"p2_B_{year}.npy")
    if tier == "p1":
        g = p1
    elif tier == "p2":
        g = p2
    elif tier == "p3":
        m = keep.copy()
        m[p1] = False
        m[p2] = False
        g = np.flatnonzero(m)
    else:
        g = np.flatnonzero(keep)
    g = g[keep[g]]
    return np.sort(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="A", choices=["A", "B"])
    ap.add_argument("--tag", default="A5")
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    ap.add_argument("--years", default="2019-2024")
    ap.add_argument("--tier", default="all", choices=["p1", "p2", "p3", "all"])
    ap.add_argument("--fold-job", type=int, default=None, help="A 通道：网络训练折 F")
    ap.add_argument("--net-fold", default="both", help="B 通道：网络训练折 F（0、1 或 both）")
    ap.add_argument("--shard", type=int, default=20000)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--skip-games", type=int, default=0)
    ap.add_argument("--plant", default="none", choices=["none", "badcnt"])
    ap.add_argument("--mask-dora", action="store_true", help="A 通道：内核看不到杠宝牌指示牌（与旧格式一致）")
    ap.add_argument("--only-after-kan", action="store_true", help="只算开杠之后的摸牌节点（植入错误“开杠之后的节点照算”的对照）")
    ap.add_argument("--no-twin", action="store_true")
    ap.add_argument("--with-cells", action="store_true", help="植入错误的运行也做零假设孪生与节点格子检验（只算开杠之后的节点时，格子取开杠之后的节点）")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--node-batch", type=int, default=16384)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out_dir = C.run_dir("apply")
    plant = None if a.plant == "none" else a.plant
    twin = (not a.no_twin) and (plant is None or a.with_cells)
    cells_on = (plant is None and not a.only_after_kan) or a.with_cells
    cats = ("draw",) if (plant or a.only_after_kan) else ("deal", "ind", "draw")
    if a.only_after_kan:
        assert a.channel == "A" and a.mask_dora, "--only-after-kan 只用于 A 通道且需要 --mask-dora"
    if a.channel == "A":
        jobs = [(a.fold_job, parse_rooms(a.rooms))]
        assert a.fold_job in (0, 1), "A 通道必须给 --fold-job"
    else:
        folds = [0, 1] if a.net_fold == "both" else [int(a.net_fold)]
        lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
        jobs = [(F, [("jade", y) for y in range(lo, hi + 1)]) for F in folds]
    t_all = time.time()
    for F, rys in jobs:
        G = 1 - F                                                  # 折 F 上训练的网络评价折 G 的对局
        vf, pts_fn, fold_info = BN.load_fold_nets(F, {G} if a.channel == "A" else set())
        for room, year in rys:
            name = f"{room}-{year}" if a.channel == "A" else f"B-jade-{year}-{a.tier}"
            yd = BD.A5Year(room, year) if a.channel == "A" else BD.B5Year(year)
            if a.mask_dora:
                yd = BD.mask_dora(yd)
            gt = yd.gt
            if a.channel == "A":
                base = yd.use & (gt["fold"] == G)
                idx = np.flatnonzero(base)
                first_dropped = np.ones(yd.n_games, bool)                 # 装作旧格式：庄家第一摸一律当作已知
                deal_desig = gt["era"] == 0                               # 配牌权重：指定牌时期取指定牌权重，真实摸牌时期取均匀
            else:
                idx = tier_games(year, a.tier, gt["keep"])
                idx = idx[gt["fold"][idx] == G]
                first_dropped = np.ones(yd.n_games, bool)
                deal_desig = gt["era"] == 0
                assert (gt["era"][idx] == 0).all(), "B 通道应当全为指定牌时期"
            idx = idx[a.skip_games:]
            if a.max_games:
                idx = idx[:a.max_games]
            shards = [idx[i:i + a.shard] for i in range(0, len(idx), a.shard)]
            for k, ids in enumerate(shards):
                p = out_dir / f"{a.tag}_{name}_f{F}_s{k}.npz"
                if p.exists() and not a.force:
                    continue
                t0 = time.time()
                res = BA.apply_games(yd, vf, pts_fn, ids, first_dropped, deal_desig, plant=plant, eval_after_kan=(a.channel == "A"),
                                     twin=twin, cells=cells_on, cats=cats, workers=a.workers, cells_after=(a.only_after_kan and a.with_cells),
                                     node_batch=a.node_batch, only_after_kan=a.only_after_kan, log=lambda m: C.note(m, progress=False))
                st = res.pop("stats")
                st.update(shard=k, net_fold=F, net_files=fold_info, channel=a.channel, room=room, year=year, tag=a.tag, plant=a.plant)
                st["g_lo"], st["g_hi"] = int(ids[0]), int(ids[-1]) + 1
                acc = res.pop("acc")
                accT = res.pop("accT", None)
                if a.channel == "B":
                    ng = len(ids)
                    acc = acc.reshape(ng, 3, 2, 2, 2, C.NVAL)[:, :, :, 0].sum(axis=3)          # (ng,3,2,NVAL)：开杠之前，合并最后小局维度
                    if accT is not None:
                        accT = accT.reshape(ng, 3, 2, 2, 2, C.NVAL)[:, :, :, 0].sum(axis=3)
                save = dict(stats=json.dumps(st), acc=acc.astype(np.float32), cnt=res.pop("cnt").astype(np.int32), adj=res.pop("adj"), **res)
                if accT is not None:
                    save["accT"] = accT.astype(np.float32)
                tmp = p.with_suffix(".tmp.npz")
                np.savez(tmp, **save)
                os.replace(tmp, p)
                C.note(f"10_apply {a.tag} {name} 网络折{F} 分片 {k}/{len(shards)}: 对局 {len(ids)}，摸牌节点 {st['nodes_draw']}（开杠之后 {st['nodes_draw_after_kan']}），"
                       f"开局指示牌 {st['nodes_ind']}，配牌 {st['nodes_deal']}，内核异常小局 {st['kernel_bad_kyoku']}，"
                       f"用时 {time.time() - t0:.0f} 秒（等内核 {st['wait_for_kernel_seconds']} 秒）", progress=False)
            C.note(f"10_apply {a.tag} {name} 网络折{F}: {len(idx)} 个对局，{len(shards)} 个分片，累计用时 {time.time() - t_all:.0f} 秒", progress=False)
    C.note(f"10_apply {a.tag} 完成，用时 {time.time() - t_all:.0f} 秒", progress=False)


if __name__ == "__main__":
    main()
