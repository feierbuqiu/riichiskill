"""MS-4 第一步的汇总统计（对 A0 或任何同格式的标签）：写 results/ms4/*.csv。

用法（run.sh 30_stats.py ...）：--tag A0 [--ura-tag U0] [--rooms ...] [--suffix A0]
读取：导出表 corrections/<标签>_<房间>_<年份>.parquet（对局层面）、分片 apply/<标签>_<房间>-<年份>_s*.npz 与里宝文件 ura/<里宝标签>_<房间>-<年份>.npz（小局行层面）。
表：var_ratio（方差比，范围 × 计分 × 类别，β=1，100 块刀切 SE）、zero_mean_cells（C1，合计与按房间，实际与零假设孪生）、
    zero_mean_cells_by_era（C1 按庄家第一摸的两个时期）、game_level_by_seat（C2）、game_level_by_round（C3）、category_corr（C4）、
    adjacent_draw（C5）、apply_stats 与 ura_stats（节点数、排除数、模型与牌谱的符合率）。
"""
import argparse
import csv
import glob
import json

import numpy as np
import pyarrow.parquet as pq

from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import stats as S


def parse_rooms(txt):
    out = []
    for part in txt.split(","):
        room, yrs = part.split(":")
        lo, hi = (int(x) for x in yrs.split("-")) if "-" in yrs else (int(yrs), int(yrs))
        out += [(room, y) for y in range(lo, hi + 1)]
    return out


def write_csv(name, header, rows, out_dir=None):
    out_dir = out_dir or C.RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, (float, np.floating)) else x for x in r])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="A0")
    ap.add_argument("--ura-tag", default="U0")
    ap.add_argument("--rooms", default="throne:2019-2024,jade:2019-2020")
    ap.add_argument("--suffix", default=None)
    ap.add_argument("--apply-tags", default=None, help="分片标签（逗号分隔，缺省同 --tag）")
    ap.add_argument("--out-sub", default="", help="结果写到 results/ms4/<子目录>/（植入错误对照用 plants）")
    a = ap.parse_args()
    suf = a.suffix or a.tag
    out_dir = C.RESULTS / a.out_sub if a.out_sub else C.RESULTS
    ry = parse_rooms(a.rooms)
    exp_path = {(r, y): C.RUN / "corrections" / f"{a.tag}_{r}_{y}.parquet" for r, y in ry}
    ng = {k: pq.ParquetFile(p).metadata.num_rows // 4 for k, p in exp_path.items()}
    scopes = {}
    for r, y in ry:
        scopes[f"{r} {y}"] = [(r, y)]
    for room in ("throne", "jade"):
        ks = [k for k in ry if k[0] == room]
        if ks:
            scopes[f"{room} 合计"] = ks
    scopes["A 通道合计"] = list(ry)
    accs = {name: S.ScopeAcc(sum(ng[k] for k in ks)) for name, ks in scopes.items()}
    c2c4 = {n for n in ("throne 合计", "jade 合计", "A 通道合计") if n in scopes}
    # ---- 第一遍：对局层面
    for k in ry:
        d = S.read_export(exp_path[k])
        for name, ks in scopes.items():
            if k in ks:
                accs[name].add_year(d, want_c2=name in c2c4, want_c4=name in c2c4)
        C.note(f"30_stats {a.tag} 对局层面 {k}: {d['ng']} 个对局", progress=False)
    rows = []
    for name in scopes:
        rows += accs[name].variance_rows(name)
    write_csv(f"var_ratio_{suf}.csv", ["范围", "计分", "类别", "对局数", "原始方差", "方差比(β=1)", "刀切SE"], rows, out_dir)
    write_csv(f"game_level_by_seat_{suf}.csv", ["范围", "类别", "起家座位", "对局数", "均值(平均顺位尺度)", "标准误", "z"],
              [r for n in sorted(c2c4) for r in accs[n].seat_rows(n)], out_dir)
    write_csv(f"category_corr_{suf}.csv", ["范围", "类别1", "类别2", "相关系数", "刀切SE", "z"],
              [r for n in sorted(c2c4) for r in accs[n].corr_rows(n)], out_dir)
    C.note(f"30_stats {a.tag}: 对局层面表已写")
    # ---- 第二遍：小局行层面
    year_rows = {}
    apply_rows, ura_rows = [], []
    for room, year in ry:
        name = C.ry_name(room, year)
        yd = D.MsYear(room, year, need_feats=False)
        ks = D.kyoku_state_arrays(yd.yc)
        ridx_all = np.clip(ks["bakaze"].astype(np.int64) * 4 + ks["kyoku"].astype(np.int64) - 1, 0, 15)
        u = np.load(C.RUN / "ura" / f"{a.ura_tag}_{name}.npz")
        ur, uL, uref, unrc = u["rows"].astype(np.int64), u["L"], u["ref"].astype(np.int64), u["nrc"].astype(np.int64)
        ust = json.loads(str(u["stats"]))
        ura_rows.append([room, year] + [ust.get(k, 0) for k in URA_KEYS])
        ra = S.RowAcc()
        sh_rows = []
        files = []
        for tg in (a.apply_tags or a.tag).split(","):
            files += sorted(glob.glob(str(C.RUN / "apply" / f"{tg}_{name}_s*.npz")), key=lambda f: int(f.rsplit("_s", 1)[1][:-4]))
        agg = {}
        for f in files:
            z = np.load(f, allow_pickle=False)
            z = {k: z[k] for k in z.files}
            st = json.loads(str(z["stats"]))
            for kk in APPLY_KEYS:
                agg[kk] = agg.get(kk, 0) + int(st.get(kk, 0))
            rws = z["rows"].astype(np.int64)
            sh_rows.append(rws)
            pos = np.minimum(np.searchsorted(ur, rws), max(len(ur) - 1, 0))
            hit = (ur[pos] == rws) if len(ur) else np.zeros(len(rws), bool)
            uL_row = np.zeros((len(rws), 4, 4), np.float32)
            uL_row[hit] = uL[pos[hit]]
            ra.add_shard(z, ridx_all[rws], uL_row)
        allr = np.concatenate(sh_rows) if sh_rows else np.zeros(0, np.int64)
        m = np.isin(ur, allr)
        ra.add_ura_cells(uL[m], uref[m], unrc[m], ridx_all[ur[m]])
        year_rows[(room, year)] = ra
        apply_rows.append([room, year] + [agg.get(k, 0) for k in APPLY_KEYS])
        C.note(f"30_stats {a.tag} 小局层面 {name}: 小局行 {ra.n_rows}", progress=False)
    write_csv(f"apply_stats_{suf}.csv", ["房间", "年份"] + APPLY_KEYS, apply_rows, out_dir)
    write_csv(f"ura_stats_{suf}.csv", ["房间", "年份"] + URA_KEYS, ura_rows, out_dir)
    rscopes = {}
    for room in ("throne", "jade"):
        ks = [k for k in ry if k[0] == room]
        if ks:
            rscopes[f"{room} 合计"] = ks
    rscopes["A 通道合计"] = list(ry)
    racc = {}
    for name, ks in rscopes.items():
        ra = S.RowAcc()
        for k in ks:
            ra.merge(year_rows[k])
        racc[name] = ra
    zrows, erows, rrows, arows = [], [], [], []
    for name, ra in racc.items():
        zrows += ra.cell_rows(name, ra.cells, ra.cells_sim, use_ura=True)
        for e, lab in ((0, "e0 庄家第一摸为转换工具指定牌（2023-05-24 之前）"), (1, "e1 庄家第一摸为真实摸牌")):
            if ra.cells_e[e] is not None:
                erows += ra.cell_rows(f"{name} / {lab}", ra.cells_e[e], ra.cells_sim_e[e], use_ura=False)
        rrows += ra.round_rows(name)
        arows.append(ra.adj_row(name))
    hdr = ["范围", "格子最小节点数", "来源", "标量", "节点种类", "角色", "格子数", "节点数", "z均值", "z标准差", "|z|>3占比", "最大|z|"]
    write_csv(f"zero_mean_cells_{suf}.csv", hdr, zrows, out_dir)
    write_csv(f"zero_mean_cells_by_era_{suf}.csv", hdr, erows, out_dir)
    write_csv(f"game_level_by_round_{suf}.csv", ["范围", "类别", "局序", "座位", "小局数", "均值", "标准误", "z"], rrows, out_dir)
    write_csv(f"adjacent_draw_{suf}.csv", ["范围", "相邻摸牌节点对数", "乘积均值", "z"], arows, out_dir)
    C.note(f"30_stats {a.tag}: 完成")


APPLY_KEYS = ["games", "nodes_draw", "nodes_ind", "nodes_deal", "first_dropped", "ind_adjusted", "deal_nodes_desig", "deal_perms_removed",
              "kernel_bad_kyoku", "overflow"]
URA_KEYS = ["games", "candidates", "triple_ron_skipped", "jobs", "ok_rows", "delta_equals_real", "actual_state_equals_real",
            "actual_state_differs", "yakuman_skipped", "model_fail_skipped", "unseen_lt_k", "not_in_support", "exception",
            "kernel_not_ok", "hand_not_ok", "nhora_mismatch", "riichi_flag_mismatch", "no_riichi_winner", "k_mismatch", "ura_tiles_bad",
            "winner_order_mismatch"]

if __name__ == "__main__":
    main()
