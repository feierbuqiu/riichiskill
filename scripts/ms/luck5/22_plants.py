"""MS-5 第一步的植入错误三、四的分析，并与错误一、二（20_step1.py 已算）汇成一张表。

  错误三（他家手牌当作未见牌）：run_plants.sh 的 P3 分片（只含摸牌节点，错误的未见牌权重）。偏差 = 错误做法下摸牌项合计的分座位均值；方差比 = 用错误的摸牌项代替正确的摸牌项后的方差比。
  错误四（开杠之后的节点照算）：run_plants.sh 的 P4 分片（内核看不到杠宝牌指示牌 = 旧格式，只算开杠之后的摸牌节点）。偏差 = 开杠之后摸牌项合计的分座位均值；
    方差比 = 事先定的做法再加上这些节点后的方差比。
输出 results/ms5/step1/plants.csv（偏差）、plants_ratio.csv（方差比）。
"""
import csv
import sys
import time

import numpy as np

from riichiskill.ms.luck import b5analysis as AN
from riichiskill.ms.luck import b5common as C
from riichiskill.ms.luck import b5stats as S
from riichiskill.ms.luck import b5tests as T

OUT = C.results_dir("step1")
SCORINGS = ("jade", "throne", "rank")
LEN_KEYS = ("games", "game_id", "fold", "era", "pre_rank", "pre_pts", "rank0", "fpts", "n_kyoku", "cls", "ak", "wrong", "cnt", "clsT", "ura")
LABEL = {"P3": "植入错误三：他家手牌当作未见牌", "P4": "植入错误四：开杠之后的节点照算（旧格式：看不到杠宝牌指示牌）"}


def write_csv(name, header, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def subset(part: dict, idx: np.ndarray) -> dict:
    out = {k: v for k, v in part.items() if k not in LEN_KEYS}
    for k in LEN_KEYS:
        if k in part:
            out[k] = part[k][idx]
    return out


def shard_games(tag: str, room: str, year: int) -> int:
    return sum(len(np.load(f, allow_pickle=False)["games"]) for f in S.shard_files(tag, f"{room}-{year}"))


def ak_sums(acc: np.ndarray, g: int) -> np.ndarray:
    """开杠之后的摸牌节点（组 g）的合计 (ng,20)，两个“最后小局”槽相加。"""
    return acc[:, [C.slot_id(2, g, 1, 0), C.slot_id(2, g, 1, 1)]].sum(1)


def cell_compare(tag: str, parts: list, ref_parts: list | None, crows: list):
    """格子检验（MS-4 的 C1）：植入做法下的格子 z 分布（实际）与零假设孪生（按同一组概率另抽）并排；P3 另加 A5 里同一年的正确做法作参照。
    格子的 z 在零假设下应当是均值 0、标准差 1，|z|>3 的比例应当接近 0。"""
    label = LABEL[tag]
    for src_name, pp in (("植入做法", parts), ("正确做法（A5）", ref_parts)):
        if not pp:
            continue
        for r in T.cell_rows(pp):
            if r[0] == "A 通道全部" and r[1] == "两组合计" and r[2] == 200 and r[5] in ("摸牌",) and r[7] > 0:
                if src_name != "植入做法" and r[3] != "实际":
                    continue
                crows.append([label, src_name, r[3]] + r[4:])


def run_tag(tag: str, sc: dict, zrows: list, rrows: list, t0: float, crows: list):
    ry_list = [(room, year) for room, year in C.A_ROOM_YEARS if S.shard_files(tag, f"{room}-{year}")]
    if not ry_list:
        C.note(f"22_plants: 没有 {tag} 的分片，跳过", progress=False)
        return
    ntot = sum(shard_games(tag, *ry) for ry in ry_list)
    C.note(f"22_plants {tag}: {ntot:,} 个对局（{len(ry_list)} 个（房间，年份））", progress=False)
    bm = {s: {} for s in SCORINGS}
    mom = {s: {"ref": S.MomAcc(), "plant": S.MomAcc()} for s in SCORINGS}
    off = 0
    cell_parts, ref_cell_parts = [], []
    for room, year in ry_list:
        sh = S.load_shards(tag, f"{room}-{year}")
        cell_parts.append(dict(room=room, year=year, cells={k: v for k, v in sh.items() if k.startswith(("cell_", "sim_cell_"))}))
        part = AN.a_part(room, year)
        if tag == "P3":
            ref_cell_parts.append(dict(room=room, year=year, cells=part["cells"]))
        pos = np.searchsorted(part["games"], sh["games"])
        assert (part["games"][pos] == sh["games"]).all(), "植入分片的对局不在 A5 数据块里"
        sub = subset(part, pos)
        del part
        m = len(sub["games"])
        blk = S.block_ids(m, off, ntot)
        off += m
        acc = sh["acc"].astype(np.float64)
        accT = sh["accT"].astype(np.float64) if "accT" in sh else None
        for scoring in SCORINGS:
            w = C.SCORINGS[scoring]
            hp = C.HAS_PTS[scoring]
            Zref = AN.z_columns(sub, w, hp, sc)
            if tag == "P3":
                cs = S.class_sums(acc)
                sub2 = dict(sub)
                sub2["cls"] = sub["cls"].copy()
                sub2["cls"][:, 4:6] = cs[:, 4:6]                       # draw0、draw1 换成植入错误的结果
                Z2 = AN.z_columns(sub2, w, hp, sc)
                cols = {"摸牌·南四局之前": T.CLS_COLS["draw0"], "摸牌·南四局及以后": T.CLS_COLS["draw1"], "摸牌·两组合计": T.CLS_COLS["draw0"] + T.CLS_COLS["draw1"]}
                for nm, cc in cols.items():
                    xr = sum(Zref[..., S.CI[c]] for c in cc)
                    xp = sum(Z2[..., S.CI[c]] for c in cc)
                    for src, x in (("正确做法", xr), ("植入错误", xp)):
                        for seat in (-1, 0, 1, 2, 3):
                            bm[scoring].setdefault((nm, src, seat), T.BlockMean()).add(x if seat < 0 else x[:, seat], blk)
            else:
                R0, P0 = S.project(ak_sums(acc, 0), w, hp)
                R1, P1 = S.project(ak_sums(acc, 1), w, hp)
                x0, x1 = R0 + P0, R1 + P1
                srcs = {"开杠之后摸牌·南四局之前": [("植入错误", x0)], "开杠之后摸牌·南四局及以后": [("植入错误", x1)], "开杠之后摸牌·两组合计": [("植入错误", x0 + x1)]}
                if accT is not None:
                    T0, TP0 = S.project(ak_sums(accT, 0), w, hp)
                    T1, TP1 = S.project(ak_sums(accT, 1), w, hp)
                    srcs["开杠之后摸牌·南四局之前"].append(("零假设孪生", T0 + TP0))
                    srcs["开杠之后摸牌·南四局及以后"].append(("零假设孪生", T1 + TP1))
                    srcs["开杠之后摸牌·两组合计"].append(("零假设孪生", T0 + TP0 + T1 + TP1))
                for nm, col in (("开杠之后摸牌·南四局之前", "ak_draw0"), ("开杠之后摸牌·南四局及以后", "ak_draw1")):
                    srcs[nm].append(("全信息（A5）", Zref[..., S.CI[col]]))
                srcs["开杠之后摸牌·两组合计"].append(("全信息（A5）", Zref[..., S.CI["ak_draw0"]] + Zref[..., S.CI["ak_draw1"]]))
                for nm, lst in srcs.items():
                    for src, x in lst:
                        for seat in (-1, 0, 1, 2, 3):
                            bm[scoring].setdefault((nm, src, seat), T.BlockMean()).add(x if seat < 0 else x[:, seat], blk)
                Z2 = Zref.copy()
                Z2[..., S.CI["ak_draw0"]] = x0
                Z2[..., S.CI["ak_draw1"]] = x1
            mom[scoring]["ref"].add(Zref, blk)
            mom[scoring]["plant"].add(Z2, blk)
            del Zref, Z2
        del sh, sub, acc, accT
        C.note(f"22_plants {tag} {room}-{year}: 完成，用时 {time.time() - t0:.0f} 秒", progress=False)
    label = LABEL[tag]
    cell_compare(tag, cell_parts, ref_cell_parts if tag == "P3" else None, crows)
    for scoring in SCORINGS:
        hp = C.HAS_PTS[scoring]
        for (nm, src, seat), a in sorted(bm[scoring].items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            n, mean, se, z = a.result()
            zrows.append([label, C.SCORING_ZH[scoring], nm, src, "全部座位" if seat < 0 else f"起家座位 {seat}", int(n), mean, se, z])
        naive = S.coef_dict(S.naive_coef(hp, False))
        mr, mp = mom[scoring]["ref"], mom[scoring]["plant"]
        if tag == "P3":
            for lab, mm in (("事先定的做法（正确的摸牌项）", mr), ("事先定的做法，摸牌项换成植入错误的", mp)):
                r, s = S.ratio_u(mm, "Y", naive)
                rrows.append([label, C.SCORING_ZH[scoring], lab, ntot, r, s])
        else:
            a4 = dict(naive)
            a4["ak_draw0"] = 1.0
            a4b = dict(a4)
            a4b["ak_draw1"] = 1.0
            r, s = S.ratio_u(mr, "Y", naive)
            rrows.append([label, C.SCORING_ZH[scoring], "事先定的做法（开杠之后的节点不算）", ntot, r, s])
            r, s = S.ratio_u(mp, "Y", a4)
            rrows.append([label, C.SCORING_ZH[scoring], "再加上开杠之后的摸牌节点（南四局之前，系数 1，旧格式）", ntot, r, s])
            r, s = S.ratio_u(mp, "Y", a4b)
            rrows.append([label, C.SCORING_ZH[scoring], "再加上开杠之后的摸牌节点（两组，系数 1，旧格式）", ntot, r, s])
            r, s = S.ratio_u(mr, "Y", a4)
            rrows.append([label, C.SCORING_ZH[scoring], "对照：再加上开杠之后的摸牌节点（南四局之前，系数 1，全信息）", ntot, r, s])


def main():
    t0 = time.time()
    sc = AN.start_constants()
    zrows, rrows, crows = [], [], []
    for tag in ("P3", "P4"):
        run_tag(tag, sc, zrows, rrows, t0, crows)
    write_csv("plants.csv", ["错误", "计分", "量", "做法", "座位", "样本数", "均值", "块刀切标准误", "z"], zrows)
    write_csv("plants_ratio.csv", ["错误", "计分", "做法", "对局数", "方差比", "标准误"], rrows)
    write_csv("plants_cells.csv", ["错误", "做法", "来源", "标量", "节点种类", "角色", "格子数", "节点数", "z 的均值", "z 的标准差", "|z|>3 的比例", "最大 |z|"], crows)
    if crows and "--no-progress" not in sys.argv:
        lines = ["【第一步·植入错误三、四：节点格子检验（MS-4 的 C1；格子 ≥ 200 个节点；两组合计；摸牌节点；z 在零假设下均值 0、标准差 1）】",
                 "  错误                              做法            来源        标量            角色          格子数   节点数        z 均值    z 标准差   |z|>3 比例   最大|z|"]
        for r in crows:
            lines.append(f"  {r[0][:16]:<16s}  {r[1]:<12s}  {r[2]:<8s}  {r[3]:<12s}  {r[5]:<10s}  {r[6]:>5d}  {r[7]:>13,d}   {r[8]:+.3f}    {r[9]:.3f}      {r[10]:.4f}       {r[11]:.2f}")
        C.note("\n" + "\n".join(lines))
    if zrows and "--no-progress" not in sys.argv and "--progress-cells-only" not in sys.argv:
        lines = ["【第一步·植入错误三、四（A 通道；偏差 = 修正项合计的分座位均值，单位 = 该计分的得分；括号内为 z）】",
                 "  错误                         计分          量                         做法          座位 0              座位 1              座位 2              座位 3"]
        keys = []
        for r in zrows:
            k = (r[0], r[1], r[2], r[3])
            if k not in keys and r[2].endswith("两组合计"):
                keys.append(k)
        for k in keys:
            cells = {r[4]: r for r in zrows if (r[0], r[1], r[2], r[3]) == k}
            lines.append(f"  {k[0][:14]:<14s}  {k[1]:<8s}  {k[2]:<24s}  {k[3]:<10s}  " + "  ".join(f"{cells[f'起家座位 {s}'][6]:+.4f} ({cells[f'起家座位 {s}'][8]:+.1f})" for s in range(4)))
        lines.append("  方差比：")
        for r in rrows:
            lines.append(f"  {r[0][:14]:<14s}  {r[1]:<8s}  {r[2]:<60s}  {r[4]:.4f} ({r[5]:.4f})")
        C.note("\n" + "\n".join(lines))
    for r in rrows:
        print("  ", r[0][:8], r[1], r[2], f"ratio={r[4]:.4f}±{r[5]:.4f}")
    return zrows, rrows


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
