#!/usr/bin/env python
"""CORE-1 阶段二：把 ~/riichiskill/replay/checks/<年份>.npz/.json 汇总成 results/replay_checks/ 下的 CSV 与文字摘要。

输出：
  summary_by_year.csv          每年：对局数、通过数、出错数、事件数、各类随机节点数、每局平均、耗时与速度
  errors.csv                   全部出错明细（对局编号、小局序、事件下标、错误名）
  result_counts.csv            各年各种小局结果的个数
  flag_counts.csv              各年枪杠、岭上开花、海底河底、杠宝牌指示牌挪位、未配对杠的小局数
  abort_pending_riichi.csv     中途流局时“宣言立直但没有 reach_accepted”的座位：各年各流局类型 付/不付 1000 点的个数
  kan_dora_patterns.csv        mjai 里 dora 事件与杠、岭上摸牌、打牌的真实先后次序（各年与合计）
  calibration_cell_tile.csv    发牌均匀性校准：每个格子 × 每种牌（37）的 O、E、V、z（合计）
  calibration_cell.csv         每个格子的节点数与有效 z 个数
  calibration_cell_tile_by_year.csv  同上，按年份拆开
  tile37_overall.csv           37 种牌的总 O 与 E（全部节点）及按节点类别的拆分
  z_summary.csv                z 的均值、标准差、|z|>3、|z|>4 的个数与占比（合计、按节点类别、按年份）
格子 = 节点类别(5) × 自己的巡目段(1–3/4–6/7–9/10–12/13+) × 摸牌者状态(门清未立直/立直/有副露) × 其他家立直数(0/1/2+)，共 225。
z = (O − E) / sqrt(V)，E = Σp，V = Σp(1−p)；z 汇总只用 V ≥ VMIN 的“格子×牌”（V 太小时正态近似不成立）。
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

from riichiskill.replay import consts as C

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "replay_checks"
CHK = Path(os.path.expanduser("~/riichiskill/replay/checks"))
PROGRESS = ROOT / "progress" / "CORE-1.txt"
VMIN = 5.0
KIND_NAMES = ["open_dora", "draw", "rinshan", "kan_dora", "ura"]
SEG_NAMES = ["1-3", "4-6", "7-9", "10-12", "13+"]
PST_NAMES = ["closed_no_riichi", "riichi", "open_meld"]
NR_NAMES = ["0", "1", "2+"]
EV_NAME = {C.EV_TSUMO: "tsumo", C.EV_DAHAI: "dahai", C.EV_CHI: "chi", C.EV_PON: "pon", C.EV_DAIMINKAN: "daiminkan",
           C.EV_ANKAN: "ankan", C.EV_KAKAN: "kakan", C.EV_REACH: "reach", C.EV_REACH_ACCEPTED: "reach_accepted",
           C.EV_DORA: "dora", C.EV_HORA: "hora", C.EV_RYUKYOKU: "ryukyoku"}
TILE_NAMES = [__import__("riichiskill.tiles", fromlist=["MJAI_NAMES"]).MJAI_NAMES[i] for i in range(37)]


def cell_parts(cell: int):
    nr = cell % 3
    pst = (cell // 3) % 3
    seg = (cell // 9) % 5
    kind = cell // 45
    return kind, seg, pst, nr


def zscore(O, E, V):
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(V > 0, (O - E) / np.sqrt(V), np.nan)
    return z


def zsum(z, V, label, rows):
    ok = (V >= VMIN) & np.isfinite(z)
    zz = z[ok]
    n = int(ok.sum())
    if n == 0:
        rows.append([label, 0, "", "", 0, "", 0, ""])
        return
    n3 = int((np.abs(zz) > 3).sum())
    n4 = int((np.abs(zz) > 4).sum())
    rows.append([label, n, f"{zz.mean():.4f}", f"{zz.std(ddof=1):.4f}", n3, f"{n3 / n:.6f}", n4, f"{n4 / n:.7f}"])


def write_csv(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    years = sorted(int(Path(p).stem) for p in glob.glob(str(CHK / "*.json")))
    if not years:
        sys.exit("没有找到年份结果")
    js = {y: json.load(open(CHK / f"{y}.json", encoding="utf-8")) for y in years}
    npz = {y: dict(np.load(CHK / f"{y}.npz")) for y in years}

    # ---------------------------------------------------------------- summary_by_year
    rows = []
    tot = dict(games=0, ok=0, parse_err=0, engine_err=0, events=0, kyoku=0, melds=0, bytes=0, t_read=0.0,
               t_kernel=0.0, t_total=0.0)
    nc_tot = np.zeros(8, np.int64)
    for y in years:
        j, n = js[y], npz[y]
        nc = n["nc"]
        nc_tot += nc
        for k in tot:
            tot[k] += j[k]
        rows.append([y, j["games"], j["ok"], j["parse_err"], j["engine_err"], j["events"], j["kyoku"], j["melds"],
                     j["bytes"], *[int(v) for v in nc[:5]], int(nc[:5].sum()),
                     f"{nc[:5].sum() / j['games']:.2f}", f"{nc[C.NK_DRAW] / j['games']:.2f}",
                     f"{j['kyoku'] / j['games']:.3f}", f"{j['events'] / j['games']:.1f}",
                     f"{j['t_read']:.1f}", f"{j['t_kernel']:.1f}", f"{j['t_total']:.1f}",
                     f"{j['games'] / j['t_total']:.0f}", f"{j['events'] / j['t_total'] / 1e6:.2f}"])
    rows.append(["all", tot["games"], tot["ok"], tot["parse_err"], tot["engine_err"], tot["events"], tot["kyoku"],
                 tot["melds"], tot["bytes"], *[int(v) for v in nc_tot[:5]], int(nc_tot[:5].sum()),
                 f"{nc_tot[:5].sum() / tot['games']:.2f}", f"{nc_tot[C.NK_DRAW] / tot['games']:.2f}",
                 f"{tot['kyoku'] / tot['games']:.3f}", f"{tot['events'] / tot['games']:.1f}",
                 f"{tot['t_read']:.1f}", f"{tot['t_kernel']:.1f}", f"{tot['t_total']:.1f}",
                 f"{tot['games'] / tot['t_total']:.0f}", f"{tot['events'] / tot['t_total'] / 1e6:.2f}"])
    write_csv("summary_by_year.csv",
              ["year", "games", "ok", "parse_err", "engine_err", "events", "kyoku", "melds", "bytes_decompressed",
               "nodes_open_dora", "nodes_draw", "nodes_rinshan", "nodes_kan_dora", "nodes_ura", "nodes_total",
               "nodes_per_game", "draw_nodes_per_game", "kyoku_per_game", "events_per_game",
               "t_read_s", "t_kernel_s", "t_total_s_per_process", "games_per_s_per_process",
               "M_events_per_s_per_process"], rows)

    # ---------------------------------------------------------------- errors
    erows = []
    for y in years:
        for gid, k, ev, code, extra in js[y]["errors"]:
            erows.append([y, gid, k, ev, code, C.ERR_NAMES.get(code, str(code)), extra])
    write_csv("errors.csv", ["year", "game_id", "kyoku_index", "event_index", "code", "name", "detail"], erows)

    # ---------------------------------------------------------------- result / flags / abort / patterns
    res_rows = []
    for y in years:
        rc = npz[y]["result_counts"]
        res_rows.append([y] + [int(rc[i]) for i in range(len(C.RES_NAMES))])
    res_rows.append(["all"] + [int(sum(npz[y]["result_counts"][i] for y in years)) for i in range(len(C.RES_NAMES))])
    write_csv("result_counts.csv", ["year"] + C.RES_NAMES, res_rows)

    fl_rows = []
    for y in years:
        f, pf = npz[y]["flag_counts"], npz[y]["parse_flag_counts"]
        fl_rows.append([y, int(f[0]), int(f[1]), int(f[2]), int(pf[0]), int(pf[1])])
    fl_rows.append(["all"] + [int(sum(r[i] for r in fl_rows)) for i in range(1, 6)])
    write_csv("flag_counts.csv", ["year", "chankan", "rinshan_win", "haitei_houtei", "kan_dora_moved",
                                  "unmatched_kan"], fl_rows)

    ab_rows = []
    for y in years:
        a = npz[y]["abort_counts"]
        for r in range(len(C.RES_NAMES)):
            if a[r].sum():
                ab_rows.append([y, C.RES_NAMES[r], int(a[r, 0]), int(a[r, 1]), int(a[r, 2])])
    tot_ab = {}
    for row in ab_rows:
        t = tot_ab.setdefault(row[1], [0, 0, 0])
        for i in range(3):
            t[i] += row[2 + i]
    for name, t in sorted(tot_ab.items()):
        ab_rows.append(["all", name, *t])
    write_csv("abort_pending_riichi.csv", ["year", "abort_type", "seats_paid_1000", "seats_not_paid",
                                           "seats_unknown_last_kyoku"], ab_rows)

    pat_rows = []
    pat_all = sum(npz[y]["pat"] for y in years)
    for key in np.nonzero(pat_all)[0]:
        kt = int(key) & 3
        nb = (int(key) >> 2) & 3
        seq = int(key) >> 4
        types = [(seq >> (4 * j)) & 15 for j in range(3)]
        between = [EV_NAME.get(t, str(t)) for t in types[:nb if nb < 3 else 3] if t]
        pat_rows.append([["daiminkan", "ankan", "kakan"][kt], nb if nb < 3 else "3+", ">".join(between) or "(dora right after the kan)",
                         int(pat_all[key])] + [int(npz[y]["pat"][key]) for y in years])
    pat_rows.sort(key=lambda r: (r[0], -r[3]))
    write_csv("kan_dora_patterns.csv",
              ["kan_type", "events_between_kan_and_dora_in_mjai", "types_of_those_events(up_to_3)", "count_all"] +
              [f"count_{y}" for y in years], pat_rows)

    # ---------------------------------------------------------------- calibration
    acc_all = sum(npz[y]["acc"] for y in years)        # (3, 225, 37)
    ncell = N = C.N_CELL
    cell_rows, bycell_rows, byyear_rows = [], [], []
    O, E, V = acc_all
    Z = zscore(O, E, V)
    for cell in range(ncell):
        kind, seg, pst, nr = cell_parts(cell)
        nodes = int(O[cell].sum())
        nvalid = int(((V[cell] >= VMIN) & np.isfinite(Z[cell])).sum())
        bycell_rows.append([cell, KIND_NAMES[kind], SEG_NAMES[seg], PST_NAMES[pst], NR_NAMES[nr], nodes, nvalid])
        if nodes == 0:
            continue
        for t in range(37):
            if V[cell, t] > 0 or O[cell, t] > 0:
                cell_rows.append([cell, KIND_NAMES[kind], SEG_NAMES[seg], PST_NAMES[pst], NR_NAMES[nr], TILE_NAMES[t],
                                  int(O[cell, t]), f"{E[cell, t]:.4f}", f"{V[cell, t]:.4f}",
                                  "" if not np.isfinite(Z[cell, t]) else f"{Z[cell, t]:.4f}"])
    write_csv("calibration_cell_tile.csv", ["cell", "node_kind", "own_turn_segment", "drawer_state", "other_riichi",
                                            "tile", "O", "E", "V", "z"], cell_rows)
    write_csv("calibration_cell.csv", ["cell", "node_kind", "own_turn_segment", "drawer_state", "other_riichi",
                                       "nodes", "tiles_with_V_ge_5"], bycell_rows)
    for y in years:
        o, e, v = npz[y]["acc"]
        z = zscore(o, e, v)
        for cell in range(ncell):
            if o[cell].sum() == 0:
                continue
            kind, seg, pst, nr = cell_parts(cell)
            for t in range(37):
                if v[cell, t] > 0 or o[cell, t] > 0:
                    byyear_rows.append([y, cell, KIND_NAMES[kind], SEG_NAMES[seg], PST_NAMES[pst], NR_NAMES[nr],
                                        TILE_NAMES[t], int(o[cell, t]), f"{e[cell, t]:.4f}", f"{v[cell, t]:.4f}",
                                        "" if not np.isfinite(z[cell, t]) else f"{z[cell, t]:.4f}"])
    write_csv("calibration_cell_tile_by_year.csv", ["year", "cell", "node_kind", "own_turn_segment", "drawer_state",
                                                    "other_riichi", "tile", "O", "E", "V", "z"], byyear_rows)

    # 37 种牌总表
    t_rows = []
    for t in range(37):
        o, e, v = O[:, t].sum(), E[:, t].sum(), V[:, t].sum()
        row = [TILE_NAMES[t], int(o), f"{e:.2f}", f"{v:.2f}", f"{(o - e) / math.sqrt(v):.3f}" if v > 0 else "",
               f"{o / e:.6f}" if e > 0 else ""]
        for kind in range(5):
            sl = slice(kind * 45, kind * 45 + 45)
            ok_, ek, vk = O[sl, t].sum(), E[sl, t].sum(), V[sl, t].sum()
            row += [int(ok_), f"{ek:.2f}", f"{(ok_ - ek) / math.sqrt(vk):.3f}" if vk > 0 else ""]
        t_rows.append(row)
    write_csv("tile37_overall.csv", ["tile", "O", "E", "V", "z", "O_over_E"] +
              [f"{KIND_NAMES[k]}_{c}" for k in range(5) for c in ("O", "E", "z")], t_rows)

    # z 汇总
    zr = []
    zsum(Z, V, "all_years/all_kinds", zr)
    for kind in range(5):
        sl = slice(kind * 45, kind * 45 + 45)
        zsum(Z[sl], V[sl], f"all_years/{KIND_NAMES[kind]}", zr)
    for y in years:
        o, e, v = npz[y]["acc"]
        zsum(zscore(o, e, v), v, f"year_{y}/all_kinds", zr)
    zr.append(["expected_under_N(0,1)", "", "0", "1", "", f"{2 * (1 - 0.5 * (1 + math.erf(3 / math.sqrt(2)))):.6f}", "",
               f"{2 * (1 - 0.5 * (1 + math.erf(4 / math.sqrt(2)))):.7f}"])
    write_csv("z_summary.csv", ["group", "n_cell_tile_with_V_ge_5", "mean_z", "sd_z", "n_abs_z_gt_3", "share_abs_z_gt_3",
                                "n_abs_z_gt_4", "share_abs_z_gt_4"], zr)

    # ---------------------------------------------------------------- 终端摘要
    print("years", years)
    print("games", tot["games"], "ok", tot["ok"], "parse_err", tot["parse_err"], "engine_err", tot["engine_err"])
    print("events", tot["events"], "kyoku", tot["kyoku"], "nodes", int(nc_tot[:5].sum()), "per game",
          f"{nc_tot[:5].sum() / tot['games']:.2f}")
    print("per-kind nodes", dict(zip(KIND_NAMES, (int(v) for v in nc_tot[:5]))))
    print("sum t_total (cpu s)", f"{tot['t_total']:.0f}", "games/s/proc", f"{tot['games'] / tot['t_total']:.0f}",
          "M events/s/proc", f"{tot['events'] / tot['t_total'] / 1e6:.2f}")
    for r in zr:
        print(r)
    if PROGRESS.exists():
        for line in PROGRESS.read_text(encoding="utf-8", errors="replace").splitlines():
            if "总耗时" in line:
                print(line)


if __name__ == "__main__":
    main()
