"""MS-4 里宝模块的两步检验（天凤，因为天凤的目录库有每个和了的真实牌型与番符）：
  1 和了时桌面还原（hora_state.py）：和了者座位、门内牌（type37 计数）、14 枚牌的 type34 计数与目录库逐行比较；
  2 固定番符模型（winmodel.py）：模型的 (不含里宝的番数, 符) 与目录库的 (番数 − 里宝番数, 符) 比较，按是否立直、是否副露分开报告；
  比较两种“暗杠是否打断一发”的取法（目录库的番数里含一发，所以能区分）。
用法：run.sh 12_hora_check.py --year 2023 --games 6000
"""
import argparse
import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from riichiskill.luck import common as LC
from riichiskill.luck2.prep import YearData
from riichiskill.ms.luck import common as C
from riichiskill.ms.luck import hora_state as HS
from riichiskill.ms.luck import winmodel as WM
from riichiskill.replay import consts as RC
from riichiskill.scoring.ura import hand_counts34

COLS = ["game_id", "kyoku", "seq", "dealer", "winner", "loser", "is_tsumo", "fu", "han", "han_ura", "yakuman_ids", "riichi",
        "dora_ind_t37", "hand_t37", "meld_codes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2023)
    ap.add_argument("--games", type=int, default=6000)
    a = ap.parse_args()
    res_all = check(a.year, a.games)
    out = C.RUN / "logs" / f"12_hora_check_{a.year}.json"
    out.write_text(json.dumps(res_all, ensure_ascii=False, indent=1))


def check(year: int, n: int, variants=(True, False), verbose: bool = True) -> dict:
    """天凤 year 年前 n 个对局的和了者桌面还原与固定番符模型对目录库的核对；返回 {取法: 统计}。"""
    yd = YearData(year, need_feats=False)
    g = yd.g
    e_lo, e_hi = int(g["ev_lo"][0]), int(g["ev_hi"][n - 1])
    m_lo, m_hi = int(g["meld_lo"][0]), int(g["meld_hi"][n - 1])
    k_lo, k_hi = int(g["kyoku_lo"][0]), int(g["kyoku_hi"][n - 1])
    ev = np.ascontiguousarray(np.array(yd.yc.events[e_lo:e_hi]))
    meld = np.ascontiguousarray(np.array(yd.yc.melds[m_lo:m_hi]))
    kh = yd.yc.kyoku_headers(k_lo, k_hi).astype(np.int32)
    kh[:, RC.KH_EV_LO] -= e_lo
    kh[:, RC.KH_EV_HI] -= e_lo
    kh[:, RC.KH_MELD_LO] -= m_lo
    kh[:, RC.KH_MELD_HI] -= m_lo
    t = pq.read_table(LC.CATALOG / "hora" / f"{year}.parquet", columns=COLS)
    gp = pc.fill_null(pc.index_in(t["game_id"], value_set=pa.array(yd.yc.game_ids[:n], pa.string())), -1).to_numpy()
    kyoku = t["kyoku"].to_numpy().astype(np.int64)
    gp0 = np.where(gp >= 0, gp, 0)
    keep = yd.gt["keep"]
    ok = (gp >= 0) & keep[gp0] & (kyoku < yd.cnt[gp0])
    krow = np.where(ok, g["kyoku_lo"][gp0] + kyoku, -1)
    idx = np.nonzero(ok)[0]
    order = np.lexsort((t["seq"].to_numpy()[idx], krow[idx]))
    idx = idx[order]
    sub = t.take(pa.array(idx)).to_pydict()
    kr = krow[idx]
    ks_u, first = np.unique(kr, return_index=True)
    pos_in = np.arange(len(kr)) - first[np.searchsorted(ks_u, kr)]
    if verbose:
        print(f"年份 {year} 前 {n} 个对局：目录库和了行 {len(idx)}，有和了的小局 {len(ks_u)}")
    res_all = {}
    for variant in variants:
        o = HS.run_hora_states(ev, meld, kh, ks_u - k_lo, ankan_breaks=variant)
        q = np.searchsorted(ks_u, kr)
        st = dict(rows=len(kr), kernel_ok=0, winner_ok=0, hand37_ok=0, hand34_ok=0, n_ok=0, model_ok=0, model_fail=0,
                  model_yakuman=0, yakuman_cat=0, han_ok=0, fu_ok=0, both_ok=0, nonyk_rows=0)
        by = {}
        bad_examples = []
        for r in range(len(kr)):
            qq, pp = int(q[r]), int(pos_in[r])
            if pp >= 2:
                continue
            if o["ok"][qq]:
                st["kernel_ok"] += 1
            if pp < o["n"][qq] and o["seat"][qq, pp] == sub["winner"][r]:
                st["winner_ok"] += 1
            else:
                continue
            h37 = np.zeros(37, np.int64)
            for c in sub["hand_t37"][r]:
                h37[c] += 1
            if (o["hand"][qq, pp].astype(np.int64) == h37).all():
                st["hand37_ok"] += 1
            nm = int(o["nmeld"][qq, pp])
            h34a = hand_counts34(sub["hand_t37"][r], sub["meld_codes"][r])
            h34b = WM.hand34_of(o["hand"][qq, pp], o["meld"][qq, pp], nm)
            if list(h34a) == list(h34b):
                st["hand34_ok"] += 1
            yk = len(sub["yakuman_ids"][r]) > 0
            fl = int(o["flags"][qq, pp])
            s, han0, fu = WM.evaluate_winner(o["hand"][qq, pp], o["meld"][qq, pp], nm, int(o["win"][qq, pp]), fl, int(o["seat"][qq, pp]),
                                             int(sub["dealer"][r]), int(kh[ks_u[qq] - k_lo, RC.KH_BAKAZE]),
                                             o["dora"][qq, :int(o["nd"][qq])])
            if yk:
                st["yakuman_cat"] += 1
                if s == WM.ST_YAKUMAN:
                    st["model_yakuman"] += 1
                continue
            st["nonyk_rows"] += 1
            if s == WM.ST_YAKUMAN:
                st["model_yakuman"] += 1
                continue
            if s != WM.ST_OK:
                st["model_fail"] += 1
                continue
            st["model_ok"] += 1
            h_ok = han0 == sub["han"][r] - sub["han_ura"][r]
            f_ok = fu == sub["fu"][r]
            st["han_ok"] += int(h_ok)
            st["fu_ok"] += int(f_ok)
            st["both_ok"] += int(h_ok and f_ok)
            key = ("riichi" if sub["riichi"][r] else "非立直") + ("/副露" if nm and any(o["meld"][qq, pp, i, 0] != 4 for i in range(nm)) else "/门清")
            b = by.setdefault(key, [0, 0])
            b[0] += 1
            b[1] += int(h_ok and f_ok)
            if not (h_ok and f_ok) and len(bad_examples) < 8:
                bad_examples.append(dict(game=sub["game_id"][r], kyoku=int(kyoku_of(sub, r)), model=(han0, fu),
                                         cat=(sub["han"][r] - sub["han_ura"][r], sub["fu"][r]), flags=fl, nmeld=nm))
        st["by_class_rows_and_both_ok"] = by
        res_all["ankan_breaks" if variant else "ankan_keeps"] = st
        if verbose:
            print("ankan 打断一发" if variant else "ankan 不打断一发", json.dumps(st, ensure_ascii=False))
            print("  不一致样例", bad_examples[:5])
    return res_all


def kyoku_of(sub, r):
    return sub["kyoku"][r]


if __name__ == "__main__":
    main()
