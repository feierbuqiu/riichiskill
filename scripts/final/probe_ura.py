# -*- coding: utf-8 -*-
"""里宝与和了者手牌的关系：全部有立直和了的小局（不只最后一局），实际里宝番数与“从未见牌均匀抽取”的预测比较。
未见牌与第一阶段的里宝修正相同（全视野，减去 dora 事件翻开的指示牌）。按里宝指示牌与开局宝牌指示牌的关系分组。只打印计数。"""
import sys

import numpy as np

from riichiskill.ms.final import reconstruct as R
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import hora_state as HS
from riichiskill.ms.luck import winmodel as WM
from riichiskill.replay import consts as RC
from riichiskill.scoring.ura import DORA_OF_T37
from riichiskill.tiles import to34

room = sys.argv[1] if len(sys.argv) > 1 else "throne"
year = int(sys.argv[2]) if len(sys.argv) > 2 else 2024
G = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
yd = D.MsYear(room, year, need_feats=False)
g = yd.g
tot = dict(n=0, act=0.0, pred=0.0, same_act=0.0, same_pred=0.0, other_act=0.0, other_pred=0.0,
           eq_ind_act=0, eq_ind_pred=0.0, hit_act=0, hit_pred=0.0)
for gi0 in range(0, G, 2000):
    gi1 = min(G, gi0 + 2000)
    e_lo, e_hi = int(g["ev_lo"][gi0]), int(g["ev_hi"][gi1 - 1])
    m_lo, m_hi = int(g["meld_lo"][gi0]), int(g["meld_hi"][gi1 - 1])
    k_lo, k_hi = int(g["kyoku_lo"][gi0]), int(g["kyoku_hi"][gi1 - 1])
    ev = np.ascontiguousarray(np.array(yd.yc.events[e_lo:e_hi]))
    meld = np.ascontiguousarray(np.array(yd.yc.melds[m_lo:m_hi]))
    kh = yd.yc.kyoku_headers(k_lo, k_hi).astype(np.int32)
    kh[:, RC.KH_EV_LO] -= e_lo
    kh[:, RC.KH_EV_HI] -= e_lo
    kh[:, RC.KH_MELD_LO] -= m_lo
    kh[:, RC.KH_MELD_HI] -= m_lo
    rows = np.flatnonzero(np.isin(kh[:, RC.KH_RESULT], R.WIN_CODES) & (kh[:, RC.KH_NHORA] == 1))
    hs = HS.run_hora_states(ev, meld, kh, rows)
    for j, r in enumerate(rows):
        if not hs["ok"][j] or not (hs["flags"][j, 0] & HS.F_RIICHI):
            continue
        row = kh[r]
        nu = int(row[RC.KH_H1 + RC.H_NURA])
        ura = [int(u) for u in row[RC.KH_H1 + RC.H_URA: RC.KH_H1 + RC.H_URA + nu]]
        if nu < 1:
            continue
        lo = int(row[RC.KH_EV_LO])
        evk = ev[lo:int(row[RC.KH_EV_HI])]
        first_hora = lo + int(np.flatnonzero(evk[:, 0] == RC.EV_HORA)[0])
        unseen = R.unseen_counts(ev, lo, first_hora, row, with_dora_events=True)
        N = unseen.sum()
        h = WM.hand34_of(hs["hand"][j, 0], hs["meld"][j, 0], int(hs["nmeld"][j, 0]))
        ind0 = int(row[RC.KH_DORA])
        d0 = DORA_OF_T37[ind0]
        mu = sum(int(unseen[t]) * h[DORA_OF_T37[t]] for t in range(37)) / N
        mu_same = sum(int(unseen[t]) * h[DORA_OF_T37[t]] for t in range(37) if DORA_OF_T37[t] == d0) / N
        tot["n"] += 1
        tot["act"] += sum(h[DORA_OF_T37[u]] for u in ura)
        tot["pred"] += nu * mu
        tot["same_act"] += sum(h[DORA_OF_T37[u]] for u in ura if DORA_OF_T37[u] == d0)
        tot["same_pred"] += nu * mu_same
        tot["other_act"] += sum(h[DORA_OF_T37[u]] for u in ura if DORA_OF_T37[u] != d0)
        tot["other_pred"] += nu * (mu - mu_same)
        tot["eq_ind_act"] += int(to34(ura[0]) == to34(ind0))
        tot["eq_ind_pred"] += sum(int(unseen[t]) for t in range(37) if to34(t) == to34(ind0)) / N
        tot["hit_act"] += int(h[DORA_OF_T37[ura[0]]] > 0)
        tot["hit_pred"] += sum(int(unseen[t]) for t in range(37) if h[DORA_OF_T37[t]] > 0) / N
n = tot["n"]
print(f"{room} {year} games 0-{G}: riichi single wins {n}")
print(f"  ura han in winner's hand: actual {tot['act'] / n:.4f} predicted {tot['pred'] / n:.4f}")
print(f"    ura dora == open dora: actual {tot['same_act'] / n:.4f} predicted {tot['same_pred'] / n:.4f}")
print(f"    other ura dora       : actual {tot['other_act'] / n:.4f} predicted {tot['other_pred'] / n:.4f}")
print(f"  first ura indicator same type as open indicator: actual {tot['eq_ind_act'] / n:.4f} predicted {tot['eq_ind_pred'] / n:.4f}")
print(f"  first ura indicator points to a tile the winner holds: actual {tot['hit_act'] / n:.4f} predicted {tot['hit_pred'] / n:.4f}")
