# -*- coding: utf-8 -*-
"""MS-FINAL：杠宝牌指示牌的倾斜参数。在新格式对局（A 通道）里每个对局最后一局以外的全部和了上估计（最后一局留作检验）。
对每个开杠之后和了的（非役满）和了者、每一张杠宝牌指示牌：未见牌按“指示牌所指宝牌在和了者手里的枚数 k”归成 5 组，
计数 c_0..c_4（和了时的全视野未见牌，杠宝牌指示牌留在里面，与旧格式相同），实际指示牌所在的组 k_obs。
模型 P(组 k) ∝ c_k · exp(θ k)；θ = 0 就是均匀抽取。分“和了前还能调整手牌”（没有立直，或立直在翻开之后）与“已经立直”两类各估一个 θ，
并按房间分开估，看是否稳定。输出 results/ms_final/kan_tilt.json 与 kan_tilt_fit.csv（只有汇总）。"""
import csv
import json
import multiprocessing as mp
import os
import shutil

import numpy as np
from scipy.optimize import minimize_scalar

from riichiskill.ms.final import reconstruct as R
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import hora_state as HS
from riichiskill.ms.luck import winmodel as WM
from riichiskill.replay import consts as RC
from riichiskill.scoring.ura import DORA_OF_T37

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "ms_final")
_YD = None


def _work(rng):
    a, b = rng
    yd = _YD
    g = yd.g
    keep = yd.gt["keep"]
    e_lo, e_hi = int(g["ev_lo"][a]), int(g["ev_hi"][b - 1])
    m_lo, m_hi = int(g["meld_lo"][a]), int(g["meld_hi"][b - 1])
    k_lo, k_hi = int(g["kyoku_lo"][a]), int(g["kyoku_hi"][b - 1])
    ev = np.ascontiguousarray(np.array(yd.yc.events[e_lo:e_hi]))
    meld = np.ascontiguousarray(np.array(yd.yc.melds[m_lo:m_hi]))
    kh = yd.yc.kyoku_headers(k_lo, k_hi).astype(np.int32)
    kh[:, RC.KH_EV_LO] -= e_lo
    kh[:, RC.KH_EV_HI] -= e_lo
    kh[:, RC.KH_MELD_LO] -= m_lo
    kh[:, RC.KH_MELD_HI] -= m_lo
    last = set((g["kyoku_hi"][a:b].astype(np.int64) - 1 - k_lo).tolist())
    gk = np.repeat(np.arange(a, b), (g["kyoku_hi"][a:b] - g["kyoku_lo"][a:b]).astype(np.int64))
    cand = np.flatnonzero(np.isin(kh[:, RC.KH_RESULT], R.WIN_CODES) & (kh[:, RC.KH_NKAN] > 0) & keep[gk])
    cand = np.array([r for r in cand if r not in last], np.int64)
    rows = []
    if not len(cand):
        return rows
    hs = HS.run_hora_states(ev, meld, kh, cand)
    for j, r in enumerate(cand):
        if not hs["ok"][j]:
            continue
        row = kh[r]
        lo, hi = int(row[RC.KH_EV_LO]), int(row[RC.KH_EV_HI])
        evk = ev[lo:hi]
        first_hora = lo + int(np.flatnonzero(evk[:, 0] == RC.EV_HORA)[0])
        m_kan, first_rev = R.kan_dora_revealed(ev, lo, first_hora, with_first=True)
        nd = int(hs["nd"][j])
        if m_kan < 1 or nd - 1 != m_kan:
            continue
        unseen = R.unseen_counts(ev, lo, first_hora, row, with_dora_events=False)
        if (unseen < 0).any():
            continue
        nh = int(hs["n"][j])
        wseat = [int(hs["seat"][j, p]) for p in range(nh)]
        grp = R.winner_tilt_groups(ev, lo, first_hora, first_rev, wseat)
        inds = [int(x) for x in hs["dora"][j, 1:nd]]
        for p in range(nh):
            st, _, _, _ = R.evaluate(hs["hand"][j, p], hs["meld"][j, p], int(hs["nmeld"][j, p]), int(hs["win"][j, p]), int(hs["flags"][j, p]),
                                     wseat[p], int(row[RC.KH_OYA]), int(row[RC.KH_BAKAZE]), [int(row[RC.KH_DORA])])
            if st != WM.ST_OK:
                continue
            h = WM.hand34_of(hs["hand"][j, p], hs["meld"][j, p], int(hs["nmeld"][j, p]))
            c = [0] * 5
            for t in range(37):
                if unseen[t] > 0:
                    c[min(4, h[DORA_OF_T37[t]])] += int(unseen[t])
            for t in inds:
                rows.append((c[0], c[1], c[2], c[3], c[4], min(4, h[DORA_OF_T37[t]]), grp[p], int(bool(hs["flags"][j, p] & HS.F_RIICHI))))
    return rows


def collect(room: str, year: int, procs: int = 10) -> np.ndarray:
    global _YD
    _YD = D.MsYear(room, year, need_feats=False)
    n = _YD.n_games
    ranges = [(a, min(n, a + 2000)) for a in range(0, n, 2000)]
    out = []
    with mp.get_context("fork").Pool(procs) as pool:
        for rows in pool.imap_unordered(_work, ranges):
            out.extend(rows)
    return np.array(out, np.int64).reshape(-1, 8)


def fit(X: np.ndarray) -> dict:
    c = X[:, :5].astype(np.float64)
    k = X[:, 5].astype(np.float64)
    ks = np.arange(5, dtype=np.float64)

    def nll(th):
        return -(th * k - np.log((c * np.exp(th * ks)).sum(1))).sum()

    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    th = float(r.x)
    p = c * np.exp(th * ks)
    p /= p.sum(1, keepdims=True)
    m = (p * ks).sum(1)
    v = (p * ks ** 2).sum(1) - m ** 2
    se = float(1.0 / np.sqrt(v.sum()))
    p0 = c / c.sum(1, keepdims=True)
    return dict(n=int(len(X)), theta=th, se=se, mean_k_actual=float(k.mean()), mean_k_uniform=float((p0 * ks).sum(1).mean()),
                mean_k_tilted=float(m.mean()))


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = {}
    for room, years in (("throne", range(2019, 2025)), ("jade", (2019, 2020))):
        parts[room] = np.concatenate([collect(room, y) for y in years])
    rows = []
    for room in ("throne", "jade", "all"):
        X = parts[room] if room != "all" else np.concatenate([parts["throne"], parts["jade"]])
        for gcode, gname in R.TILT_GROUP_NAMES.items():
            m = X[:, 6] == gcode
            if m.any():
                rows.append(dict(room=room, group=gname, **fit(X[m])))
    with open(os.path.join(OUT, "kan_tilt_fit.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    by = {room: {r["group"]: r for r in rows if r["room"] == room} for room in ("throne", "jade", "all")}
    tilt = dict(theta={room: {g: by[room][g]["theta"] for g in by[room]} for room in by},
                se={room: {g: by[room][g]["se"] for g in by[room]} for room in by},
                n={room: {g: by[room][g]["n"] for g in by[room]} for room in by},
                groups="free 没有立直；riichi_after 立直成立在第一张杠宝牌指示牌翻开之后；riichi_before 立直成立在翻开之前",
                use="每个房间的对局用本房间估出的 θ（玉之间旧格式用玉之间新格式对局估出的 θ）",
                source="新格式对局（王座之间 2019–2024、玉之间 2019–2020）最后一局以外的全部开杠后和了，每张杠宝牌指示牌一个观测；scripts/final/fit_kan_tilt.py")
    tilt_path = os.path.join(OUT, "kan_tilt.json")
    with open(tilt_path, "w", encoding="utf-8") as f:
        json.dump(tilt, f, ensure_ascii=False, indent=1)
    # 软件包里也放一份（reconstruct.load_kan_tilt 默认读它），与结果目录里的逐字节相同
    shutil.copyfile(tilt_path, os.path.join(os.path.dirname(os.path.abspath(R.__file__)), "kan_tilt.json"))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
