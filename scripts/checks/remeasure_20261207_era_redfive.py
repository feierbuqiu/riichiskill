# -*- coding: utf-8 -*-
"""外部审阅（2026-12-07）后的实测：雀魂两处实现修正对开发期结果的影响。

  1. 庄家第一摸的时期：旧规则按整局所有小局的牌判定（fine.kyoku_eras），新规则只按对局日期判定（fine.era_of_game_id），
     2023-05-24 当天的对局整局不用。
  2. 赤五与普通五并列：指定牌是五、四副手牌里有同花色红黑不同的五时，配牌节点停用（apply.deal_ambiguous）。

做法：从恢复的原始牌谱重建重放缓存与派生特征之后，对每个受影响的对局，用当时冻结的网络（MS-4 的 FT2 与 PTS1，交叉拟合：
折 G 的对局用折 1 − G 上训练的网络）在同一个环境里各算一遍“旧规则”和“新规则”的修正项，两者之差就是修正带来的变化；
把差值加到当时导出的修正表上（A 通道 A1_<房间>_<年份>、B 通道 B1_jade_<年份>），切换当天的对局从表里去掉，
再重算方差比、各类均值与 z、类别间相关、账号内方差。网络与系数一律不重新训练、不重新估计。

输出 results/remeasure_20261207/：counts.csv（受影响的对局与小局数）、effect_A.csv、effect_B.csv（新旧指标并列）、
delta_check.csv（不该变的类别的最大差，检查两次计算在同一环境里是否一致）。只有汇总，没有任何账号或对局编号。
用法（WSL）：python -B scripts/checks/remeasure_20261207_era_redfive.py [--part A|B|all]"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import polars as pl

from riichiskill.ms.luck import apply as A
from riichiskill.ms.luck import b5apply as BA
from riichiskill.ms.luck import b5common as C5
from riichiskill.ms.luck import b5data as BD
from riichiskill.ms.luck import b5net as BN
from riichiskill.ms.luck import common as C4
from riichiskill.ms.luck import data as D
from riichiskill.ms.luck import nets as N
from riichiskill.ms.luck import ptshead as PH
from riichiskill.ms.replay import fine as F
from riichiskill.replay import consts as RC

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "remeasure_20261207"
LOG = ROOT / "progress" / "REMEASURE-20261207.txt"
W = {"throne": np.array([135.0, 65.0, -5.0, -240.0]), "jade": np.array([125.0, 60.0, -5.0, -195.0])}
CATS_A = ("start", "deal", "ind", "draw", "ura")
CLS_B = ("deal0", "deal1", "ind0", "ind1", "draw0", "draw1")
A_YEARS = [("throne", y) for y in range(2019, 2025)] + [("jade", 2019), ("jade", 2020)]
B_YEARS = list(range(2019, 2025))


def note(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------- 旧规则的时期（与 2026-12-07 以前的 data.game_eras 逐句相同） ----------
def old_game_eras(yc, batch_games=60000):
    g = yc.g
    n = yc.n_games
    out = np.ones(n, np.int8)
    for a in range(0, n, batch_games):
        b = min(a + batch_games, n)
        klo, khi = g["kyoku_lo"][a:b].astype(np.int64), g["kyoku_hi"][a:b].astype(np.int64)
        if khi[-1] <= klo[0]:
            continue
        k0 = int(klo[0])
        kh = yc.kyoku_headers(k0, int(khi[-1]))
        kera, _, _ = F.kyoku_eras(kh, yc.events, klo - k0, khi - k0)
        has = khi > klo
        out[a:b][has] = kera[(klo - k0)[has]].astype(np.int8)
    return out


def ambiguous_games(yc, mask, batch_games=60000):
    """mask 里的对局中，至少有一个小局的配牌节点属于“赤五与普通五并列”的对局 (n_games,) bool，以及这样的小局数。"""
    g = yc.g
    n = yc.n_games
    res = np.zeros(n, bool)
    nk_amb = 0
    for a in range(0, n, batch_games):
        b = min(a + batch_games, n)
        if not mask[a:b].any():
            continue
        klo, khi = g["kyoku_lo"][a:b].astype(np.int64), g["kyoku_hi"][a:b].astype(np.int64)
        if khi[-1] <= klo[0]:
            continue
        k0 = int(klo[0])
        kh = yc.kyoku_headers(k0, int(khi[-1]))
        nk = kh.shape[0]
        oya = kh[:, RC.KH_OYA].astype(np.int64)
        hands = kh[:, RC.KH_TEHAI0:RC.KH_TEHAI0 + 52].reshape(nk, 4, 13).astype(np.int64)
        first = yc.events[kh[:, RC.KH_EV_LO].astype(np.int64)]
        is_first = (first[:, 0] == RC.EV_TSUMO) & (first[:, 1] == oya)
        t37 = np.where(is_first, first[:, 2].astype(np.int64), -1)
        amb_k = A.deal_ambiguous(hands, np.maximum(t37, 0)) & is_first
        gidx = np.repeat(np.arange(a, b), (khi - klo))
        sel = mask[gidx]
        amb_k &= sel
        nk_amb += int(amb_k.sum())
        np.logical_or.at(res, gidx[amb_k], True)
    return res, nk_amb


_NETS = {}


def nets_A(Ft):
    if ("A", Ft) not in _NETS:
        d, p = C5.NETS_FT2 / f"f{Ft}", C5.NETS_PTS1 / f"f{Ft}"
        vf = N.load_vf(d / "draw.pt", d / "ind.pt", d / "deal.pt")
        pts = PH.PtsFunction(vf, {k: PH.load_head(p / f"{k}_pts.pt") for k in ("draw", "ind", "deal")})
        _NETS[("A", Ft)] = (vf, pts)
    return _NETS[("A", Ft)]


class _NoAmbiguity:
    """在一次计算里关掉赤五并列的停用（= 修正之前的配牌权重）。"""

    def __enter__(self):
        self.orig = A.deal_ambiguous
        A.deal_ambiguous = lambda h, t: np.zeros(len(np.asarray(t)), bool)

    def __exit__(self, *a):
        A.deal_ambiguous = self.orig


def per_game_A(yd, res, games, cats):
    """apply_year 的逐小局结果 → 每个对局四个座位的名次分量 (ng,4,4) 与素点 (ng,4)，按 games 的次序。"""
    cnt = yd.cnt
    game_of_row = np.repeat(np.arange(yd.n_games), cnt)
    g = game_of_row[res["rows"]]
    pos = np.full(yd.n_games, -1, np.int64)
    pos[games] = np.arange(len(games))
    p = pos[g]
    assert (p >= 0).all()
    out = {}
    for c in cats:
        r = np.zeros((len(games), 4, 4))
        np.add.at(r, p, res[c].astype(np.float64))
        s = np.zeros((len(games), 4))
        np.add.at(s, p, res[f"pts_{c}"].astype(np.float64))
        out[c] = (r, s)
    return out


def part_A():
    rows_cnt, rows_eff, rows_chk = [], [], []
    for room, year in A_YEARS:
        t0 = time.time()
        yd = D.MsYear(room, year)                                  # 对局表按新规则重建（时期按日期，切换当天 keep 为假）
        gt = yd.gt
        era_new = gt["era"].astype(np.int8)
        era_old = old_game_eras(yd.yc)
        ids = np.char.decode(gt["game_id"].astype("S48"), "ascii")
        switch = np.char.startswith(ids, "230524")
        keep = gt["keep"]
        changed = keep & (era_old != era_new)
        amb, nk_amb = ambiguous_games(yd.yc, keep & (era_new == 0))
        affected = np.flatnonzero(changed | amb)
        note(f"A {room}-{year}: 保留 {int(keep.sum()):,}，时期改变 {int(changed.sum())} 局，切换当天 {int(switch.sum())} 局，"
             f"赤五并列 {int(amb.sum())} 局 / {nk_amb} 个小局")
        rows_cnt.append(dict(channel="A", room=room, year=year, games_kept=int(keep.sum()), era_changed_games=int(changed.sum()),
                             era_old0_new1=int((changed & (era_old == 0)).sum()), switch_day_games=int(switch.sum()),
                             redfive_games=int(amb.sum()), redfive_kyoku=nk_amb))
        delta = {c: (np.zeros((len(affected), 4, 4)), np.zeros((len(affected), 4))) for c in ("deal", "ind", "draw")}
        oldv = {c: (np.zeros((len(affected), 4, 4)), np.zeros((len(affected), 4))) for c in ("deal", "ind", "draw")}
        if len(affected):
            for G in (0, 1):
                sub = affected[gt["fold"][affected] == G]
                if not len(sub):
                    continue
                vf, pts = nets_A(1 - G)
                gs = np.zeros(yd.n_games, bool)
                gs[sub] = True
                with _NoAmbiguity():
                    r_old = A.apply_year(yd, vf, gs, era=era_old, pts_fn=pts, workers=5)
                r_new = A.apply_year(yd, vf, gs, era=era_new, pts_fn=pts, workers=5)
                po = per_game_A(yd, r_old, sub, ("deal", "ind", "draw"))
                pn = per_game_A(yd, r_new, sub, ("deal", "ind", "draw"))
                loc = np.searchsorted(affected, sub)
                for c in ("deal", "ind", "draw"):
                    delta[c][0][loc] = pn[c][0] - po[c][0]
                    delta[c][1][loc] = pn[c][1] - po[c][1]
                    oldv[c][0][loc] = po[c][0]
                    oldv[c][1][loc] = po[c][1]
            only_amb = ~changed[affected]
            for c in ("ind", "draw"):                               # 只受赤五影响的对局，这两类两次计算应当相同
                rows_chk.append(dict(room=room, year=year, category=c, games=int(only_amb.sum()),
                                     max_abs_rank=float(np.abs(delta[c][0][only_amb]).max()) if only_amb.any() else 0.0,
                                     max_abs_pts=float(np.abs(delta[c][1][only_amb]).max()) if only_amb.any() else 0.0))
        eff, rep = effect_A(room, year, ids[affected], delta, switch_ids=set(ids[switch]), oldv=oldv)
        rows_eff.append(eff)
        for c, (dr, dp, nrow) in rep.items():                     # 旧规则重算值与当时导出表的差：检验重建的缓存、特征、网络能否复现
            rows_chk.append(dict(room=room, year=year, category=f"reproduce_{c}", games=len(affected), rows=nrow, max_abs_rank=dr, max_abs_pts=dp))
        note(f"A {room}-{year}: 完成，{time.time() - t0:.0f} 秒；旧规则重算与当时导出表的最大差 "
             + "，".join(f"{c} {v[0]:.2e}/{v[1]:.2e}" for c, v in rep.items()))
    return rows_cnt, rows_eff, rows_chk


def a_tables(room, year, aff_ids, delta, switch_ids, oldv=None, rep=None):
    """旧表与新表：旧 = 当时导出的 A1 表；新 = 加上差值、去掉切换当天的对局。返回两份 (game_id, seat, y, 各类修正, account_id)。
    oldv 给出时，把旧规则重算值与表里同一（对局，座位）的值比较，最大差写进 rep。"""
    w = W[room]
    t = pl.read_parquet(C4.RUN / "corrections" / f"A1_{room}_{year}.parquet").with_columns(pl.col("seat").cast(pl.Int8))
    seats = pl.read_parquet(C4.CATALOG / "seats" / f"{room}-{year}.parquet", columns=["game_id", "seat", "account_id", "final_pts"]) \
        .with_columns(pl.col("seat").cast(pl.Int8))
    t = t.join(seats, on=["game_id", "seat"], how="inner").sort(["game_id", "seat"])
    pts = t["final_pts"].to_numpy().astype(np.float64)
    y = np.ceil((pts - 25000.0) / 1000.0 - 1e-9) + w[t["final_rank"].to_numpy().astype(np.int64) - 1]
    cat_old = {}
    for c in CATS_A:
        R = np.column_stack([t[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)])
        cat_old[c] = (R, t[f"{c}_pts"].to_numpy().astype(np.float64))
    gid = t["game_id"].to_numpy()
    seat = t["seat"].to_numpy().astype(np.int64)
    cat_new = {c: (cat_old[c][0].copy(), cat_old[c][1].copy()) for c in CATS_A}
    if len(aff_ids):
        pos = {g: i for i, g in enumerate(aff_ids)}
        ri = np.array([pos.get(g, -1) for g in gid])
        m = ri >= 0
        for c in ("deal", "ind", "draw"):
            cat_new[c][0][m] += delta[c][0][ri[m], seat[m]]
            cat_new[c][1][m] += delta[c][1][ri[m], seat[m]]
            if oldv is not None and rep is not None:
                dr = float(np.abs(cat_old[c][0][m] - oldv[c][0][ri[m], seat[m]]).max()) if m.any() else 0.0
                dp = float(np.abs(cat_old[c][1][m] - oldv[c][1][ri[m], seat[m]]).max()) if m.any() else 0.0
                rep[c] = (dr, dp, int(m.sum()))
    keep_new = ~np.isin(gid, list(switch_ids)) if switch_ids else np.ones(len(gid), bool)
    acc = t["account_id"].to_numpy().astype(np.int64)

    def L_of(cat):
        return {c: cat[c][0] @ w + cat[c][1] for c in CATS_A}

    return (gid, y, L_of(cat_old), acc), (gid[keep_new], y[keep_new], {c: v[keep_new] for c, v in L_of(cat_new).items()}, acc[keep_new])


def metrics(y, Lc: dict, acc, names):
    M = np.column_stack([Lc[c] for c in names])
    L = M.sum(1)
    cor = y - L
    out = dict(n_seats=len(y), var_raw=float(np.var(y, ddof=1)), var_cor=float(np.var(cor, ddof=1)))
    out["var_ratio"] = out["var_cor"] / out["var_raw"]
    out["luck_mean"] = float(L.mean())
    out["luck_mean_z"] = float(L.mean() / (L.std(ddof=1) / math.sqrt(len(L))))
    for i, c in enumerate(names):
        sd = M[:, i].std(ddof=1)
        out[f"z_{c}"] = float(M[:, i].mean() / (sd / math.sqrt(len(L)))) if sd > 1e-12 else 0.0
    mc = 0.0
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            if M[:, i].std() > 1e-9 and M[:, k].std() > 1e-9:
                mc = max(mc, abs(float(np.corrcoef(M[:, i], M[:, k])[0, 1])))
    out["max_cat_corr"] = mc
    ok = acc >= 0                                                   # 账号内方差：同一账号的半庄合并离差平方和，除以自由度
    a, c = acc[ok], cor[ok]
    order = np.argsort(a, kind="stable")
    a, c = a[order], c[order]
    u, start, cntu = np.unique(a, return_index=True, return_counts=True)
    s1 = np.add.reduceat(c, start)
    s2 = np.add.reduceat(c * c, start)
    m2 = cntu >= 2
    out["within_account_var_cor"] = float((s2[m2] - s1[m2] ** 2 / cntu[m2]).sum() / (cntu[m2] - 1).sum())
    return out


def effect_A(room, year, aff_ids, delta, switch_ids, oldv=None):
    rep = {}
    old, new = a_tables(room, year, aff_ids, delta, switch_ids, oldv, rep)
    mo, mn = metrics(old[1], old[2], old[3], CATS_A), metrics(new[1], new[2], new[3], CATS_A)
    row = dict(channel="A", room=room, year=year)
    for k in mo:
        row[f"old_{k}"] = mo[k]
        row[f"new_{k}"] = mn[k]
    return row, rep


# ---------- B 通道 ----------
def part_B():
    import json
    be = json.loads((C5.RUN / "corrections" / "B1_coefficients.json").read_text(encoding="utf-8"))["coefficients"]["jade"]["C"]["beta"]
    rows_cnt, rows_eff, rows_chk = [], [], []
    for year in B_YEARS:
        t0 = time.time()
        yd = BD.B5Year(year)
        gt = yd.gt
        keep = gt["keep"]
        amb, nk_amb = ambiguous_games(yd.yc, keep & (gt["era"] == 0))
        affected = np.flatnonzero(amb)
        note(f"B jade-{year}: 保留 {int(keep.sum()):,}，赤五并列 {len(affected)} 局 / {nk_amb} 个小局")
        rows_cnt.append(dict(channel="B", room="jade", year=year, games_kept=int(keep.sum()), era_changed_games=0, era_old0_new1=0,
                             switch_day_games=0, redfive_games=len(affected), redfive_kyoku=nk_amb))
        dacc = np.zeros((len(affected), C5.NSLOT, C5.NVAL))
        oacc = np.zeros((len(affected), C5.NSLOT, C5.NVAL))
        for G in (0, 1):
            sub = affected[gt["fold"][affected] == G]
            if not len(sub):
                continue
            vf, pts_fn, _ = BN.load_fold_nets(1 - G, set())
            ones = np.ones(yd.n_games, bool)
            kw = dict(cats=("deal",), twin=False, cells=False, workers=5)
            with _NoAmbiguity():
                r_old = BA.apply_games(yd, vf, pts_fn, sub, ones, ones, **kw)
            r_new = BA.apply_games(yd, vf, pts_fn, sub, ones, ones, **kw)
            loc = np.searchsorted(affected, sub)
            dacc[loc] = r_new["acc"] - r_old["acc"]
            oacc[loc] = r_old["acc"]

        def by_class(acc):                                         # deal0 / deal1 = 开杠之前（after = 0）两个 last 槽之和
            out = {}
            for g in (0, 1):
                x = sum(acc[:, C5.slot_id(0, g, 0, last)] for last in (0, 1))    # (n_aff, 20)
                out[f"deal{g}"] = (x[:, :16].reshape(-1, 4, 4), x[:, 16:])
            return out

        eff, rep = effect_B(year, np.char.decode(gt["game_id"][affected].astype("S48"), "ascii"), by_class(dacc), be, by_class(oacc))
        rows_eff.append(eff)
        rows_chk += [dict(room="jade_B", year=year, category=f"reproduce_{c}", games=len(affected), rows=v[2], max_abs_rank=v[0], max_abs_pts=v[1])
                     for c, v in rep.items()]
        note(f"B jade-{year}: 完成，{time.time() - t0:.0f} 秒；旧规则重算与当时导出表的最大差 "
             + "，".join(f"{c} {v[0]:.2e}/{v[1]:.2e}" for c, v in rep.items()))
    return rows_cnt, rows_eff, rows_chk


def effect_B(year, aff_ids, dcls, be, ocls=None):
    wj = W["jade"]
    t = pl.read_parquet(C5.RUN / "corrections" / f"B1_jade_{year}.parquet").with_columns(pl.col("seat").cast(pl.Int8))
    seats = pl.read_parquet(C5.CATALOG / "seats" / f"jade-{year}.parquet", columns=["game_id", "seat", "account_id"]) \
        .with_columns(pl.col("seat").cast(pl.Int8))
    t = t.join(seats, on=["game_id", "seat"], how="left").sort(["game_id", "seat"])
    y = np.ceil((t["pre_pts"].to_numpy().astype(np.float64) - 25000.0) / 1000.0 - 1e-9) + wj[t["pre_rank"].to_numpy().astype(np.int64) - 1]

    def wsum(c):
        return np.column_stack([t[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)]) @ wj

    Lo = {"start": be["start"] * (wsum("start") + t["start_pts"].to_numpy().astype(np.float64))}
    for c in CLS_B:
        Lo[c] = be[f"{c}_R"] * wsum(c) + be[f"{c}_P"] * t[f"{c}_pts"].to_numpy().astype(np.float64)
    Ln = {c: v.copy() for c, v in Lo.items()}
    gid = t["game_id"].to_numpy()
    seat = t["seat"].to_numpy().astype(np.int64)
    rep = {}
    if len(aff_ids):
        pos = {g: i for i, g in enumerate(aff_ids)}
        ri = np.array([pos.get(g, -1) for g in gid])
        m = ri >= 0
        for c in ("deal0", "deal1"):
            R, P = dcls[c]
            Ln[c][m] += be[f"{c}_R"] * (R[ri[m], seat[m]] @ wj) + be[f"{c}_P"] * P[ri[m], seat[m]]
            if ocls is not None and m.any():
                Ro, Po = ocls[c]
                tr = np.column_stack([t[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)])[m]
                tp = t[f"{c}_pts"].to_numpy().astype(np.float64)[m]
                rep[c] = (float(np.abs(tr - Ro[ri[m], seat[m]]).max()), float(np.abs(tp - Po[ri[m], seat[m]]).max()), int(m.sum()))
    acc = t["account_id"].fill_null(-1).to_numpy().astype(np.int64)
    names = ("start",) + CLS_B
    mo, mn = metrics(y, Lo, acc, names), metrics(y, Ln, acc, names)
    row = dict(channel="B", room="jade", year=year)
    for k in mo:
        row[f"old_{k}"] = mo[k]
        row[f"new_{k}"] = mn[k]
    return row, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["A", "B", "all"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cnt, chks = [], []
    if a.part in ("A", "all"):
        c, e, chk = part_A()
        cnt += c
        chks += chk
        pl.DataFrame(e).write_csv(OUT / "effect_A.csv")
    if a.part in ("B", "all"):
        c, e, chk = part_B()
        cnt += c
        chks += chk
        pl.DataFrame(e).write_csv(OUT / "effect_B.csv")
    pl.DataFrame(chks, infer_schema_length=None).write_csv(OUT / f"delta_check_{a.part}.csv")
    pl.DataFrame(cnt).write_csv(OUT / f"counts_{a.part}.csv")
    note("完成")


if __name__ == "__main__":
    main()
