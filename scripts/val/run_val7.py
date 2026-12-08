"""VAL-7：牌局层面的牌运拆解与实例（验牌局不验人，对应《证明包设计_v2.md》第八节）。

功能：
  1. 牌运修正量五类（start / deal / ind / draw / ura）分布、方差占比与类别间正交核对（天凤 2024 年全部 184,424 局 + 雀魂王座之间 2024 年全部 288,295 局）。
  2. 牌运修正量与看得见的运气指标的关系：
     - 全年 184,424 局（737,696 座位）：里宝枚数、一发次数、自摸和了次数、放铳次数、和了手宝牌+赤宝牌枚数；
     - 均匀抽样 20,000 局（80,000 座位，约 21 万小局，从 YearFeats + YearCache 直接读取）：配牌向听数、配牌宝牌枚数、听牌后到和了的巡数、听牌和了率；
     输出相关系数表与分档均值表（每格不少于 200 个座位）。
  3. 隐去身份的 6 个真实牌局逐小局、逐类别拆解实例（极端好运 2 局、极端厄运 2 局、逆运夺冠 1 局、顺风沉底 1 局）：
     严格遵守《证明包设计_v2.md》第八节牌谱实例出门规则：绝不含玩家名字、对局编号、日期、段位、R 值；只用“座位 A/B/C/D”与牌面、事件和逐局牌运拆解。

不打开 accounts.parquet，不触碰 2025/2026 年封存数据，不用显卡。
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from riichiskill.feats import YearFeats
from riichiskill.luck2 import stats as L2S
from riichiskill.replay import consts as RC
from riichiskill.replay.cache import YearCache
from riichiskill.tiles import MJAI_NAMES

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "val7"
DATA_ROOT = Path.home() / "riichiskill"

W_7DAN = np.array([90.0, 45.0, 0.0, -135.0])
W_RANK = np.array([1.0, 2.0, 3.0, 4.0])
W_MS_S2 = np.array([120.0 + 15.0, 60.0 + 5.0, 0.0 - 5.0, -225.0 - 15.0])  # 段位+马点；再加素点修正
CATS = ("start", "deal", "ind", "draw", "ura")
SEAT_LAB = ("A", "B", "C", "D")
WIND_CN = ("东", "南", "西", "北")
CN_NUM = ("", "一", "二", "三", "四")

# 牌面中文/简写排序：1m..9m, 1p..9p, 1s..9s, E/S/W/N/P/F/C（赤五排在同门五旁边标 r）
_SORT_KEY = [i if i < 34 else (4.1 if i == 34 else (13.1 if i == 35 else 22.1)) for i in range(37)]
_TILE_CN = (
    [f"{i}m" for i in range(1, 10)]
    + [f"{i}p" for i in range(1, 10)]
    + [f"{i}s" for i in range(1, 10)]
    + ["东", "南", "西", "北", "白", "发", "中"]
    + ["0m", "0p", "0s"]
)


def fmt_tile(t37: int) -> str:
    return _TILE_CN[t37] if 0 <= t37 < 37 else "?"


def fmt_hand(tiles: bytes | np.ndarray) -> str:
    arr = [int(x) for x in tiles if int(x) < 37]
    arr.sort(key=lambda t: _SORT_KEY[t])
    return "".join(fmt_tile(t) for t in arr)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def compute_category_distributions() -> tuple[list[dict], pl.DataFrame]:
    """天凤 2024（VAL-3a L5）与雀魂王座之间 2024（MS-4 A1）五类牌运分布与正交核对。"""
    rows = []

    # 1. 天凤 2024（VAL-3a L5）
    df_th = pl.read_parquet(DATA_ROOT / "runs" / "luck_big" / "corrections" / "L5_main_2024.parquet")
    rk = df_th["final_rank"].to_numpy().astype(np.int64)
    cats_4 = {
        cat: np.column_stack([df_th[f"{cat}_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
        for cat in CATS
    }

    for metric, w in (("tenhou_2024_7dan_pt", W_7DAN), ("tenhou_2024_avg_rank", W_RANK)):
        y = w[rk - 1]
        comp = {cat: cats_4[cat] @ w for cat in CATS}
        tot = sum(comp.values())
        var_y = float(np.var(y))
        var_tot = float(np.var(tot))
        var_c = float(np.var(y - tot))
        # 计算五类两两最大绝对相关（定理二正交检验）
        max_cross = 0.0
        for i, c1 in enumerate(CATS):
            for c2 in CATS[i + 1:]:
                r12 = abs(float(np.corrcoef(comp[c1], comp[c2])[0, 1]))
                max_cross = max(max_cross, r12)
        for cname, arr in [("total", tot)] + [(c, comp[c]) for c in CATS]:
            qs = np.quantile(arr, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
            rows.append(dict(
                dataset=metric, n_seats=int(len(arr)), category=cname,
                mean=round(float(arr.mean()), 5), sd=round(float(arr.std()), 4),
                var=round(float(np.var(arr)), 4),
                share_of_luck_var=round(float(np.var(arr) / var_tot), 4),
                share_of_raw_var=round(float(np.var(arr) / var_y), 4),
                var_ratio_after=(round(var_c / var_y, 4) if cname == "total" else ""),
                max_cross_cat_corr=(round(max_cross, 4) if cname == "total" else ""),
                p01=round(float(qs[0]), 3), p05=round(float(qs[1]), 3), p10=round(float(qs[2]), 3),
                p25=round(float(qs[3]), 3), p50=round(float(qs[4]), 3), p75=round(float(qs[5]), 3),
                p90=round(float(qs[6]), 3), p95=round(float(qs[7]), 3), p99=round(float(qs[8]), 3),
            ))

    # 2. 雀魂王座之间 2024（MS-4 A1，完整雀圣二得分：名次 + 素点）
    df_ms = pl.read_parquet(DATA_ROOT / "ms" / "runs" / "ms4" / "corrections" / "A1_throne_2024.parquet")
    comp_ms = {}
    for cat in CATS:
        r4 = np.column_stack([df_ms[f"{cat}_r{r}"].to_numpy().astype(np.float64) for r in range(1, 5)])
        comp_ms[cat] = r4 @ W_MS_S2 + df_ms[f"{cat}_pts"].to_numpy().astype(np.float64)
    tot_ms = sum(comp_ms.values())
    var_tot_ms = float(np.var(tot_ms))
    max_cross_ms = 0.0
    for i, c1 in enumerate(CATS):
        for c2 in CATS[i + 1:]:
            max_cross_ms = max(max_cross_ms, abs(float(np.corrcoef(comp_ms[c1], comp_ms[c2])[0, 1])))
    for cname, arr in [("total", tot_ms)] + [(c, comp_ms[c]) for c in CATS]:
        qs = np.quantile(arr, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
        rows.append(dict(
            dataset="majsoul_throne_2024_s2_pt", n_seats=int(len(arr)), category=cname,
            mean=round(float(arr.mean()), 5), sd=round(float(arr.std()), 4),
            var=round(float(np.var(arr)), 4),
            share_of_luck_var=round(float(np.var(arr) / var_tot_ms), 4),
            share_of_raw_var="",
            var_ratio_after="",
            max_cross_cat_corr=(round(max_cross_ms, 4) if cname == "total" else ""),
            p01=round(float(qs[0]), 3), p05=round(float(qs[1]), 3), p10=round(float(qs[2]), 3),
            p25=round(float(qs[3]), 3), p50=round(float(qs[4]), 3), p75=round(float(qs[5]), 3),
            p90=round(float(qs[6]), 3), p95=round(float(qs[7]), 3), p99=round(float(qs[8]), 3),
        ))

    # 在 df_th 上附七段 PT 与平均顺位分项供下游连接
    exprs = []
    for cat in CATS:
        exprs.append((pl.col(f"{cat}_r1") * 90.0 + pl.col(f"{cat}_r2") * 45.0 - pl.col(f"{cat}_r4") * 135.0).alias(f"L_{cat}_pt"))
        exprs.append((pl.col(f"{cat}_r1") * 1.0 + pl.col(f"{cat}_r2") * 2.0 + pl.col(f"{cat}_r3") * 3.0 + pl.col(f"{cat}_r4") * 4.0).alias(f"L_{cat}_rk"))
    df_th = df_th.select(["game_id", "seat", "final_rank", "n_kyoku"] + exprs).with_columns([
        sum(pl.col(f"L_{c}_pt") for c in CATS).alias("L_tot_pt"),
        sum(pl.col(f"L_{c}_rk") for c in CATS).alias("L_tot_rk"),
    ])
    return rows, df_th


def compute_visible_luck_relations(df_th: pl.DataFrame) -> tuple[list[dict], list[dict]]:
    """牌运修正量与看得见的运气指标的关系（全量 hora 指标 + 20,000 局重放/特征指标）。"""
    corr_rows: list[dict] = []
    strata_rows: list[dict] = []

    # ---- A. 全年 184,424 局（737,696 座位）：hora 指标（里宝、一发、自摸、表宝+赤、放铳）
    hora = pl.read_parquet(
        DATA_ROOT / "catalog" / "hora" / "2024.parquet",
        columns=["game_id", "winner", "loser", "is_tsumo", "han_dora", "han_aka", "han_ura", "yaku_ids", "riichi"],
    )
    # 核对天凤 XML yaku_id 2 = 一发（只在立直和了里出现）
    has_ippatsu = pl.col("yaku_ids").list.contains(2).cast(pl.Int32)
    win_agg = (
        hora.with_columns(has_ippatsu.alias("ippatsu"))
        .group_by(["game_id", "winner"])
        .agg([
            pl.len().alias("n_win"),
            pl.col("is_tsumo").sum().alias("n_tsumo"),
            pl.col("han_ura").sum().alias("sum_ura"),
            pl.col("ippatsu").sum().alias("n_ippatsu"),
            (pl.col("han_dora") + pl.col("han_aka")).sum().alias("sum_dora_aka"),
            pl.col("riichi").sum().alias("n_riichi_win"),
        ])
        .rename({"winner": "seat"})
    )
    lose_agg = (
        hora.filter(~pl.col("is_tsumo"))
        .group_by(["game_id", "loser"])
        .agg(pl.len().alias("n_deal_in"))
        .rename({"loser": "seat"})
    )
    full = (
        df_th.join(win_agg, on=["game_id", "seat"], how="left")
        .join(lose_agg, on=["game_id", "seat"], how="left")
        .with_columns([
            pl.col(c).fill_null(0).cast(pl.Float64)
            for c in ("n_win", "n_tsumo", "sum_ura", "n_ippatsu", "sum_dora_aka", "n_riichi_win", "n_deal_in")
        ])
    )
    # 检查：一发只在立直和了出现（自检 yaku_id == 2 确实是一发）
    ipp_riichi = hora.filter(pl.col("yaku_ids").list.contains(2))["riichi"].mean()
    assert ipp_riichi > 0.999, f"yaku_id=2 非一发？riichi 占比={ipp_riichi}"

    def add_corr(scope: str, ind_name: str, ind_cn: str, x: np.ndarray, d_arrs: dict[str, np.ndarray]):
        ok = np.isfinite(x)
        xv = x[ok]
        n = int(len(xv))
        row = dict(scope=scope, indicator=ind_name, indicator_cn=ind_cn, n_seats=n,
                   ind_mean=round(float(xv.mean()), 4), ind_sd=round(float(xv.std()), 4))
        for k, a in d_arrs.items():
            av = a[ok]
            r = float(np.corrcoef(xv, av)[0, 1]) if xv.std() > 1e-12 and av.std() > 1e-12 else 0.0
            slp = float(np.cov(xv, av, ddof=1)[0, 1] / np.var(xv, ddof=1)) if xv.std() > 1e-12 else 0.0
            row[f"r_{k}"] = round(r, 4)
            if k in ("tot", "deal", "draw", "ura"):
                row[f"slope_{k}_per_unit"] = round(slp, 3)
        corr_rows.append(row)

    d_full = {
        "tot": full["L_tot_pt"].to_numpy(),
        "start": full["L_start_pt"].to_numpy(),
        "deal": full["L_deal_pt"].to_numpy(),
        "ind": full["L_ind_pt"].to_numpy(),
        "draw": full["L_draw_pt"].to_numpy(),
        "ura": full["L_ura_pt"].to_numpy(),
        "rk_tot": full["L_tot_rk"].to_numpy(),
    }
    for col, cn in (
        ("sum_ura", "半庄里宝牌总枚数"),
        ("n_ippatsu", "半庄一发次数"),
        ("n_tsumo", "半庄自摸和了次数"),
        ("sum_dora_aka", "和了手牌表宝+赤宝总枚数"),
        ("n_deal_in", "半庄放铳次数"),
    ):
        add_corr("all_2024_737k", col, cn, full[col].to_numpy(), d_full)

    # 分档均值表（里宝枚数、一发次数、自摸次数）
    def add_strata(scope: str, ind_name: str, ind_cn: str, labels: np.ndarray, unique_labs: list[str], d_arrs: dict[str, np.ndarray]):
        for lb in unique_labs:
            m = labels == lb
            cnt = int(m.sum())
            if cnt < 200:
                continue
            strata_rows.append(dict(
                scope=scope, indicator=ind_name, indicator_cn=ind_cn, bin=lb, n_seats=cnt,
                mean_L_tot_pt=round(float(d_arrs["tot"][m].mean()), 2),
                se_L_tot_pt=round(float(d_arrs["tot"][m].std(ddof=1) / np.sqrt(cnt)), 2),
                mean_L_deal_pt=round(float(d_arrs["deal"][m].mean()), 2),
                mean_L_draw_pt=round(float(d_arrs["draw"][m].mean()), 2),
                mean_L_ura_pt=round(float(d_arrs["ura"][m].mean()), 2),
                mean_L_tot_rk=round(float(d_arrs["rk_tot"][m].mean()), 4),
            ))

    u_arr = full["sum_ura"].to_numpy()
    u_lab = np.where(u_arr >= 4, "≥4枚", np.char.add(u_arr.astype(int).astype(str), "枚"))
    add_strata("all_2024_737k", "sum_ura", "半庄里宝牌总枚数", u_lab, ["0枚", "1枚", "2枚", "3枚", "≥4枚"], d_full)

    ip_arr = full["n_ippatsu"].to_numpy()
    ip_lab = np.where(ip_arr >= 2, "≥2次", np.char.add(ip_arr.astype(int).astype(str), "次"))
    add_strata("all_2024_737k", "n_ippatsu", "半庄一发次数", ip_lab, ["0次", "1次", "≥2次"], d_full)

    ts_arr = full["n_tsumo"].to_numpy()
    ts_lab = np.where(ts_arr >= 4, "≥4次", np.char.add(ts_arr.astype(int).astype(str), "次"))
    add_strata("all_2024_737k", "n_tsumo", "半庄自摸和了次数", ts_lab, ["0次", "1次", "2次", "3次", "≥4次"], d_full)

    # ---- B. 均匀抽样 20,000 局（80,000 座位）：配牌向听数、配牌宝牌数、听牌后到和了巡数、听牌和了率
    print("  扫描 20,000 局重放缓存与派生特征（配牌向听数、听牌到和了巡数）...", flush=True)
    yc = YearCache(2024)
    yf = YearFeats(2024)
    ya = L2S.YearArr("L5_main_eval", 2024, "G3", "all")

    rng = np.random.default_rng(20261205)
    n_samp = 20_000
    sel_pos = np.sort(rng.choice(ya.ng, size=n_samp, replace=False))
    sel_gidx = ya.gidx[sel_pos]

    # 快速读取所选 20,000 局的逐局开局特征与事件流
    g_klo = yc.g["kyoku_lo"]
    g_khi = yc.g["kyoku_hi"]
    kt = yc.kyoku_table(["ev_lo", "ev_hi", "nhora", "h1_actor", "h1_target", "h2_actor", "h2_target"])
    ev_lo_all = kt.column("ev_lo").to_numpy()
    ev_hi_all = kt.column("ev_hi").to_numpy()
    nhora_all = kt.column("nhora").to_numpy()
    h1_act_all = kt.column("h1_actor").to_numpy()
    h2_act_all = kt.column("h2_actor").to_numpy()
    evs_mem = yc.events

    shanten_sum = np.zeros((n_samp, 4), dtype=np.float64)
    dora0_sum = np.zeros((n_samp, 4), dtype=np.float64)
    n_kyoku_s = np.zeros(n_samp, dtype=np.int64)
    tenpai_cnt = np.zeros((n_samp, 4), dtype=np.int64)
    tenpai_win_cnt = np.zeros((n_samp, 4), dtype=np.int64)
    draws_to_win_sum = np.zeros((n_samp, 4), dtype=np.float64)
    draws_to_win_n = np.zeros((n_samp, 4), dtype=np.int64)

    for ii, gi in enumerate(sel_gidx):
        k0, k1 = int(g_klo[gi]), int(g_khi[gi])
        n_kyoku_s[ii] = k1 - k0
        for kr in range(k0, k1):
            st = yf.kyoku_states(kr)
            sh = st["shanten"]  # (n_ev + 1, 4)
            d0 = st["dora"][0]
            shanten_sum[ii] += sh[0]
            dora0_sum[ii] += d0

            elo, ehi = int(ev_lo_all[kr]), int(ev_hi_all[kr])
            ev = evs_mem[elo:ehi]
            types = ev[:, 0]
            seats = ev[:, 1]
            # 对每个座位：找首次 13 枚听牌（shanten == 0 & ~st14）的位置，及若本局和了计算其后自身摸牌次数
            nh = int(nhora_all[kr])
            winners = set()
            if nh >= 1 and h1_act_all[kr] >= 0:
                winners.add(int(h1_act_all[kr]))
            if nh >= 2 and h2_act_all[kr] >= 0:
                winners.add(int(h2_act_all[kr]))
            is_tp = (sh[:, :] == 0) & (~st["st14"][:, :])
            for s in range(4):
                tp_idx = np.flatnonzero(is_tp[:, s])
                if len(tp_idx) == 0:
                    continue
                tenpai_cnt[ii, s] += 1
                if s in winners:
                    tenpai_win_cnt[ii, s] += 1
                    first_ev = int(tp_idx[0])  # row j 对应处理完前 j 个事件之后，后续事件下标从 first_ev 开始
                    # 数此后自己摸牌（EV_TSUMO）次数（含自摸和那一次）
                    own_draws = int(np.sum((types[first_ev:] == RC.EV_TSUMO) & (seats[first_ev:] == s)))
                    draws_to_win_sum[ii, s] += own_draws
                    draws_to_win_n[ii, s] += 1

    mean_shanten = (shanten_sum / n_kyoku_s[:, None]).ravel()
    mean_dora0 = (dora0_sum / n_kyoku_s[:, None]).ravel()
    tp_win_rate = np.where(tenpai_cnt.ravel() >= 2, tenpai_win_cnt.ravel() / np.maximum(tenpai_cnt.ravel(), 1), np.nan)
    mean_tp_draws = np.where(draws_to_win_n.ravel() >= 1, draws_to_win_sum.ravel() / np.maximum(draws_to_win_n.ravel(), 1), np.nan)

    # 对应的 L5 修正项（从 YearArr.Cg 直接取，确保 100% 精确对齐！）
    d_samp = {}
    for c in CATS:
        d_samp[c] = (ya.Cg[c][sel_pos] @ W_7DAN).ravel()
    d_samp["tot"] = sum(d_samp[c] for c in CATS)
    d_samp["rk_tot"] = sum((ya.Cg[c][sel_pos] @ W_RANK).ravel() for c in CATS)

    for col, cn, arr in (
        ("mean_init_shanten", "半庄平均配牌向听数（越低越好）", mean_shanten),
        ("mean_init_dora", "半庄平均配牌宝牌枚数", mean_dora0),
        ("tenpai_to_win_draws", "听牌后到和了的平均摸牌巡数（越短越顺）", mean_tp_draws),
        ("tenpai_win_rate", "听牌和了率（≥2次听牌座位）", tp_win_rate),
    ):
        add_corr("sample_20k_80k_seats", col, cn, arr, d_samp)

    # 配牌向听数分档
    sh_bins = np.where(
        mean_shanten <= 2.9, "≤2.9",
        np.where(mean_shanten <= 3.2, "2.9–3.2",
                 np.where(mean_shanten <= 3.5, "3.2–3.5",
                          np.where(mean_shanten <= 3.8, "3.5–3.8", ">3.8")))
    )
    add_strata("sample_20k_80k_seats", "mean_init_shanten", "半庄平均配牌向听数", sh_bins,
               ["≤2.9", "2.9–3.2", "3.2–3.5", "3.5–3.8", ">3.8"], d_samp)

    # 听牌到和了巡数分档（仅限有和了的座位）
    ok_d = np.isfinite(mean_tp_draws)
    d_ok = {k: v[ok_d] for k, v in d_samp.items()}
    td_v = mean_tp_draws[ok_d]
    td_bins = np.where(
        td_v <= 2.0, "≤2.0巡",
        np.where(td_v <= 4.0, "2.0–4.0巡",
                 np.where(td_v <= 6.0, "4.0–6.0巡",
                          np.where(td_v <= 9.0, "6.0–9.0巡", ">9.0巡")))
    )
    add_strata("sample_20k_80k_seats", "tenpai_to_win_draws", "听牌后到和了的平均摸牌巡数", td_bins,
               ["≤2.0巡", "2.0–4.0巡", "4.0–6.0巡", "6.0–9.0巡", ">9.0巡"], d_ok)

    return corr_rows, strata_rows


def build_anonymized_examples() -> tuple[list[dict], str]:
    """选取 6 个具有代表性的 2024 年真实对局，给出逐小局、逐类别牌运拆解，并彻底隐去一切身份信息。"""
    print("  生成 6 个匿名牌局的逐小局牌运拆解实例...", flush=True)
    yc = YearCache(2024)
    yf = YearFeats(2024)
    ya = L2S.YearArr("L5_main_eval", 2024, "G3", "all")

    # 各座位的七段净 PT 总牌运修正项与终局名次
    L_tot_pt = sum(ya.Cg[c] @ W_7DAN for c in CATS)  # (ng, 4)
    L_tot_rk = sum(ya.Cg[c] @ W_RANK for c in CATS)  # (ng, 4)
    ranks = ya.ranks + 1  # (ng, 4) 1..4
    g_klo = yc.g["kyoku_lo"][ya.gidx]
    g_khi = yc.g["kyoku_hi"][ya.gidx]
    n_k = g_khi - g_klo

    # 选 8–12 局常规长度的半庄（便于人工阅读）
    normal_len = (n_k >= 8) & (n_k <= 11)
    max_L = L_tot_pt.max(axis=1)
    min_L = L_tot_pt.min(axis=1)
    q997 = float(np.quantile(L_tot_pt, 0.997))
    q003 = float(np.quantile(L_tot_pt, 0.003))

    chosen: list[tuple[str, int, int]] = []  # (标签, ya_pos, 关注座位)
    used_pos: set[int] = set()

    def pick_one(tag: str, mask_2d: np.ndarray, score_2d: np.ndarray, largest: bool = True):
        cand_g, cand_s = np.nonzero(mask_2d & normal_len[:, None])
        order = np.argsort(score_2d[cand_g, cand_s])
        if largest:
            order = order[::-1]
        for idx in order:
            p = int(cand_g[idx])
            if p not in used_pos:
                used_pos.add(p)
                chosen.append((tag, p, int(cand_s[idx])))
                return
        raise RuntimeError(f"未能选出示例：{tag}")

    # 1–2. 极端好运（约 99.7%–99.9% 分位，其中 1 个带高里宝、1 个以摸牌为主）
    L_ura_pt = ya.Cg["ura"] @ W_7DAN
    L_draw_pt = ya.Cg["draw"] @ W_7DAN
    pick_one("示例 1：极端顺风（摸牌与里宝双重加持）", (L_tot_pt >= q997) & (L_ura_pt >= 25.0), L_tot_pt, largest=True)
    pick_one("示例 2：极端顺风（全程摸牌与配牌领先）", (L_tot_pt >= q997) & (L_draw_pt >= 110.0), L_draw_pt, largest=True)

    # 3–4. 极端厄运（约 0.1%–0.3% 分位）
    pick_one("示例 3：极端逆风（摸牌与配牌持续受压）", (L_tot_pt <= q003) & (L_draw_pt <= -110.0), L_tot_pt, largest=False)
    pick_one("示例 4：极端逆风（多类牌运叠加不利）", (L_tot_pt <= q003), L_tot_pt, largest=False)

    # 5. 逆运夺冠（终局一位但牌运极差 L <= -70）
    pick_one("示例 5：逆风夺冠（牌运显著不利仍拿一位）", (ranks == 1) & (L_tot_pt <= -70.0), L_tot_pt, largest=False)

    # 6. 顺风沉底（终局四位但牌运明显有利 L >= +70）
    pick_one("示例 6：顺风沉底（牌运显著有利仍落四位）", (ranks == 4) & (L_tot_pt >= 70.0), L_tot_pt, largest=True)

    # 读出所选对局的 kyoku 详细信息（只取牌面与事件，绝对不读取任何账号/日期/段位/R值）
    kt = yc.kyoku_table([
        "bakaze", "kyoku", "honba", "kyotaku", "oya",
        "score0", "score1", "score2", "score3",
        "dora_indicator", "hand0", "hand1", "hand2", "hand3",
        "ev_lo", "ev_hi", "nhora", "h1_actor", "h1_target", "h1_delta0", "h1_delta1", "h1_delta2", "h1_delta3", "h1_nura",
        "h2_actor", "h2_target", "h2_delta0", "h2_delta1", "h2_delta2", "h2_delta3", "h2_nura",
        "dsum0", "dsum1", "dsum2", "dsum3", "send0", "send1", "send2", "send3",
        "nkan", "nreach", "result",
    ])
    hora_df = pl.read_parquet(
        DATA_ROOT / "catalog" / "hora" / "2024.parquet",
        columns=["game_id", "kyoku", "winner", "is_tsumo", "han", "fu", "points", "han_dora", "han_aka", "han_ura", "yaku_ids"],
    )

    kyoku_csv_rows: list[dict] = []
    md: list[str] = [
        "# VAL-7：牌局层面的牌运拆解与匿名实例（验牌局，不验人）",
        "",
        "本文件展示 6 个真实半庄的逐小局、逐事件类别牌运拆解（估值模型：VAL-3a L5，计分口径：七段配分净 PT `[+90, +45, 0, -135]`，并附平均顺位口径对照）。",
        "严格遵守《证明包设计_v2.md》第八节的牌谱实例出门规则：**已完全剥离玩家姓名、账号编号、对局编号、日期、段位与 R 值**，座位仅以 `座位 A / B / C / D`（开局东/南/西/北家）标示，仅用于检验牌运修正尺子与牌面事实是否一致。",
        "",
    ]

    # 快速建立 row → ya 索引映射
    ya_row_to_idx = {int(r): i for i, r in enumerate(ya.rows)}
    game_ids_chosen: list[str] = []

    for ex_i, (tag, p, focus_s) in enumerate(chosen, start=1):
        gi = int(ya.gidx[p])
        gid_secret = str(yc.game_ids[gi])
        game_ids_chosen.append(gid_secret)
        k0, k1 = int(yc.g["kyoku_lo"][gi]), int(yc.g["kyoku_hi"][gi])
        h_game = hora_df.filter(pl.col("game_id") == gid_secret)

        # 核对逐局合计 == 对局合计（零差错）
        k_ya_idx = [ya_row_to_idx[kr] for kr in range(k0, k1)]
        for cat in ("deal", "ind", "draw", "ura"):
            s_k = ya.L[cat][k_ya_idx].astype(np.float64).sum(0) @ W_7DAN
            s_g = ya.Cg[cat][p] @ W_7DAN
            assert float(np.max(np.abs(s_k - s_g))) < 1e-3, f"示例 {ex_i} 类别 {cat} 逐局合计与对局合计不一致"

        md.append(f"## {tag}")
        md.append("")
        md.append(f"共 {k1 - k0} 个小局；重点观察对象：**座位 {SEAT_LAB[focus_s]}**（终局第 {int(ranks[p, focus_s])} 位，原始七段 PT {W_7DAN[int(ranks[p, focus_s]) - 1]:+.0f}，牌运修正项 {L_tot_pt[p, focus_s]:+.1f}，修正后 PT {W_7DAN[int(ranks[p, focus_s]) - 1] - L_tot_pt[p, focus_s]:+.1f}）。")
        md.append("")
        md.append("### 全半庄四家汇总（七段配分净 PT；同桌四家每列之和恒为 0）")
        md.append("")
        md.append("| 座位 | 终局点数 | 终局名次 | 原始 PT | 起家 `start` | 配牌 `deal` | 宝牌指示 `ind` | 摸牌 `draw` | 里宝 `ura` | 牌运合计 `L` | 修正后 PT (`y−L`) | 平均顺位牌运 `L_rk` |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        send_last = [int(kt.column(f"send{s}")[k1 - 1].as_py()) for s in range(4)]
        for s in range(4):
            y_s = float(W_7DAN[int(ranks[p, s]) - 1])
            st_s = float((ya.Cg["start"][p] @ W_7DAN)[s])
            dl_s = float((ya.Cg["deal"][p] @ W_7DAN)[s])
            in_s = float((ya.Cg["ind"][p] @ W_7DAN)[s])
            dr_s = float((ya.Cg["draw"][p] @ W_7DAN)[s])
            ur_s = float((ya.Cg["ura"][p] @ W_7DAN)[s])
            lt_s = float(L_tot_pt[p, s])
            lr_s = float(L_tot_rk[p, s])
            mark = " ★" if s == focus_s else ""
            md.append(f"| 座位 {SEAT_LAB[s]}{mark} | {send_last[s]:,} | {int(ranks[p, s])} 位 | {y_s:+.0f} | {st_s:+.1f} | {dl_s:+.1f} | {in_s:+.1f} | {dr_s:+.1f} | {ur_s:+.1f} | **{lt_s:+.1f}** | **{y_s - lt_s:+.1f}** | {lr_s:+.3f} |")

        md.append("")
        md.append(f"### 逐小局牌运拆解（关注座位：**座位 {SEAT_LAB[focus_s]}**；单位：七段配分净 PT）")
        md.append("")
        md.append(f"| 小局 | 场况（亲/本场） | 翻宝 | 座位 {SEAT_LAB[focus_s]} 起手配牌（向听） | 本局结局与点数变动 | 配牌 `deal` | 指示 `ind` | 摸牌 `draw` | 里宝 `ura` | 本局小计 |")
        md.append("|---|---|---|---|---|---:|---:|---:|---:|---:|")

        for k_seq, kr in enumerate(range(k0, k1)):
            yi = ya_row_to_idx[kr]
            bz = int(kt.column("bakaze")[kr].as_py())
            kq = int(kt.column("kyoku")[kr].as_py())
            hb = int(kt.column("honba")[kr].as_py())
            oya = int(kt.column("oya")[kr].as_py())
            dora_t = int(kt.column("dora_indicator")[kr].as_py())
            k_label = f"{WIND_CN[bz]}{CN_NUM[kq]}局" + (f" {hb}本" if hb else "")
            st_f = yf.kyoku_states(kr)
            init_sh = int(st_f["shanten"][0, focus_s])
            hand_b = kt.column(f"hand{focus_s}")[kr].as_py()
            hand_s = fmt_hand(hand_b)

            # 简述本局结局（不含任何身份）
            nh = int(kt.column("nhora")[kr].as_py())
            if nh > 0:
                parts = []
                hk = h_game.filter(pl.col("kyoku") == k_seq)
                for row_h in hk.iter_rows(named=True):
                    w_s = SEAT_LAB[int(row_h["winner"])]
                    kind_s = "自摸" if row_h["is_tsumo"] else "荣和"
                    ip_s = "·一发" if 2 in (row_h["yaku_ids"] or []) else ""
                    u_s = f"·里{row_h['han_ura']}" if row_h["han_ura"] else ""
                    parts.append(f"座位{w_s} {kind_s} {row_h['han']}番{row_h['fu']}符({row_h['points']:,}{ip_s}{u_s})")
                if not parts:
                    a1 = int(kt.column("h1_actor")[kr].as_py())
                    t1 = int(kt.column("h1_target")[kr].as_py())
                    parts.append(f"座位{SEAT_LAB[a1]} {'自摸' if a1 == t1 else '荣和'}")
                outcome = "；".join(parts)
            else:
                outcome = "流局"
            dfoc = int(kt.column(f"send{focus_s}")[kr].as_py()) - int(kt.column(f"score{focus_s}")[kr].as_py())
            outcome_full = f"{outcome}（座位{SEAT_LAB[focus_s]} {dfoc:+,}）"

            k_deal = (ya.L["deal"][yi].astype(np.float64) @ W_7DAN)
            k_ind = (ya.L["ind"][yi].astype(np.float64) @ W_7DAN)
            k_draw = (ya.L["draw"][yi].astype(np.float64) @ W_7DAN)
            k_ura = (ya.L["ura"][yi].astype(np.float64) @ W_7DAN)
            k_sub = k_deal + k_ind + k_draw + k_ura

            md.append(f"| {k_seq + 1} | {k_label}（亲:{SEAT_LAB[oya]}） | `{fmt_tile(dora_t)}` | `{hand_s}`（{init_sh}向听） | {outcome_full} | {k_deal[focus_s]:+.1f} | {k_ind[focus_s]:+.1f} | {k_draw[focus_s]:+.1f} | {k_ura[focus_s]:+.1f} | **{k_sub[focus_s]:+.1f}** |")

            for s in range(4):
                kyoku_csv_rows.append(dict(
                    example_id=ex_i, example_tag=tag, kyoku_seq=k_seq + 1, round_label=k_label,
                    seat_label=SEAT_LAB[s], is_focus=(s == focus_s),
                    init_shanten=int(st_f["shanten"][0, s]), init_dora=int(st_f["dora"][0, s]),
                    deal_pt=round(float(k_deal[s]), 3), ind_pt=round(float(k_ind[s]), 3),
                    draw_pt=round(float(k_draw[s]), 3), ura_pt=round(float(k_ura[s]), 3),
                    subtotal_pt=round(float(k_sub[s]), 3),
                ))
        md.append("")

    md_text = "\n".join(md) + "\n"
    # 安全检查：确认 Markdown 中不出现任何对局编号、日期、段位或 R 值
    for gid in game_ids_chosen:
        assert gid not in md_text, "安全检查失败：匿名示例出现对局编号！"
    assert not re.search(r"202[0-6]\d{4}", md_text), "安全检查失败：匿名示例出现日期串！"
    return kyoku_csv_rows, md_text


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] 计算五类牌运分布与正交核对...", flush=True)
    dist_rows, df_th = compute_category_distributions()
    write_csv(OUT_DIR / "val7_category_distribution.csv", dist_rows)

    print("[2/3] 计算牌运修正量与看得见的运气指标的关系...", flush=True)
    corr_rows, strata_rows = compute_visible_luck_relations(df_th)
    write_csv(OUT_DIR / "val7_visible_luck_corr.csv", corr_rows)
    write_csv(OUT_DIR / "val7_visible_luck_strata.csv", strata_rows)

    print("[3/3] 生成 6 个匿名牌局的逐小局、逐事件拆解实例...", flush=True)
    kyoku_rows, md_text = build_anonymized_examples()
    write_csv(OUT_DIR / "val7_examples_kyoku.csv", kyoku_rows)
    (OUT_DIR / "val7_anonymized_examples.md").write_text(md_text, encoding="utf-8")

    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_sec=round(time.time() - t0, 1),
        n_examples=6,
        privacy_checked=True,
        note="全部输出不含玩家名、账号编号、对局编号、日期、段位或 R 值；仅使用 2024 年未封存数据。",
    )
    (OUT_DIR / "summary_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"VAL-7 完成（{time.time() - t0:.1f} 秒），输出至 {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
