# -*- coding: utf-8 -*-
"""MS-FINAL 第二步：玉之间开发期（2019–2024）以重建的终局成绩为结果量的牌运修正与方差比。

结果量 Y：旧格式对局（B 通道）是重建的终局成绩的期望 ŷ（reconstruct.py，b 模式，玉之间规则，雀豪二）；新格式对局（A 通道 2019–2020）
         同样按旧格式处理（b 模式的 ŷ），以便与旧格式同一口径；另报这些对局上真实终局成绩 y 与完整修正项（A1）的对照。
修正项 L（系数一律取 1，与王座之间相同）：
  起家项 = Σ_r w_r (G0[座位, r] − 1/4)（G0 是开局状态的名次概率，取自 A1 表，所有对局相同）+ 素点起家项（export.start_pts_means，另一折的座位均值，四座合计 0）；
  六类节点（deal0、deal1、ind0、ind1、draw0、draw1；MS-5 的 B1 表，名次分量按 w 加权 + 素点分量）。开杠之后的节点与里宝没有修正
  （最后一局的里宝与杠宝牌已在 ŷ 里按条件分布取了期望）。
真实终局成绩的方差 = Var(ŷ) + E[Var(y | 牌谱)]（全方差公式；新格式上核对过）。方差比报两种分母：真实终局成绩的方差（主值）、ŷ 的方差。
对照：同一批对局上截断成绩与当时的修正项（系数 C）。
输出：results/ms_final/jade_vr_dev.csv（汇总）；逐（对局，座位）的表写在 WSL：~/riichiskill/ms/runs/final/jade_final_rows.parquet。"""
import csv
import json
import os

import numpy as np
import polars as pl

from riichiskill.ms.final import reconstruct as R
from riichiskill.ms.luck import b5common as C5
from riichiskill.ms.luck import common as C4
from riichiskill.ms.luck import export as EX

RUN = os.path.expanduser("~/riichiskill/ms/runs/final")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "ms_final")
W = R.W_JADE
CLS = ("deal0", "deal1", "ind0", "ind1", "draw0", "draw1")


def wsum(df: pl.DataFrame, c: str) -> np.ndarray:
    return np.column_stack([df[f"{c}_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)]) @ W


def start_rank_part() -> np.ndarray:
    """(4,) 每个座位的名次部分起家项 Σ_r w_r (G0[s, r] − 1/4)，取自 A1_jade_2019（所有对局相同，核对）。"""
    t = pl.read_parquet(C4.RUN / "corrections" / "A1_jade_2019.parquet", columns=["seat"] + [f"start_r{k}" for k in (1, 2, 3, 4)])
    out = np.zeros(4)
    for s in range(4):
        m = t.filter(pl.col("seat") == s)
        arr = np.column_stack([m[f"start_r{k}"].to_numpy().astype(np.float64) for k in (1, 2, 3, 4)])
        assert np.ptp(arr, axis=0).max() < 1e-5, "A1 的起家名次分量不是常数"
        out[s] = arr[0] @ W
    return out


def outcome_frame(path: str) -> pl.DataFrame:
    z = np.load(path)
    gid = np.char.decode(z["game_id"].astype("S48"), "ascii")
    ok = z["keep"] & z["use"] & (z["b_status"] <= R.OK_ENUM)
    idx = np.flatnonzero(ok)
    n = len(idx)
    pre_rank = z["pre_rank"][idx].astype(np.int64)
    pre_pts = z["pre_pts"][idx].astype(np.int64)
    ytr = -((-(pre_pts - 25000)) // 1000) + W[np.clip(pre_rank, 1, 4) - 1]
    d = dict(game_id=np.repeat(gid[idx], 4), seat=np.tile(np.arange(4, dtype=np.int8), n), fold=np.repeat(z["fold"][idx].astype(np.int8), 4),
             yf=z["b_ey"][idx].reshape(-1), vf=z["b_vy"][idx].reshape(-1), ytr=ytr.reshape(-1).astype(np.float64))
    if "true_pts" in z.files:
        tp = z["true_pts"][idx].astype(np.int64)
        tr = z["true_ranks"][idx].astype(np.int64)
        d["ytrue"] = (-((-(tp - 25000)) // 1000) + W[np.clip(tr, 1, 4) - 1]).reshape(-1).astype(np.float64)
    return pl.DataFrame(d)


def luck_frame(path: str, beta: dict) -> pl.DataFrame:
    need = ["game_id", "seat", "start_pts"] + [f"start_r{k}" for k in (1, 2, 3, 4)]
    for c in CLS:
        need += [f"{c}_r{k}" for k in (1, 2, 3, 4)] + [f"{c}_pts"]
    t = pl.read_parquet(path, columns=need).with_columns(pl.col("seat").cast(pl.Int8))
    cols = {}
    for c in CLS:
        cols["L_" + c] = wsum(t, c) + t[f"{c}_pts"].to_numpy().astype(np.float64)
    Lc = beta["start"] * (wsum(t, "start") + t["start_pts"].to_numpy().astype(np.float64))
    for c in CLS:
        Lc = Lc + beta[f"{c}_R"] * wsum(t, c) + beta[f"{c}_P"] * t[f"{c}_pts"].to_numpy().astype(np.float64)
    return pl.DataFrame(dict(game_id=t["game_id"], seat=t["seat"], L_trunc_C=Lc, **cols))


def a1_frame(year: int) -> pl.DataFrame:
    t = pl.read_parquet(C4.RUN / "corrections" / f"A1_jade_{year}.parquet").with_columns(pl.col("seat").cast(pl.Int8))
    LA = sum(wsum(t, c) + t[f"{c}_pts"].to_numpy().astype(np.float64) for c in ("start", "deal", "ind", "draw", "ura"))
    return pl.DataFrame(dict(game_id=t["game_id"], seat=t["seat"], LA=LA))


def jk_ratio(num: np.ndarray, den_extra: np.ndarray, y: np.ndarray, game_key: np.ndarray, G: int = 100) -> tuple[float, float]:
    """方差比 Var(num)/(Var(y) + mean(den_extra)) 与按对局分组的刀切标准误。"""
    grp = (game_key % G).astype(np.int64)

    def stat(m):
        return np.var(num[m], ddof=1) / (np.var(y[m], ddof=1) + den_extra[m].mean())

    full = stat(np.ones(len(y), bool))
    th = np.array([stat(grp != g) for g in range(G)])
    se = float(np.sqrt((G - 1) / G * ((th - th.mean()) ** 2).sum()))
    return float(full), se


def summarize(label: str, df: pl.DataFrame) -> dict:
    y = df["yf"].to_numpy()
    vf = df["vf"].to_numpy()
    L = df["L_final"].to_numpy()
    key = df["gkey"].to_numpy()
    zero = np.zeros(len(y))
    vr_true, se_true = jk_ratio(y - L, vf, y, key)
    vr_hat, se_hat = jk_ratio(y - L, zero, y, key)
    ytr = df["ytr"].to_numpy()
    Lc = df["L_trunc_C"].to_numpy()
    cats = ["L_start"] + ["L_" + c for c in CLS]
    Mx = np.column_stack([df[c].to_numpy() for c in cats])
    mc = 0.0
    for i in range(len(cats)):
        for k in range(i + 1, len(cats)):
            mc = max(mc, abs(float(np.corrcoef(Mx[:, i], Mx[:, k])[0, 1])))
    return dict(set=label, games=len(y) // 4, seats=len(y), var_final_true=float(np.var(y, ddof=1) + vf.mean()), var_final_recon=float(np.var(y, ddof=1)),
                mean_resid_var=float(vf.mean()), var_corrected=float(np.var(y - L, ddof=1)), vr_final=vr_true, vr_final_se=se_true,
                vr_final_recon_den=vr_hat, vr_final_recon_den_se=se_hat, L_mean=float(L.mean()),
                max_cat_corr=mc, var_trunc=float(np.var(ytr, ddof=1)), var_trunc_corrected_C=float(np.var(ytr - Lc, ddof=1)),
                vr_trunc_C=float(np.var(ytr - Lc, ddof=1) / np.var(ytr, ddof=1)), corr_final_trunc=float(np.corrcoef(y, ytr)[0, 1]))


def main():
    os.makedirs(OUT, exist_ok=True)
    beta = json.load(open(C5.RUN / "corrections" / "B1_coefficients.json", encoding="utf-8"))["coefficients"]["jade"]["C"]["beta"]
    rpart = start_rank_part()
    ppart = EX.start_pts_means()                       # (折, 座位)，四座合计 0
    frames = []
    for ch, years in (("B", range(2019, 2025)), ("A", (2019, 2020))):
        for y in years:
            o = outcome_frame(os.path.join(RUN, f"{ch}_jade_{y}.npz"))
            lf = luck_frame(str(C5.RUN / "corrections" / (f"B1_jade_{y}.parquet" if ch == "B" else f"B1_jadeA_{y}.parquet")), beta)
            j = o.join(lf, on=["game_id", "seat"], how="inner")
            if ch == "A":
                j = j.join(a1_frame(y), on=["game_id", "seat"], how="left")
            seat = j["seat"].to_numpy().astype(np.int64)
            fold = j["fold"].to_numpy().astype(np.int64)
            Ls = rpart[seat] + ppart[1 - fold, seat]
            Lf = Ls + sum(j["L_" + c].to_numpy() for c in CLS)
            j = j.with_columns(pl.Series("L_start", Ls), pl.Series("L_final", Lf), pl.lit(ch).alias("channel"), pl.lit(y).alias("year"))
            frames.append(j)
            print(f"{ch} {y}: {j.height // 4:,} 局（结果表 {o.height // 4:,}，修正表 {lf.height // 4:,}）", flush=True)
    allr = pl.concat(frames, how="diagonal")
    allr = allr.with_columns(pl.col("game_id").str.slice(0, 6).cast(pl.Int32).alias("yymmdd"),
                             pl.col("game_id").hash(seed=7).alias("gkey"))
    allr.write_parquet(os.path.join(RUN, "jade_final_rows.parquet"), compression="zstd")
    rows = []
    sets = [("B 2019–2024", (pl.col("channel") == "B")),
            ("B 2021–2024", (pl.col("channel") == "B") & (pl.col("year") >= 2021)),
            ("B 2024-01-01 to 2024-08-19", (pl.col("channel") == "B") & (pl.col("yymmdd") >= 240101) & (pl.col("yymmdd") <= 240819))]
    sets += [(f"B {y}", (pl.col("channel") == "B") & (pl.col("year") == y)) for y in range(2019, 2025)]
    sets += [("A 2019–2020 (complete logs, processed as old format)", pl.col("channel") == "A")]
    for lbl, cond in sets:
        rows.append(summarize(lbl, allr.filter(cond)))
    a = allr.filter((pl.col("channel") == "A") & pl.col("LA").is_not_null() & pl.col("ytrue").is_not_null())
    yt, LA = a["ytrue"].to_numpy(), a["LA"].to_numpy()
    yf, Lf = a["yf"].to_numpy(), a["L_final"].to_numpy()
    rows.append(dict(set="A 2019–2020: true final score with complete correction (A1)", games=a.height // 4, seats=a.height,
                     var_final_true=float(np.var(yt, ddof=1)), var_corrected=float(np.var(yt - LA, ddof=1)),
                     vr_final=float(np.var(yt - LA, ddof=1) / np.var(yt, ddof=1)),
                     corr_complete_vs_oldformat=float(np.corrcoef(yt - LA, yf - Lf)[0, 1]),
                     var_complete_minus_oldformat=float(np.var((yt - LA) - (yf - Lf), ddof=1))))
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT, "jade_vr_dev.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
