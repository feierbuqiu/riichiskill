"""IND-1 的账号半庄表：把目录库座位表、牌运修正项导出表、技术分表接成“每个（账号，半庄）一行”的表。

两个房间各一张，放在 ~/riichiskill/ms/runs/ind1/：
  jade_games.parquet   玉之间。y = 截断成绩（玉之间权重），L = 系数 C 的修正项（空 = 没有修正项），tech = tech_J，grp = 打分网络的组。
                       fin = 真实终局成绩（只有新格式对局有），LA = 新格式对局的完整修正项（A1，玉之间权重）。
  throne_games.parquet 王座之间。y = 真实终局成绩（王座之间权重），L = 完整修正项（A1，五类），tech = tech_T_disc，grp。
                       fin_J、trunc_J、LA_J = 玉之间权重下的真实终局成绩、截断成绩与完整修正项（换算用）。
账号的半庄次序 = 目录库座位表去掉账号、pre_rank、pre_pts 有空值的行后，按（账号编号，日期，对局序号，对局编号，座位）排序；pos 从 0 起数。
只含至少 21 个半庄的账号（评价至少要 20 个半庄加一个其后的半庄）。2025、2026 年不碰。
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from . import paths as P

MIN_GAMES = 21
SEAT_COLS = ["game_id", "game_no", "date", "seat", "account_id", "rank", "final_pts", "pre_rank", "pre_pts"]
CLS_B = ["deal0", "deal1", "ind0", "ind1", "draw0", "draw1"]
CATS_A = ["start", "deal", "ind", "draw", "ura"]


def _wsum(prefix: str, w: np.ndarray):
    return sum(pl.col(f"{prefix}_r{k}").cast(pl.Float64) * float(w[k - 1]) for k in (1, 2, 3, 4))


def read_seats(room: str) -> pl.DataFrame:
    fs = [pl.read_parquet(P.CATALOG / "seats" / f"{room}-{y}.parquet", columns=SEAT_COLS).with_columns(pl.col("seat").cast(pl.Int8)) for y in P.YEARS]
    return pl.concat(fs)


def order_accounts(seats: pl.DataFrame, min_games: int = MIN_GAMES) -> tuple[pl.DataFrame, dict]:
    """去掉空值行、只留至少 min_games 个半庄的账号、排序并给出 pos 与 G。返回 (表, 计数)。"""
    n0 = seats.height
    s = seats.drop_nulls(["account_id", "pre_rank", "pre_pts"])
    n1 = s.height
    s = s.filter(pl.len().over("account_id") >= min_games)
    n2 = s.height
    s = s.sort(["account_id", "date", "game_no", "game_id", "seat"])
    acc = s["account_id"].to_numpy().astype(np.int64)
    start = np.r_[0, np.flatnonzero(np.diff(acc)) + 1]
    ng = np.r_[start[1:], len(acc)] - start
    pos = np.arange(len(acc)) - np.repeat(start, ng)
    s = s.with_columns(pl.Series("pos", pos.astype(np.int32)), pl.Series("G", np.repeat(ng, ng).astype(np.int32)))
    return s, dict(rows_all=n0, rows_valid=n1, rows_kept=n2, accounts=int(len(ng)))


# ---------------------------------------------------------------------------------------------------------------
# 玉之间
# ---------------------------------------------------------------------------------------------------------------
def jade_luck() -> pl.DataFrame:
    """玉之间每个（对局，座位）的修正项（B1，系数 C）：旧格式 B1_jade_<年> 与新格式 B1_jadeA_<年>。"""
    beta = json.load(open(P.MS5_CORR / "B1_coefficients.json", encoding="utf-8"))["coefficients"]["jade"]["C"]["beta"]
    wj = P.WJ
    need = ["game_id", "seat", "start_pts"] + [f"start_r{k}" for k in (1, 2, 3, 4)]
    for c in CLS_B:
        need += [f"{c}_r{k}" for k in (1, 2, 3, 4)] + [f"{c}_pts"]
    expr = beta["start"] * (_wsum("start", wj) + pl.col("start_pts").cast(pl.Float64))
    for c in CLS_B:
        expr = expr + beta[f"{c}_R"] * _wsum(c, wj) + beta[f"{c}_P"] * pl.col(f"{c}_pts").cast(pl.Float64)
    files = [P.MS5_CORR / f"B1_jade_{y}.parquet" for y in P.YEARS] + [P.MS5_CORR / f"B1_jadeA_{y}.parquet" for y in (2019, 2020)]
    out = []
    for f in files:
        df = pl.read_parquet(f, columns=need)
        out.append(df.select(["game_id", pl.col("seat").cast(pl.Int8), expr.cast(pl.Float32).alias("L")]))
        del df
    return pl.concat(out)


def full_luck(room: str, years, w: np.ndarray, alias: str) -> pl.DataFrame:
    """MS-4 的 A1 完整修正项（五类：名次分量按权重 w 加权后相加，再加五类素点项）。"""
    out = []
    for y in years:
        f = P.MS4_CORR / f"A1_{room}_{y}.parquet"
        df = pl.read_parquet(f)
        expr = sum(_wsum(c, w) for c in CATS_A) + sum(pl.col(f"{c}_pts").cast(pl.Float64) for c in CATS_A)
        out.append(df.select(["game_id", pl.col("seat").cast(pl.Int8), expr.cast(pl.Float32).alias(alias)]))
        del df
    return pl.concat(out)


def build_jade(log=print) -> dict:
    seats, cnt = order_accounts(read_seats("jade"))
    log(f"玉之间座位记录 {cnt['rows_all']:,}；账号、名次、点数齐全 {cnt['rows_valid']:,}；至少 {MIN_GAMES} 个半庄的账号 {cnt['accounts']:,}（{cnt['rows_kept']:,} 行）")
    y = P.trunc_score(seats["pre_pts"].to_numpy(), seats["pre_rank"].to_numpy(), P.WJ)
    has_fin = seats["final_pts"].is_not_null().to_numpy() & seats["rank"].is_not_null().to_numpy()
    fin = np.full(seats.height, np.nan)
    fin[has_fin] = P.trunc_score(seats["final_pts"].to_numpy()[has_fin].astype(np.float64), seats["rank"].to_numpy()[has_fin], P.WJ)
    seats = seats.with_columns(pl.Series("y", y.astype(np.float32)), pl.Series("fin", fin.astype(np.float32)))
    L = jade_luck()
    log(f"玉之间修正项行 {L.height:,}；（对局，座位）重复 {L.height - L.select(['game_id', 'seat']).unique().height}")
    seats = seats.join(L, on=["game_id", "seat"], how="left")
    del L
    LA = full_luck("jade", (2019, 2020), P.WJ, "LA")
    seats = seats.join(LA, on=["game_id", "seat"], how="left")
    del LA
    tech = pl.read_parquet(P.TECH_JADE, columns=["game_id", "seat", "acc", "pos", "grp", "tech_J", "n_dec"]).with_columns(pl.col("seat").cast(pl.Int8))
    log(f"玉之间技术分表 {tech.height:,} 行")
    seats = seats.join(tech.rename({"acc": "acc_t", "pos": "pos_t"}), on=["game_id", "seat"], how="left")
    del tech
    has = seats["tech_J"].is_not_null().to_numpy()
    acc_t = seats["acc_t"].fill_null(-1).to_numpy()
    pos_t = seats["pos_t"].fill_null(-1).to_numpy()
    chk = dict(rows_with_tech=int(has.sum()),
               acc_mismatch=int((acc_t[has] != seats["account_id"].to_numpy()[has]).sum()),
               pos_mismatch=int((pos_t[has] != seats["pos"].to_numpy()[has]).sum()))
    log(f"技术分接上 {chk['rows_with_tech']:,} 行；账号编号不一致 {chk['acc_mismatch']}；位置不一致 {chk['pos_mismatch']}")
    out = seats.select([pl.col("account_id").alias("acc").cast(pl.Int32), "pos", "G", "seat", pl.col("date").cast(pl.Int32).alias("date"), "y", "L",
                        pl.col("tech_J").alias("tech").cast(pl.Float32), pl.col("grp").fill_null(-1).cast(pl.Int8), "fin", "LA",
                        pl.col("pre_rank").cast(pl.Int8), pl.col("pre_pts").cast(pl.Int32)])
    out.write_parquet(P.run_dir() / "jade_games.parquet", compression="zstd")
    cnt.update(chk)
    cnt["rows_with_L"] = int(out["L"].is_not_null().sum())
    cnt["rows_with_fin"] = int(out["fin"].is_not_null().sum())
    cnt["rows_with_LA"] = int(out["LA"].is_not_null().sum())
    return cnt


# ---------------------------------------------------------------------------------------------------------------
# 王座之间
# ---------------------------------------------------------------------------------------------------------------
def build_throne(log=print) -> dict:
    """王座之间：序列只含有终局成绩与修正项的半庄（与 DEC-2 的技术分表同一个次序，pos 逐行相同）。"""
    seats = read_seats("throne")
    n_all = seats.height
    has_fin = seats["final_pts"].is_not_null().to_numpy() & seats["rank"].is_not_null().to_numpy()
    log(f"王座之间座位记录 {n_all:,}；没有终局名次或终局点数的行 {int((~has_fin).sum()):,}")
    rk = seats["rank"].fill_null(1).to_numpy()
    fp = seats["final_pts"].fill_null(25000).to_numpy().astype(np.float64)
    nan = np.full(seats.height, np.nan)
    y = np.where(has_fin, P.trunc_score(fp, rk, P.WT), nan)
    fin_j = np.where(has_fin, P.trunc_score(fp, rk, P.WJ), nan)
    trunc_j = np.where(seats["pre_pts"].is_not_null().to_numpy(), P.trunc_score(seats["pre_pts"].fill_null(25000).to_numpy(), seats["pre_rank"].fill_null(1).to_numpy(), P.WJ), nan)
    seats = seats.with_columns(pl.Series("y", y.astype(np.float32)), pl.Series("fin_J", fin_j.astype(np.float32)), pl.Series("trunc_J", trunc_j.astype(np.float32)))
    L = full_luck("throne", P.YEARS, P.WT, "L")
    LJ = full_luck("throne", P.YEARS, P.WJ, "LA_J")
    log(f"王座之间修正项行 {L.height:,}；（对局，座位）重复 {L.height - L.select(['game_id', 'seat']).unique().height}")
    seats = seats.join(L, on=["game_id", "seat"], how="left").join(LJ, on=["game_id", "seat"], how="left")
    del L, LJ
    seats = seats.filter(pl.col("L").is_not_null() & pl.col("y").is_not_nan())
    log(f"去掉没有修正项或没有终局成绩的行之后 {seats.height:,} 行（去掉 {n_all - seats.height:,}）")
    seats, cnt = order_accounts(seats)
    log(f"账号、名次、点数齐全 {cnt['rows_valid']:,}；至少 {MIN_GAMES} 个半庄的账号 {cnt['accounts']:,}（{cnt['rows_kept']:,} 行）")
    tech = pl.read_parquet(P.TECH_THRONE, columns=["game_id", "seat", "account_id", "pos", "grp", "tech_T_disc", "n_dec"]).with_columns(pl.col("seat").cast(pl.Int8))
    log(f"王座之间技术分表 {tech.height:,} 行")
    seats = seats.join(tech.rename({"account_id": "acc_t", "pos": "pos_t"}), on=["game_id", "seat"], how="left")
    del tech
    has = seats["tech_T_disc"].is_not_null().to_numpy()
    acc_t = seats["acc_t"].fill_null(-1).to_numpy()
    pos_t = seats["pos_t"].fill_null(-1).to_numpy()
    chk = dict(rows_with_tech=int(has.sum()),
               acc_mismatch=int((acc_t[has] != seats["account_id"].to_numpy()[has]).sum()),
               pos_mismatch=int((pos_t[has] != seats["pos"].to_numpy()[has]).sum()))
    log(f"技术分接上 {chk['rows_with_tech']:,} 行；账号编号不一致 {chk['acc_mismatch']}；位置不一致 {chk['pos_mismatch']}")
    out = seats.select([pl.col("account_id").alias("acc").cast(pl.Int32), "pos", "G", "seat", pl.col("date").cast(pl.Int32).alias("date"), "y", "L",
                        pl.col("tech_T_disc").alias("tech").cast(pl.Float32), pl.col("grp").fill_null(-1).cast(pl.Int8), "fin_J", "trunc_J", "LA_J"])
    out.write_parquet(P.run_dir() / "throne_games.parquet", compression="zstd")
    cnt.update(chk)
    cnt["rows_with_L"] = int(out["L"].is_not_null().sum())
    return cnt


def load_games(room: str, columns=None) -> pl.DataFrame:
    return pl.read_parquet(P.RUN / f"{room}_games.parquet", columns=columns)
