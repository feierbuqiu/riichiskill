"""G 的样本：从重放缓存与目录库建每年的样本数组，按训练期取用。

样本 = 对局的每一局开头的状态（见 features.STATE_COLS），标签 = 该对局四个座位终局名次的排列编号（perms.PERMS）。
只用规则类型 169 的对局；排除数据自相矛盾的对局和含电脑座位的对局；2025 年及以后的数据一律不碰
（重放缓存的读取接口本身就拒绝这些年份，目录库这里只读 2009–2024 的文件）。

每年两个文件，放在 ~/riichiskill/runs/grp/data/：
  samples_<年>.npz  X (n, 8) float32 状态；y (n,) int8 排列编号；game (n,) int32 对局序号（该年留下的对局里的第几个）；
                    last (n,) bool 是否对局的最后一局
  games_<年>.npz    game_id (G,) 编号；ranks (G, 4) int8 各座位终局名次（0..3）；val (G,) bool 是否验证集；
                    n_kyoku (G,) int16
验证集：对局编号的 blake2b 哈希（8 字节）按大端整数对 100 取余小于 5，即约 5% 的对局；同一对局的所有局在同一边。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from .features import make_states
from .perms import perm_index, ranks_from_points

CATALOG = Path("~/riichiskill/catalog").expanduser()
SAMPLE_DIR = Path("~/riichiskill/runs/grp/data").expanduser()
YEARS = tuple(range(2009, 2025))
RULE_TYPE = 169
EXCLUDED_GAMES: frozenset[str] = frozenset()  # the paper's data excluded one game here; game identifiers are not released
VAL_PERCENT = 5

# 三个模型的训练期与训练期之后的评估年份
PERIODS = {
    "G1": dict(train=tuple(range(2009, 2017)), eval=tuple(range(2017, 2021))),
    "G2": dict(train=tuple(range(2009, 2021)), eval=tuple(range(2021, 2023))),
    "G3": dict(train=tuple(range(2009, 2023)), eval=tuple(range(2023, 2025))),
}


def _check_year(year: int) -> None:
    if not (2009 <= int(year) <= 2024):
        raise ValueError(f"年份 {year} 不在 2009–2024 之内（2025 及以后是封存数据）")


def is_val_game(game_id: str) -> bool:
    """对局编号的哈希落在验证集的 5% 里。"""
    d = hashlib.blake2b(game_id.encode("ascii"), digest_size=8).digest()
    return int.from_bytes(d, "big") % 100 < VAL_PERCENT


def find_computer_games(years=YEARS) -> set:
    """含电脑座位（seats.sex = 'C'）的对局编号。只读 game_id 与 sex 两列，不碰账号和名字。"""
    out: set = set()
    for y in years:
        _check_year(y)
        df = (pl.scan_parquet(CATALOG / "seats" / f"{y}.parquet").select(["game_id", "sex"])
              .filter(pl.col("sex") == "C").select("game_id").unique().collect())
        out.update(df["game_id"].to_list())
    return out


def build_year(year: int, computer_games: set, out_dir: Path = SAMPLE_DIR) -> dict:
    """建一个年份的样本文件，返回核对统计。"""
    from riichiskill.replay.cache import YearCache      # 放在函数里：只有建样本时才需要重放缓存

    _check_year(year)
    t0 = time.time()
    yc = YearCache(year)
    gt = yc.games_table()
    ids = gt.column("game_id").to_pylist()
    lo = gt.column("kyoku_lo").to_numpy()
    hi = gt.column("kyoku_hi").to_numpy()
    status = gt.column("status").to_numpy()
    n_games = len(ids)
    n_rows = yc.n_kyoku

    # 小局行必须按对局连续排列、区间首尾相接
    if not (lo[0] == 0 and hi[-1] == n_rows and (lo[1:] == hi[:-1]).all() and (hi > lo).all()):
        raise RuntimeError(f"{year}：对局的小局区间不连续")

    cols = ["kyoku_idx", "bakaze", "kyoku", "honba", "kyotaku", "oya", "score0", "score1", "score2", "score3", "err"]
    kt = yc.kyoku_table(cols)
    k = {c: kt.column(c).to_numpy() for c in cols}
    cnt = (hi - lo).astype(np.int64)
    row_game = np.repeat(np.arange(n_games), cnt)
    if not (k["kyoku_idx"] == (np.arange(n_rows) - lo[row_game])).all():
        raise RuntimeError(f"{year}：kyoku_idx 与对局区间不符")

    # 目录库：规则类型与终局名次
    cg = pl.read_parquet(CATALOG / "games" / f"{year}.parquet",
                         columns=["game_id", "rule_type", "pts0", "pts1", "pts2", "pts3", "rank0", "rank1", "rank2",
                                  "rank3", "n_kyoku"])
    j = pl.DataFrame({"game_id": ids, "g": np.arange(n_games)}).join(cg, on="game_id", how="left").sort("g")
    n_missing = int(j["rule_type"].null_count())
    rule = j["rule_type"].fill_null(-1).to_numpy()
    cpts = np.stack([j[f"pts{i}"].fill_null(0).to_numpy() for i in range(4)], axis=1)
    crank = np.stack([j[f"rank{i}"].fill_null(0).to_numpy() for i in range(4)], axis=1).astype(np.int64) - 1
    cnk = j["n_kyoku"].fill_null(-1).to_numpy()

    bad_rule = rule != RULE_TYPE
    bad_status = status != 0
    bad_expl = np.array([g in EXCLUDED_GAMES for g in ids])
    bad_comp = np.array([g in computer_games for g in ids])
    keep = ~(bad_rule | bad_status | bad_expl | bad_comp)

    # 目录库的名次必须是 0..3 的排列，并与“点数高者靠前、同分座位号小者靠前”重算的结果一致
    valid_perm = (np.sort(crank, axis=1) == np.arange(4)).all(axis=1)
    keep &= valid_perm
    recomputed = ranks_from_points(cpts).astype(np.int64)
    rank_mismatch = int((keep & (recomputed != crank).any(axis=1)).sum())
    nk_mismatch = int((keep & (cnk != cnt)).sum())

    ranks = crank[keep].astype(np.int8)
    label_game = perm_index(ranks).astype(np.int8)
    kept_ids = np.array([g for g, kp in zip(ids, keep) if kp], dtype="S40")
    val_game = np.array([is_val_game(g) for g in kept_ids.astype(str)], dtype=bool)
    new_no = (np.cumsum(keep) - 1).astype(np.int32)

    row_keep = keep[row_game]
    rg = row_game[row_keep]
    pts = np.stack([k[f"score{i}"] for i in range(4)], axis=1)
    X = make_states(k["bakaze"], k["kyoku"], k["honba"], k["kyotaku"], k["oya"], pts)[row_keep]
    y = label_game[new_no[rg]]
    game = new_no[rg]
    is_last = (np.arange(n_rows)[row_keep] == (hi[rg] - 1))

    # 小局层面的核对（在留下的对局上）
    kb, kk, ko = k["bakaze"][row_keep], k["kyoku"][row_keep], k["oya"][row_keep]
    sum_chk = pts[row_keep].sum(axis=1) + 1000 * k["kyotaku"][row_keep]
    stats = dict(
        year=year, games_in_cache=n_games, games_missing_in_catalog=n_missing, kept_games=int(keep.sum()),
        excl_rule_type=int((bad_rule & ~bad_status & ~bad_expl & ~bad_comp).sum()), excl_status=int(bad_status.sum()),
        excl_explicit=int(bad_expl.sum()), excl_computer=int(bad_comp.sum()), excl_bad_perm=int((~valid_perm).sum()),
        rows_in_cache=int(n_rows), rows_kept=int(row_keep.sum()),
        rank_mismatch_vs_points=rank_mismatch, n_kyoku_mismatch_vs_catalog=nk_mismatch,
        err_nonzero_rows=int((k["err"][row_keep] != 0).sum()),
        oya_ne_kyoku_minus1=int((ko != kk - 1).sum()), bakaze_hist=np.bincount(kb, minlength=4).tolist(),
        pts_sum_violation=int((sum_chk != 100000).sum()),
        val_games=int(val_game.sum()), val_rows=int(val_game[game].sum()),
        honba_max=int(X[:, 1].max()), kyotaku_max=int(X[:, 2].max()), pts_min=int(X[:, 4:].min()),
        pts_max=int(X[:, 4:].max()), seconds=round(time.time() - t0, 1))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"samples_{year}.npz", X=X, y=y.astype(np.int8), game=game.astype(np.int32), last=is_last)
    np.savez(out_dir / f"games_{year}.npz", game_id=kept_ids, ranks=ranks, val=val_game,
             n_kyoku=cnt[keep].astype(np.int16))
    with open(out_dir / f"stats_{year}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    return stats


def load_years(years, rows: str = "all", keys=("X", "y"), sample_dir: Path = SAMPLE_DIR) -> dict:
    """读若干年的样本并拼起来。rows："all" 全部、"train" 非验证集、"val" 验证集。
    keys 里可以含 X、y、game、last（样本级）；总是附带 year（样本级）和 game_ranks、game_year、game_val（对局级，全部对局）。
    返回的 game 是跨年唯一的对局序号。"""
    if rows not in ("all", "train", "val"):
        raise ValueError("rows 必须是 all / train / val")
    sample_dir = Path(sample_dir)
    out = {k: [] for k in keys}
    out["year"] = []
    g_ranks, g_year, g_val = [], [], []
    goff = 0
    for yr in years:
        _check_year(yr)
        z = np.load(sample_dir / f"samples_{yr}.npz")
        g = np.load(sample_dir / f"games_{yr}.npz")
        game = z["game"]
        if rows == "all":
            sel = None
        else:
            vr = g["val"][game]
            sel = vr if rows == "val" else ~vr
        for key in keys:
            a = game + goff if key == "game" else z[key]
            out[key].append(a if sel is None else a[sel])
        nsel = len(game) if sel is None else int(sel.sum())
        out["year"].append(np.full(nsel, yr, np.int16))
        g_ranks.append(g["ranks"])
        g_year.append(np.full(len(g["ranks"]), yr, np.int16))
        g_val.append(g["val"])
        goff += len(g["ranks"])
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["game_ranks"] = np.concatenate(g_ranks)
    res["game_year"] = np.concatenate(g_year)
    res["game_val"] = np.concatenate(g_val)
    return res
