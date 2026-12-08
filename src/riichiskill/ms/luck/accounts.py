"""MS-4 第三步（账号层）：只用账号编号（目录库 seats 表的 account_id），不打开 accounts.parquet，不出现任何名字。
个别账号的数只在进程内存里，不写盘；写进项目文件夹的表每格都附账号数，账号数不足 20 个的格不输出。

内容：
  load_rows            导出表 ⊕ 目录库 seats 表（game_id, seat → account_id, date, game_no, final_pts, rank）→ 一张（对局，座位）表，
                       按（账号, 日期, 局号, 对局号）排序，每个账号内编号，奇偶分两半；
  scores               每个（对局，座位）的原始与修正后得分：平均顺位 mr、完整的王座之间规则得分 t1（雀圣二）、魂天 t2；
  split_half           折半检验三项（scripts/checks/recheck_val2_splithalf.py）：一半预测另一半的原始成绩（原始 / 修正后）、两半相关（原始 / 修正后）、
                       修正项两半的相关与账号间超出抽样噪声的部分；
  spread_ratio         真实差距方差 ÷ 单局方差（scripts/ms/decision/31_ref_check.py 的 ratio）与可靠度 n·ρ/(1 + n·ρ)，账号重抽样区间；
  predictability       账号此前的平均得分对本期修正项之和的 z（scripts/checks/recheck_val2.py 最后一段）。
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from . import common as C

W_T1 = C.METRICS["throne_rank"]
KONTEN = C.METRICS["soultian"]
MIN_ACCOUNTS = 20
CATS = C.CATS


def _export_cols(path) -> list[str]:
    return pq.ParquetFile(path).schema_arrow.names


def load_rows(tag: str, room: str = "throne", years=range(2019, 2025), with_pts: bool | None = None) -> pl.DataFrame:
    """（对局，座位）表。列：account_id, date, game_no, game_id, seat, rank (1..4), final_pts,
    luck_mr（五类名次修正项投影到平均顺位）、luck_t1r（投影到 W = 135/65/−5/−240）、luck_t2（投影到魂天）、luck_pts（五类素点修正项合计，千点，若有）、
    以及每类的 luck_mr_<类>。"""
    parts = []
    has_pts = None
    for y in years:
        p = C.RUN / "corrections" / f"{tag}_{room}_{y}.parquet"
        names = _export_cols(p)
        pts_here = all(f"{c}_pts" in names for c in CATS)
        has_pts = pts_here if has_pts is None else (has_pts and pts_here)
        cols = ["game_id", "seat", "final_rank"] + [f"{c}_r{k}" for c in CATS for k in (1, 2, 3, 4)] + ([f"{c}_pts" for c in CATS] if pts_here else [])
        d = pl.read_parquet(str(p), columns=cols)
        s = pl.read_parquet(str(C.CATALOG / "seats" / f"{room}-{y}.parquet"), columns=["game_id", "seat", "account_id", "date", "game_no", "final_pts", "rank"])
        j = d.join(s, on=["game_id", "seat"], how="inner")
        assert j.height == d.height, f"{tag} {room}-{y}: 导出表有 {d.height} 行，与目录库对上 {j.height} 行"
        assert (j["final_rank"].cast(pl.Int64) == j["rank"].cast(pl.Int64)).all(), f"{tag} {room}-{y}: 名次与目录库不一致"
        parts.append(j)
    j = pl.concat(parts).filter(pl.col("account_id").is_not_null())
    j = j.sort(["account_id", "date", "game_no", "game_id"])
    k = np.array([1.0, 2.0, 3.0, 4.0])

    def proj(c, w):
        return sum(float(w[i]) * j[f"{c}_r{i + 1}"].to_numpy().astype(np.float64) for i in range(4))

    luck_c = {c: proj(c, k) for c in CATS}
    luck_t1 = sum(proj(c, W_T1) for c in CATS)
    luck_t2 = sum(proj(c, KONTEN) for c in CATS)
    cols = {"luck_mr": sum(luck_c.values()), "luck_t1r": luck_t1, "luck_t2": luck_t2}
    for c in CATS:
        cols[f"luck_mr_{c}"] = luck_c[c]
    if has_pts:
        cols["luck_pts"] = sum(j[f"{c}_pts"].to_numpy().astype(np.float64) for c in CATS)
    keep = ["account_id", "date", "game_no", "game_id", "seat", "rank", "final_pts"]
    out = j.select(keep).with_columns([pl.Series(n, v) for n, v in cols.items()])
    out = out.with_columns((pl.int_range(pl.len()).over("account_id")).alias("idx"))
    out = out.with_columns((pl.col("idx") % 2).alias("half"), pl.col("date").dt.year().alias("year"))
    return out


def add_scores(df: pl.DataFrame) -> pl.DataFrame:
    """平均顺位 mr、王座之间规则得分 t1、魂天 t2 的原始值与修正后值（β = 1，五类合计）。t1c1 只修正名次部分，t1c2 名次部分加素点部分。"""
    r = df["rank"].to_numpy().astype(np.int64) - 1
    fp = df["final_pts"].to_numpy().astype(np.float64)
    t1 = W_T1[r] + np.ceil((fp - 25000.0) / 1000.0 - 1e-9)
    cols = {"mr_raw": r + 1.0, "mr_cor": (r + 1.0) - df["luck_mr"].to_numpy(),
            "t1_raw": t1, "t1_cor1": t1 - df["luck_t1r"].to_numpy(),
            "t2_raw": KONTEN[r], "t2_cor": KONTEN[r] - df["luck_t2"].to_numpy()}
    if "luck_pts" in df.columns:
        cols["t1_cor2"] = cols["t1_cor1"] - df["luck_pts"].to_numpy()
    return df.with_columns([pl.Series(n, v) for n, v in cols.items()])


def corr(u, v) -> float:
    return float(np.corrcoef(u, v)[0, 1])


def split_half(df: pl.DataFrame, raw: str, cor: str, luck: str | None, lows=(400, 1000, 2000), nboot: int = 1000, seed: int = 5) -> list[dict]:
    """折半检验三项。df 要有 account_id, half, raw/cor/luck 三列（原始得分、修正后得分、两者之差即修正项合计的列）。返回每个下限一行。"""
    agg = [pl.col(raw).mean().alias("raw"), pl.col(cor).mean().alias("cor"), pl.len().alias("n")]
    if luck:
        agg.append(pl.col(luck).mean().alias("l"))
    h = df.group_by(["account_id", "half"]).agg(agg).pivot(on="half", index="account_id", values=["raw", "cor", "n"] + (["l"] if luck else []))
    rng = np.random.default_rng(seed)
    out = []
    if luck:
        al = df.group_by("account_id").agg(pl.col(luck).mean().alias("m"), pl.col(luck).var().alias("v"), pl.len().alias("n"))
    for lo in lows:
        x = h.filter((pl.col("n_0") + pl.col("n_1")) >= lo)
        na = x.height
        if na < MIN_ACCOUNTS:
            out.append(dict(lo=lo, n_acc=na))
            continue
        r0, r1, c0, c1 = (x[k].to_numpy() for k in ("raw_0", "raw_1", "cor_0", "cor_1"))
        nn = (x["n_0"] + x["n_1"]).to_numpy()

        def stats(ix):
            return (corr(r0[ix], r1[ix]), corr(c0[ix], c1[ix]), corr(r0[ix], r1[ix]),
                    0.5 * (corr(c0[ix], r1[ix]) + corr(c1[ix], r0[ix])))
        full = stats(np.arange(na))
        bs = np.array([stats(rng.integers(0, na, na)) for _ in range(nboot)])
        q = np.quantile(bs, [0.025, 0.975], axis=0)
        dd = bs[:, 3] - bs[:, 2]
        d2 = bs[:, 1] - bs[:, 0]
        row = dict(lo=lo, n_acc=na, median_games=float(np.median(nn)), total_games=int(nn.sum()),
                   raw_corr=full[0], raw_corr_lo=q[0][0], raw_corr_hi=q[1][0],
                   cor_corr=full[1], cor_corr_lo=q[0][1], cor_corr_hi=q[1][1],
                   cor_corr_diff=full[1] - full[0], cor_corr_diff_lo=float(np.quantile(d2, .025)), cor_corr_diff_hi=float(np.quantile(d2, .975)),
                   pred_raw=full[2], pred_raw_lo=q[0][2], pred_raw_hi=q[1][2],
                   pred_cor=full[3], pred_cor_lo=q[0][3], pred_cor_hi=q[1][3],
                   pred_diff=full[3] - full[2], pred_diff_lo=float(np.quantile(dd, .025)), pred_diff_hi=float(np.quantile(dd, .975)))
        if luck:
            l0, l1 = x["l_0"].to_numpy(), x["l_1"].to_numpy()
            lb = [corr(l0[ix], l1[ix]) for ix in (rng.integers(0, na, na) for _ in range(nboot))]
            y = al.filter(pl.col("n") >= lo)
            m, v, n = y["m"].to_numpy(), y["v"].to_numpy(), y["n"].to_numpy()
            exc = m.var(ddof=1) - (v / n).mean()
            eb = []
            for _ in range(nboot):
                ix = rng.integers(0, len(m), len(m))
                eb.append(m[ix].var(ddof=1) - (v[ix] / n[ix]).mean())
            qq = np.quantile(eb, [0.025, 0.975])
            sd = lambda t: float(np.sign(t) * np.sqrt(abs(t)))  # noqa: E731
            row.update(luck_corr=corr(l0, l1), luck_corr_lo=float(np.quantile(lb, .025)), luck_corr_hi=float(np.quantile(lb, .975)),
                       luck_excess_sd=sd(exc), luck_excess_sd_lo=sd(qq[0]), luck_excess_sd_hi=sd(qq[1]))
        out.append(row)
    return out


def per_account_ratio(df: pl.DataFrame, raw: str, cor: str, lo: int, nboot: int = 1000, seed: int = 5) -> dict:
    """逐账号方差比（VAL-3a 80_account.py 的口径）：每个账号修正后得分的方差 ÷ 原始得分的方差，按半庄数加权平均；账号重抽样区间；
    另给账号间的 5% 与 95% 分位数（不给最小、最大：那是个别账号的数）。"""
    a = df.group_by("account_id").agg(pl.len().alias("n"), pl.col(raw).var().alias("vr"), pl.col(cor).var().alias("vc")).filter(pl.col("n") >= lo).sort("account_id")
    na = a.height
    if na < MIN_ACCOUNTS:
        return dict(n_acc=na)
    n, r = a["n"].to_numpy().astype(np.float64), a["vc"].to_numpy() / a["vr"].to_numpy()
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        ix = rng.integers(0, na, na)
        bs.append(np.average(r[ix], weights=n[ix]))
    return dict(n_acc=na, mean=float(np.average(r, weights=n)), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)),
                q05=float(np.quantile(r, .05)), q95=float(np.quantile(r, .95)))


def _account_moments(df: pl.DataFrame, col: str, lo: int):
    a = df.group_by("account_id").agg(pl.len().alias("n"), pl.col(col).mean().alias("m"), pl.col(col).var().alias("v"),
                                      pl.col(col).sum().alias("s1"), (pl.col(col) ** 2).sum().alias("s2")).filter(pl.col("n") >= lo).sort("account_id")
    return a["n"].to_numpy().astype(np.float64), a["m"].to_numpy(), a["v"].to_numpy(), a["s1"].to_numpy(), a["s2"].to_numpy()


def spread_ratio(df: pl.DataFrame, cols: list[str], lo: int = 500, nboot: int = 1000, seed: int = 5, rel_n=(500, 1000, 2000)) -> list[dict]:
    """真实差距方差 ÷ 单局方差 ρ = (Var_账号(均值, ddof=1) − 平均(v/n)) / 平均(v)；cols 是得分列（原始、修正后若干），账号集合由 lo 决定且各列相同。
    返回每列一行：ρ、账号重抽样 95% 区间、单局标准差（这些账号全部座位合在一起）、可靠度 n·ρ/(1 + n·ρ) 及其区间。"""
    ids = df.group_by("account_id").agg(pl.len().alias("n")).filter(pl.col("n") >= lo).select("account_id")
    sub = df.join(ids, on="account_id", how="semi")
    rng = np.random.default_rng(seed)
    out = []
    mo = {c: _account_moments(sub, c, 1) for c in cols}
    na = len(next(iter(mo.values()))[0])
    if na < MIN_ACCOUNTS:
        return [dict(col=c, n_acc=na) for c in cols]
    idxs = [rng.integers(0, na, na) for _ in range(nboot)]
    for c in cols:
        n, m, v, s1, s2 = mo[c]
        rho = lambda ix: (m[ix].var(ddof=1) - (v[ix] / n[ix]).mean()) / v[ix].mean()  # noqa: E731
        full = float(rho(np.arange(na)))
        bs = np.array([rho(ix) for ix in idxs])
        N = n.sum()
        sd_all = float(np.sqrt(s2.sum() / N - (s1.sum() / N) ** 2))
        row = dict(col=c, n_acc=na, mean_games=float(n.mean()), rho=full, rho_lo=float(np.quantile(bs, .025)), rho_hi=float(np.quantile(bs, .975)),
                   single_sd=sd_all, mean_within_var=float(v.mean()), var_means=float(m.var(ddof=1)), noise_var=float((v / n).mean()))
        for k in rel_n:
            f = lambda r: k * r / (1.0 + k * r)  # noqa: E731
            row[f"rel_{k}"] = float(f(full))
            row[f"rel_{k}_lo"] = float(f(np.quantile(bs, .025)))
            row[f"rel_{k}_hi"] = float(f(np.quantile(bs, .975)))
        out.append(row)
    return out


def predictability(df: pl.DataFrame, cur_years, prior_years, prior_col: str, luck_col: str, min_prior: int = 300, min_cur: int = 100,
                   nboot: int = 1000, seed: int = 5) -> dict:
    """账号此前（prior_years）的平均得分 x 对本期（cur_years）修正项之和 ls 的 z：z = Σ x_i·ls_i / √(Σ x_i²·n_i·lv_i)（x 去均值），
    另给修正项对 x 的斜率（每单位 x 的平均每局修正项）与原始得分对 x 的斜率，及账号重抽样的 z 区间。"""
    pri = df.filter(pl.col("year").is_in(list(prior_years))).group_by("account_id").agg(pl.col(prior_col).mean().alias("px"), pl.len().alias("pn")).filter(pl.col("pn") >= min_prior)
    cur = (df.filter(pl.col("year").is_in(list(cur_years))).group_by("account_id")
           .agg(pl.col(luck_col).sum().alias("ls"), pl.col(luck_col).var().alias("lv"), pl.len().alias("n")).filter(pl.col("n") >= min_cur))
    a = cur.join(pri, on="account_id", how="inner")
    na = a.height
    if na < MIN_ACCOUNTS:
        return dict(n_acc=na)
    x = a["px"].to_numpy()
    ls, lv, n = a["ls"].to_numpy(), a["lv"].to_numpy(), a["n"].to_numpy().astype(np.float64)

    def zval(ix):
        xx = x[ix] - x[ix].mean()
        return float((xx * ls[ix]).sum() / np.sqrt((xx * xx * n[ix] * lv[ix]).sum()))

    def slope(ix):
        xx = x[ix] - x[ix].mean()
        return float((xx * ls[ix]).sum() / (xx * xx * n[ix]).sum())
    rng = np.random.default_rng(seed)
    full = zval(np.arange(na))
    bz = np.array([zval(rng.integers(0, na, na)) for _ in range(nboot)])
    return dict(n_acc=na, z=full, z_lo=float(np.quantile(bz, .025)), z_hi=float(np.quantile(bz, .975)), slope=slope(np.arange(na)),
                prior_sd=float(x.std()), mean_games=float(n.mean()))
