"""IND-2 第三步：内存里的一份记录（每个半庄的日期、修正后得分、可选的技术分）的个人评价；complete=True 时按“完整记录”的参数。

只读调用者给的数组，不读任何牌谱文件、不联网、不按昵称查找；账号没有编号，也不查任何表。
参数文件 ~/riichiskill/ms/runs/ind2/params_jade_complete.json（v5_50 生成）：p 作为显式参数，主值、低值、高值各一套；牌运修正两种水平（旧格式、完整信息）与原始成绩，各一套。
评价对象：现在的水平 = 紧接着 100 个完整半庄的平均真实水平；整段记录期间的平均水平。
时间轴：axis = "games"（默认，半庄序号轴，第一步的结论；用 IND-1 的结构模型函数，参数已换算到完整记录）；
        axis = "games+day"（再加日历天数轴上的短期起伏一项，第一步里分不清的那一项；只给做法 2，不带技术分）。
默认行为：evaluate2.evaluate 不变；本模块只有新入口。
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl

from . import c_paths as CP
from . import evaluate2 as E2

COMPLETE_FILE = "params_jade_complete.json"
LEVELS = ("old", "full", "raw")
P_SETS = ("main", "low", "high")


def load_complete(path=None) -> dict:
    """完整记录的参数文件。"""
    path = path or (CP.RUN / COMPLETE_FILE)
    d = json.load(open(path, encoding="utf-8"))
    d["file"] = str(path).split("/")[-1]
    return d


def pick_params(pc: dict, p_set: str = "main", level: str = "old") -> dict:
    """参数文件里选一套（与 params_v4.json 同形状，可直接交给 evaluate2.evaluate）。"""
    if p_set not in P_SETS:
        raise ValueError(f"p_set 要在 {P_SETS} 里选")
    if level not in LEVELS:
        raise ValueError(f"level 要在 {LEVELS} 里选")
    d = dict(pc["sets"][p_set][level])
    d["file"] = pc.get("file", COMPLETE_FILE)
    return d


def record_frame(dates, scores, tech=None, tech_group: int = 0) -> pl.DataFrame:
    """内存记录 → evaluate2 用的半庄表（单个账号；修正项取 0，得分里的缺失 = 没有修正项）。dates 要不减。"""
    sc = np.asarray(scores, np.float64)
    n = len(sc)
    dt = np.asarray(dates, np.float64)
    if len(dt) != n:
        raise ValueError("日期与得分的个数不一致")
    if n and (np.diff(dt) < 0).any():
        raise ValueError("日期要按半庄先后不减地排好")
    te = np.full(n, np.nan) if tech is None else np.asarray(tech, np.float64)
    if len(te) != n:
        raise ValueError("技术分与得分的个数不一致")
    L = np.where(np.isnan(sc), np.nan, 0.0)
    return pl.DataFrame(dict(acc=np.zeros(n, np.int32), pos=np.arange(n, dtype=np.int32), G=np.full(n, n, np.int32), date=dt.astype(np.int32), y=np.nan_to_num(sc).astype(np.float32),
                             L=L.astype(np.float32), tech=te.astype(np.float32), grp=np.full(n, tech_group if tech is not None else -1, np.int8)))


def evaluate_record(room: str, dates, scores, tech=None, *, complete: bool = True, params: dict | None = None, p_set: str = "main", level: str = "old", axis: str = "games",
                    upto: int | None = None, tech_group: int = 0, params_path=None) -> dict:
    """一份内存记录的评价。
    complete=True（玉之间）：参数取 params_jade_complete.json（或 params_path / params 给的同形状字典）的 p_set 与 level；王座之间的记录本来就是完整的，用 IND-1 的现行参数。
    complete=False：记录是抽样记录，用 IND-1 的现行参数（params 缺省 = evaluate2.load_params()）。
    level：'old' 旧格式水平（scores 是截断成绩减旧格式修正项）、'full' 完整信息水平（scores 是真实终局成绩减完整修正项，换到截断成绩口径的水平单位，÷β，见 params 里的 luck 说明）、'raw' 原始成绩（不修正）。
    返回 dict，形状同 evaluate2.evaluate 的结果，另加 record、complete 两项。"""
    df = record_frame(dates, scores, tech, tech_group)
    if room == "throne" or not complete:
        prm = params if params is not None else E2.load_params(params_path)
        res = E2.evaluate(room, 0, prm, upto=upto, df=df, use_all=True)
        res["complete"] = bool(complete or room == "throne")
        res["record"] = dict(n=int(df.height), axis="games", params=prm.get("file", ""))
        return res
    if axis not in ("games", "games+day"):
        raise ValueError("axis 要在 ('games', 'games+day') 里选")
    pc = params if params is not None else load_complete(params_path)
    if axis == "games":
        prm = pick_params(pc, p_set, level) if "sets" in pc else pc
        res = E2.evaluate(room, 0, prm, upto=upto, df=df, use_all=True)
        res["complete"] = True
        res["record"] = dict(n=int(df.height), axis="games", p=float(prm["complete"]["p"]), p_set=p_set, level=level, params=prm.get("file", ""))
        return res
    return _evaluate_day(pc, df, p_set, level, upto)


def _evaluate_day(pc: dict, df: pl.DataFrame, p_set: str, level: str, upto: int | None) -> dict:
    """半庄序号轴 + 日历天数轴上的短期起伏（第一步的 Z1dg 形式，换算到完整记录）；只给做法 2。"""
    from . import c_axis as CA
    from . import c_post as CPO
    from . import struct_eval as SE
    dc = pc["day_component"][p_set][level]
    form = CA.Form.from_spec(dc["form"])
    par = dict(dc["par"])
    mu = np.asarray(par["mu"], np.float64)
    scale = float(dc["scale"])
    full = df
    if upto is not None:
        df = df.filter(pl.col("pos") < upto)
    N = df.height
    G = CA.GamesD(df)
    cum = SE.Cum(G)
    bt = CPO.Batch(G, cum, np.array([0]), N, 100, "rate")
    o = CPO.posterior_two_pass(bt, form, par, mu, float(dc["s2"]), dc["sl"], scale, True)
    mu_o = CPO.mu_blocks(mu, bt.s, bt.n, scale)
    w_rec = bt.n / bt.n.sum()
    prior = dict(now=float(CPO.mu_blocks(mu, [N], [100], scale)[0]), rec=float(w_rec @ mu_o))
    meth = {}
    for t in ("now", "rec"):
        r = dict(m=float(o[t]["m"][0]), d=float(o[t]["d"][0]), prior_m=prior[t], prior_sd=float(o[t]["prior_sd"][0]), floor=float(o["floor"][0]), n_valid=float(o["n_valid"][0]))
        meth[t] = E2._finish(r)
    meth["s2_fc"] = float(o["s2T"][0])
    meth["noise_fc"] = (1.0 + par["f"]) * meth["s2_fc"]
    res = dict(account=0, room="jade", fold=-1, set="all", n_games=int(N), n_valid=int((~np.isnan(df["y"].to_numpy())).sum()), upto=upto, g_blocks=int(bt.n.sum()), methods={"2": meth}, s2=float(o["s2a"][0]),
               tech=dict(ok=False, group=-1, n_tech=0, n_blocks=0, cap=0), primary="2", complete=True,
               record=dict(n=int(N), axis="games+day", p=float(pc["p"][p_set]), p_set=p_set, level=level, params=pc.get("file", COMPLETE_FILE)))
    if upto is not None and full.height > N:
        yy = full["y"].to_numpy().astype(np.float64)
        seg = yy[N:N + 100]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= E2.MIN_GAMES:
            res["realized"] = dict(n=int(len(seg)), mean=float(seg.mean()))
    return res
