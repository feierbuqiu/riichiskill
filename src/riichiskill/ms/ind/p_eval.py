"""IND-4 第四步：成品评价引擎（一条命令出四部分报告；动态使用技术分与打法特征；两两比较）。

评价逻辑严格按任务单 IND-4 与前序三步的检验结论：
  一、只看成绩记录（数学上有保证）：整段记录期间的平均水平（正态–正态；先验取同长度人群的平滑 μ、V，噪声 s²/n）；
      输出估计、80% / 95% 区间、看到真实差距的比例 R、同长度人群百分位、房间全部被评价账号百分位。
  二、加上打法信息（靠模型）：同一对象，按窗口内可用信息动态选取：
      技术分与打法计数均齐全 → 按第一步取舍用合成分 S 或技术分（两者的数均记下供查）；
      有打法计数而技术分不齐 → 只用打法特征合成分 S₀；
      只有技术分没有打法计数 → IND-3 的技术分二元正态版；
      均无 → 退回只看成绩记录。
  三、预计接下来的水平：第二步的向前看回归（系数随 log N 变化；主地平线 K = 100；玉之间 N_lookup < 260 另给 K = 25）。
  四、水平有没有在变：
      (a) 最近 500 个与其前 500 个之差（玉之间抽样记录为 65 对 65；记录够长时附最近 1,000 对其前 1,000）：
          人群方差 V_D 一律取全部账号的合并值并带 95% 区间；点估计为 0（< 0.05）时不输出概率、写“看不出变化”并给 V_D 取区间上限时的结果；
      (b) 最近 1,000 个（玉之间抽样 130 个）与最近 500 个（65 个）的平均水平；不再有“最近 200 个”档。

不读牌谱、不联网、不按昵称查找、不打开 accounts.parquet、不碰 2025/2026 年数据。
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

from . import p_next as PN
from . import p_paths as P4
from . import p_pop as PS
from . import p_syn as SY
from . import w_evaluate as WE
from . import w_pop as PP
from . import w_post as PO
from . import w_tech as TE
from .window import fold_of

PARAMS_FILE = P4.PARAMS_FILE
LABELS = P4.LABELS                                  # ("whole", "w1000", "w500")；不再有 w200
W_NOM = {"whole": None, "w1000": 1000, "w500": 500}
DIFF_LABELS = ("w500", "w1000")
Z80, Z95 = float(PO.Z80), float(PO.Z95)
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(15)
_GH_W = _GH_W / _GH_W.sum()
_CACHE: dict[str, dict] = {}


# ---------------------------------------------------------------------------------------------------------------
# 参数加载
# ---------------------------------------------------------------------------------------------------------------
def params_from_dict(d: dict) -> dict:
    fams = {k: PP.Pop(v) for k, v in d["families"].items()}
    tech = {}
    for room, td in d.get("tech", {}).items():
        base_fam = fams["throne"] if room == "throne" else fams["jade:main"]
        tech[room] = TE.TechPop(td, base_fam)
    syn = {}
    for fk, sd in d.get("syn", {}).items():
        syn[fk] = {var: PS.SPop(val) for var, val in sd.items()}
    coefs = {room: {var: SY.CoefSet(val) for var, val in cd.items()} for room, cd in d.get("coefs", {}).items()}
    consts = {}
    for room, cd in d.get("style_consts", {}).items():
        consts[room] = SimpleNamespace(
            keys=list(cd["keys"]),
            mu=np.asarray(cd["mu"], float),
            tau=np.asarray(cd["tau"], float),
            k=np.asarray(cd["k"], float),
        )
    return dict(raw=d, fams=fams, tech=tech, syn=syn, coefs=coefs, consts=consts)


def load_params(path=None) -> dict:
    p = Path(path) if path else PARAMS_FILE
    key = str(p)
    if key not in _CACHE:
        _CACHE[key] = params_from_dict(json.loads(p.read_text(encoding="utf-8")))
    return _CACHE[key]


def clear_params_cache() -> None:
    _CACHE.clear()


# ---------------------------------------------------------------------------------------------------------------
# 内部账号与外部逐半庄表读取（不读牌谱、不打开 accounts.parquet）
# ---------------------------------------------------------------------------------------------------------------
def load_account_data(room: str, account_id: int, level: str = "old", upto: int | None = None) -> dict:
    """从 IND-1 逐半庄表、IND-4 对齐打法计数表、IND-4 扩展技术分表读取一个账号的记录。不打开 accounts.parquet。"""
    import polars as pl
    if room not in ("throne", "jade"):
        raise ValueError("room 只能是 throne 或 jade")
    if level not in ("old", "full", "raw"):
        raise ValueError("level 只能是 old、full、raw")
    p_games = P4.RUN1 / f"{room}_games.parquet"
    cols = ["acc", "pos", "date", "y", "L", "tech", "grp"] + (["fin", "LA"] if room == "jade" else [])
    lf = pl.scan_parquet(p_games).with_row_index("_row").filter(pl.col("acc") == int(account_id)).select(["_row"] + cols)
    df = lf.collect()
    if df.height == 0:
        raise ValueError(f"在 {P4.ROOM_NAME[room]} 逐半庄表里找不到该账号（表里只收至少 21 个半庄的账号）")
    df = df.sort("pos")
    rows = df["_row"].to_numpy().astype(np.int64)
    dates = df["date"].to_numpy().astype(np.int64)
    y = df["y"].to_numpy().astype(np.float64)
    L = df["L"].to_numpy().astype(np.float64)
    if level == "raw":
        scores = y
    elif room == "jade" and level == "full":
        scores = df["fin"].to_numpy().astype(np.float64) - df["LA"].to_numpy().astype(np.float64)
    else:
        scores = y - L

    # 技术分：优先取扩展表（如已就绪），否则取 IND-1 原列
    tech = df["tech"].to_numpy().astype(np.float64)
    grp = df["grp"].to_numpy().astype(np.int64)
    if P4.tech_ext_active(room):
        ext_t = np.load(P4.RUN / "ext" / f"{room}_tech_ext.npy", mmap_mode="r")
        ext_g = np.load(P4.RUN / "ext" / f"{room}_grp_ext.npy", mmap_mode="r")
        tech = np.array(ext_t[rows], dtype=np.float64)
        grp = np.array(ext_g[rows], dtype=np.int64)

    # 打法计数（mmap 只读，零大内存开销）
    num_p = P4.RUN / f"style_{room}_NUM.npy"
    den_p = P4.RUN / f"style_{room}_DEN.npy"
    style_num, style_den = None, None
    if num_p.exists() and den_p.exists():
        nm = np.load(num_p, mmap_mode="r")
        dn = np.load(den_p, mmap_mode="r")
        style_num = np.array(nm[rows], dtype=np.float64)
        style_den = np.array(dn[rows], dtype=np.float64)

    keep = np.isfinite(scores)
    n_dropped = int((~keep).sum())
    dates, scores = dates[keep], scores[keep]
    tech = tech[keep]
    grp = grp[keep]
    if style_num is not None:
        style_num, style_den = style_num[keep], style_den[keep]

    if upto is not None:
        if upto < 1:
            raise ValueError("upto 必须为正整数")
        dates, scores = dates[:upto], scores[:upto]
        tech, grp = tech[:upto], grp[:upto]
        if style_num is not None:
            style_num, style_den = style_num[:upto], style_den[:upto]

    gg = grp[grp >= 0]
    tg = int(gg[0]) if len(gg) else None
    fold = int(fold_of(np.array([int(account_id)]))[0])
    return dict(
        room=room,
        dates=dates,
        scores=scores,
        tech=tech if np.isfinite(tech).any() else None,
        style_num=style_num,
        style_den=style_den,
        tech_group=tg,
        account_fold=fold,
        n_dropped=n_dropped,
        level=level,
    )


def _date_to_int_days(arr) -> np.ndarray:
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.int64)
    if np.issubdtype(a.dtype, np.datetime64):
        return a.astype("datetime64[D]").astype(np.int64)
    # 字符串日期如 "2024-01-05" 或数字字符串
    out = np.empty(len(a), dtype=np.int64)
    for i, x in enumerate(a):
        s = str(x).strip()
        try:
            out[i] = int(float(s))
        except ValueError:
            out[i] = int(np.datetime64(s[:10], "D").astype(np.int64))
    return out


def load_external_table(path: str | Path, style_keys: list[str] | None = None, upto: int | None = None) -> dict:
    """读取外部逐半庄表（CSV 或 Parquet）。
    必备列：日期（date / 日期）、修正后得分（score / c / 得分 / 修正后得分）；
    可选列：技术分（tech / 技术分）、评分网络组（tech_group / grp）、
            26 项逐半庄打法计数（<key>_num 与 <key>_den，或 num_0..num_25 与 den_0..den_25）。"""
    import polars as pl
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到外部文件：{p}")
    df = pl.read_parquet(p) if p.suffix.lower() in (".parquet", ".pq") else pl.read_csv(p)
    cols = set(df.columns)

    def pick_col(cands):
        for c in cands:
            if c in cols:
                return c
        return None

    c_date = pick_col(["date", "日期"])
    c_score = pick_col(["score", "c", "修正后得分", "得分"])
    if c_date is None or c_score is None:
        raise ValueError(f"外部表须含日期列（date/日期）与得分列（score/c/修正后得分/得分）；现有列：{df.columns}")
    dates = _date_to_int_days(df[c_date].to_numpy())
    scores = df[c_score].to_numpy().astype(np.float64)

    c_tech = pick_col(["tech", "技术分"])
    tech = df[c_tech].to_numpy().astype(np.float64) if c_tech else None
    c_grp = pick_col(["tech_group", "grp"])
    tg = None
    if c_grp is not None:
        garr = df[c_grp].to_numpy()
        gok = [int(v) for v in garr if v is not None and np.isfinite(float(v)) and int(v) >= 0]
        tg = gok[0] if gok else None

    style_num, style_den = None, None
    if style_keys and all(f"{k}_num" in cols and f"{k}_den" in cols for k in style_keys):
        style_num = np.column_stack([df[f"{k}_num"].to_numpy().astype(np.float64) for k in style_keys])
        style_den = np.column_stack([df[f"{k}_den"].to_numpy().astype(np.float64) for k in style_keys])
    elif all(f"num_{j}" in cols and f"den_{j}" in cols for j in range(26)):
        style_num = np.column_stack([df[f"num_{j}"].to_numpy().astype(np.float64) for j in range(26)])
        style_den = np.column_stack([df[f"den_{j}"].to_numpy().astype(np.float64) for j in range(26)])

    # 逐场的各列一律先按日期排好（稳定排序：同一天的各场保持文件里的先后），再取时间上最早的 upto 场；
    # 文件里的行不一定按时间排列，先截断再排序会取错场次。
    if upto is not None and upto < 1:
        raise ValueError("upto 必须为正整数")
    order = np.argsort(dates, kind="stable")
    dates, scores = dates[order], scores[order]
    if tech is not None:
        tech = tech[order]
    if style_num is not None:
        style_num, style_den = style_num[order], style_den[order]
    if upto is not None:
        dates, scores = dates[:upto], scores[:upto]
        if tech is not None:
            tech = tech[:upto]
        if style_num is not None:
            style_num, style_den = style_num[:upto], style_den[:upto]

    return dict(dates=dates, scores=scores, tech=tech, style_num=style_num, style_den=style_den, tech_group=tg, account_fold=None)


# ---------------------------------------------------------------------------------------------------------------
# 内部计算辅助
# ---------------------------------------------------------------------------------------------------------------
def _s2(prm: dict, room: str, level: str, fk) -> float:
    tab = prm["raw"]["s2"][room]
    key = {"old": "corrected", "full": "corrected"}.get(level, level) if room == "throne" else level
    if key not in tab:
        raise ValueError(f"{room} 没有修正口径 {level}")
    v = tab[key]
    return float(v[str(fk)]) if isinstance(v, dict) else float(v)


def _room_pct(pop: PP.Pop, lab: str, m: float, d: float, fk) -> float | None:
    if not pop.d["mix"].get(lab):
        return None
    xs = m + d * _GH_X
    return float((pop.mix_cdf(lab, xs, fk) * _GH_W).sum())


def _bin_info(pop: PP.Pop, lab: str, Nl: float) -> dict:
    lst = pop.series[lab]
    Ns = [k[0] for k in lst]
    lo = max([N for N in Ns if N <= Nl + 1e-9], default=Ns[0])
    hi = min([N for N in Ns if N >= Nl - 1e-9], default=Ns[-1])
    nacc = {N: pop.cells[k]["n_acc"] for k in lst for N in [k[0]]}
    return dict(lookup_N=float(Nl), bins=[int(lo), int(hi)], n_acc=[int(nacc[lo]), int(nacc[hi])], table_range=[int(Ns[0]), int(Ns[-1])], out_of_range=bool(Nl > Ns[-1] + 1e-6))


def _style_halves(dates_w: np.ndarray, num_w: np.ndarray, den_w: np.ndarray, consts, tech_w: np.ndarray | None = None, tech_off: float = 0.0) -> dict:
    """按打牌日单双分 A/B 两半算打法特征 z（每半 k/2）与可选技术分均值；若窗口内只有同一天则退回序号单双。"""
    nw = len(dates_w)
    hd = dates_w.astype(np.int64) & 1
    mA = hd == 0
    fallback = False
    if not mA.any() or mA.all():
        mA = (np.arange(nw) & 1) == 0
        fallback = True
    mB = ~mA
    nA, nB = int(mA.sum()), int(mB.sum())
    zA = SY.zfun(num_w[mA].sum(0), den_w[mA].sum(0), consts, kfac=0.5)
    zB = SY.zfun(num_w[mB].sum(0), den_w[mB].sum(0), consts, kfac=0.5)
    z = 0.5 * (zA + zB)
    nu_n = 4.0 / (1.0 / nA + 1.0 / nB)
    out = dict(nA=nA, nB=nB, nu_n=float(nu_n), z=z, zA=zA, zB=zB, split_fallback=fallback)
    if tech_w is not None:
        tA = float(np.mean(tech_w[mA])) - tech_off
        tB = float(np.mean(tech_w[mB])) - tech_off
        out.update(tA=tA, tB=tB, t_avg=0.5 * (tA + tB), t_raw=float(np.mean(tech_w)) - tech_off)
    return out


def _tech_prior_clamped(tp: TE.TechPop, lab: str, Nl: float, fk) -> tuple[dict, bool]:
    """技术分版先验：记录长于技术分人群表最长档时截到最长档，不外推，并返回 out_of_range 标志。"""
    lo, hi = min(k[0] for k in tp.series[lab]), max(k[0] for k in tp.series[lab])
    Nl_c = float(np.clip(Nl, lo, hi))
    return tp.prior(lab, Nl_c, fk, "prod"), bool(Nl > hi + 1e-6)


def _eval_window_models(
    prm: dict, room: str, fam_key: str, pop: PP.Pop, lab: str, Nl: float, nw: int, n_total: int,
    x: float, dates_w: np.ndarray, tech_w: np.ndarray | None, num_w: np.ndarray | None, den_w: np.ndarray | None,
    s2: float, s2_ref: float, shift: float, fk, tech_group: int | None, vfun=None,
) -> dict:
    """为一个窗口计算所有可用的模型后验（S、tech、S0）并按第一步规则与动态覆盖给出主选用项。"""
    has_tech = tech_w is not None and len(tech_w) == nw and bool(np.isfinite(tech_w).all())
    has_style = (num_w is not None and den_w is not None and len(num_w) == nw and len(den_w) == nw
                 and bool(np.isfinite(num_w).all()) and bool(np.isfinite(den_w).all()))
    gm = prm["raw"].get("tech_group_mean", {}).get(room, {})
    wflags: list[str] = []
    if has_tech:
        if tech_group is None:
            off = float(np.mean([gm.get("0", 0.0), gm.get("1", 0.0)]))
            wflags.append("评分网络组未指定：技术分偏移取两组平均")
        else:
            off = float(gm.get(str(int(tech_group)), 0.0))
    else:
        off = 0.0

    models: dict[str, dict] = {}
    sp_dict = prm["syn"].get(fam_key, {})
    tp: TE.TechPop | None = prm["tech"].get(room)
    consts = prm["consts"].get(room)
    coef_room = prm["coefs"].get(room, {})
    use_s_step1 = bool(prm["raw"].get("step1_use_S", {}).get(room, True))

    # 1. 合成分 S（技术分 + 打法计数）
    if has_tech and has_style and "S" in sp_dict and "S" in coef_room and sp_dict["S"].has(lab, Nl):
        spS: PS.SPop = sp_dict["S"]
        sh = _style_halves(dates_w, num_w, den_w, consts, tech_w, off)
        F_S = np.concatenate([[sh["t_avg"]], sh["z"]])[None, :]
        Sbar = float(coef_room["S"].apply(F_S, str(fk), nw)[0])
        prS = spS.prior(lab, Nl, fk, pop, "prod", w=nw, vfun=vfun)
        muS_L = prS["mu"] + shift
        rho_n = float(np.clip(prS["cxS"] / np.sqrt(max(s2_ref * prS["sig2"], 1e-12)), -0.95, 0.95))
        cn = rho_n * np.sqrt(s2 * prS["sig2"]) / nw
        mS, dS = PS.post_syn(x, nw, Sbar, prS["sig2"] / sh["nu_n"], muS_L, prS["V"], prS["muS"], prS["VS"], prS["C"], s2, cn)
        mS, dS = float(mS), float(dS)
        lo_s, hi_s = spS.range(lab)
        sflags = list(wflags)
        if sh["split_fallback"]:
            sflags.append("窗口内打牌日单一：打法特征两半改按序号单双切分")
        if Nl > hi_s + 1e-6:
            sflags.append(f"记录长于合成分 S 人群表最长档（{hi_s}）：按最长档参数给出，不外推")
        models["S"] = dict(
            method="S", label="加合成分 S（技术分 + 26 项打法特征）", post_mean=mS, post_sd=dS,
            R=float(1.0 - dS ** 2 / prS["V"]), prior_mu=muS_L, prior_V=float(prS["V"]),
            ci80=[mS - Z80 * dS, mS + Z80 * dS], ci95=[mS - Z95 * dS, mS + Z95 * dS],
            pct_same=float(norm.cdf((mS - muS_L) / np.sqrt(prS["V"] + dS * dS))),
            pct_room=_room_pct(pop, lab, mS - shift, dS, fk),
            score_val=Sbar, out_of_range=bool(Nl > hi_s + 1e-6), table_range=[int(lo_s), int(hi_s)], flags=sflags,
        )

    # 2. 技术分版（IND-3 二元正态，扩到扩展覆盖）
    if has_tech and tp is not None and lab in tp.series and Nl >= min(k[0] for k in tp.series[lab]) - 1e-6:
        prT, oor_t = _tech_prior_clamped(tp, lab, Nl, fk)
        muT_L = prT["mu"] + shift
        tbar = float(np.mean(tech_w)) - off
        cn = tp.rho_w * np.sqrt(s2 * prT["sigt2"]) / nw
        mT, dT = PO.post_tech(x, nw, tbar, nw, muT_L, prT["V"], prT["muT"], prT["VT"], prT["C"], s2, prT["sigt2"], cn)
        mT, dT = float(mT), float(dT)
        lo_t, hi_t = min(k[0] for k in tp.series[lab]), max(k[0] for k in tp.series[lab])
        tflags = list(wflags)
        if oor_t:
            tflags.append(f"记录长于技术分人群表最长档（{hi_t}）：按最长档参数给出，不外推")
        models["tech"] = dict(
            method="tech", label="加逐手技术分", post_mean=mT, post_sd=dT,
            R=float(1.0 - dT ** 2 / prT["V"]), prior_mu=muT_L, prior_V=float(prT["V"]),
            ci80=[mT - Z80 * dT, mT + Z80 * dT], ci95=[mT - Z95 * dT, mT + Z95 * dT],
            pct_same=float(norm.cdf((mT - muT_L) / np.sqrt(prT["V"] + dT * dT))),
            pct_room=_room_pct(pop, lab, mT - shift, dT, fk),
            score_val=tbar, out_of_range=oor_t, table_range=[int(lo_t), int(hi_t)], flags=tflags,
        )

    # 3. 只用打法特征合成分 S₀
    if has_style and "S0" in sp_dict and "S0" in coef_room and sp_dict["S0"].has(lab, Nl):
        sp0: PS.SPop = sp_dict["S0"]
        sh = _style_halves(dates_w, num_w, den_w, consts)
        S0bar = float(coef_room["S0"].apply(sh["z"][None, :], str(fk), nw)[0])
        pr0 = sp0.prior(lab, Nl, fk, pop, "prod", w=nw, vfun=vfun)
        mu0_L = pr0["mu"] + shift
        rho_n = float(np.clip(pr0["cxS"] / np.sqrt(max(s2_ref * pr0["sig2"], 1e-12)), -0.95, 0.95))
        cn = rho_n * np.sqrt(s2 * pr0["sig2"]) / nw
        m0, d0 = PS.post_syn(x, nw, S0bar, pr0["sig2"] / sh["nu_n"], mu0_L, pr0["V"], pr0["muS"], pr0["VS"], pr0["C"], s2, cn)
        m0, d0 = float(m0), float(d0)
        lo_0, hi_0 = sp0.range(lab)
        zflags = []
        if sh["split_fallback"]:
            zflags.append("窗口内打牌日单一：打法特征两半改按序号单双切分")
        if Nl > hi_0 + 1e-6:
            zflags.append(f"记录长于打法合成分 S₀ 人群表最长档（{hi_0}）：按最长档参数给出，不外推")
        models["S0"] = dict(
            method="S0", label="加打法特征合成分 S₀（无完整技术分）", post_mean=m0, post_sd=d0,
            R=float(1.0 - d0 ** 2 / pr0["V"]), prior_mu=mu0_L, prior_V=float(pr0["V"]),
            ci80=[m0 - Z80 * d0, m0 + Z80 * d0], ci95=[m0 - Z95 * d0, m0 + Z95 * d0],
            pct_same=float(norm.cdf((m0 - mu0_L) / np.sqrt(pr0["V"] + d0 * d0))),
            pct_room=_room_pct(pop, lab, m0 - shift, d0, fk),
            score_val=S0bar, out_of_range=bool(Nl > hi_0 + 1e-6), table_range=[int(lo_0), int(hi_0)], flags=zflags,
        )

    # 动态主选用：S / tech（按第一步取舍） → S₀ → tech → none
    chosen = None
    reason = ""
    if "S" in models and "tech" in models:
        if use_s_step1:
            chosen = "S"
            reason = "窗口内技术分与打法计数齐全，按第一步主检验结论采用合成分 S"
        else:
            chosen = "tech"
            reason = "窗口内技术分与打法计数齐全；按第一步扩展覆盖事先写定的检验线，S 未在全部合并行上显著优于技术分，成品采用技术分（S 的数另附参考）"
    elif "S" in models:
        chosen = "S"
        reason = "窗口内技术分与打法计数齐全，采用合成分 S"
    elif "S0" in models:
        chosen = "S0"
        reason = "窗口内技术分不齐全或未提供，退回只用 26 项打法特征的合成分 S₀"
    elif "tech" in models:
        chosen = "tech"
        reason = "窗口内只有技术分、未提供打法计数，采用技术分版"
    else:
        chosen = "none"
        reason = "未提供打法计数与技术分（或记录短于模型表最短档），无模型增量"

    return dict(chosen=chosen, reason=reason, models=models, has_tech=has_tech, has_style=has_style)


# ---------------------------------------------------------------------------------------------------------------
# 核心评价函数
# ---------------------------------------------------------------------------------------------------------------
def evaluate_record(
    room: str,
    dates,
    scores,
    tech=None,
    style_num=None,
    style_den=None,
    complete: bool = False,
    p: str | float = "main",
    level: str = "old",
    account_fold: int | None = None,
    tech_group: int | None = None,
    params: dict | None = None,
) -> dict:
    """对一份逐半庄记录给出完整的四部分评价（只看成绩记录 / 加上打法信息 / 预计接下来的水平 / 水平有没有在变）。"""
    if room not in ("throne", "jade"):
        raise ValueError("room 只能是 throne 或 jade")
    if level not in ("old", "full", "raw"):
        raise ValueError("level 只能是 old、full、raw")
    prm = params or load_params()
    dates = _date_to_int_days(dates)
    scores = np.asarray(scores, float)
    if len(dates) != len(scores):
        raise ValueError("dates 与 scores 长度不同")
    tarr = None if tech is None else np.asarray(tech, float)
    if tarr is not None and len(tarr) != len(scores):
        raise ValueError("tech 与 scores 长度不同")
    snum = None if style_num is None else np.asarray(style_num, float)
    sden = None if style_den is None else np.asarray(style_den, float)
    if (snum is None) != (sden is None):
        raise ValueError("style_num 与 style_den 须同时提供")
    if snum is not None and (snum.shape != (len(scores), 26) or sden.shape != (len(scores), 26)):
        raise ValueError("style_num 与 style_den 形状应为 (半庄数, 26)")

    # 若日期乱序，按日期稳定排序
    if len(dates) > 1 and np.any(dates[1:] < dates[:-1]):
        order = np.argsort(dates, kind="stable")
        dates, scores = dates[order], scores[order]
        tarr = None if tarr is None else tarr[order]
        if snum is not None:
            snum, sden = snum[order], sden[order]

    ok = np.isfinite(scores)
    n_nan = int((~ok).sum())
    dates, scores = dates[ok], scores[ok]
    tarr = None if tarr is None else tarr[ok]
    if snum is not None:
        snum, sden = snum[ok], sden[ok]

    n = len(scores)
    flags: list[str] = []
    if n_nan:
        flags.append(f"{n_nan} 个半庄的得分缺失，已去掉")

    jade_complete = room == "jade" and bool(complete)
    pval, pname = WE.p_value(p) if room == "jade" else (None, "")
    fam_key = "throne" if room == "throne" else f"jade:{pname if complete else 'main'}"
    pop: PP.Pop = prm["fams"][fam_key]
    sp = pop.d["spec"]
    fk = "all" if account_fold is None else 1 - int(account_fold)
    fk_next = "all" if account_fold is None else str(int(account_fold))

    s2 = _s2(prm, room, level, fk)
    s2_ref = _s2(prm, room, "old", fk)
    shift = 0.0
    if level == "raw":
        rs = pop.d["room_stats"]
        shift = float(rs["y_mean"] - rs["c_mean"])

    # 第三步：V_D 合并表与短窗口先验方差模式
    vd_tab = prm["raw"].get("step3_vd", {})
    vd_eps = float(prm["raw"].get("step3_vd_eps", 0.05))
    vmode = prm["raw"].get("step3_vmode", {}).get(room, {}).get("vmode", "b")
    vfun = None
    if vmode == "a":
        vd_pts = {lab: float(vd_tab[f"{fam_key}:{lab}"]["pt"]) for lab in ("w1000", "w500") if f"{fam_key}:{lab}" in vd_tab}

        def vfun(lab_, N_, fold_, w_):
            Vw = pop.lookup("whole", N_, "V_day", fold_)
            if lab_ == "whole" or w_ is None or w_ >= N_ or lab_ not in vd_pts:
                return Vw
            return Vw + 0.5 * vd_pts[lab_]

    cs = np.r_[0.0, np.cumsum(scores)]
    windows: dict[str, dict] = {}
    for lab in LABELS:
        wn = W_NOM[lab]
        if lab == "whole":
            nw = n
            name = f"整段（{n} 个半庄）"
        else:
            nw = wn if (room == "throne" or complete) else int(sp["w_data"][str(wn)])
            name = f"最近 {nw} 个半庄" + (f"（相当于完整记录最近 {wn} 个）" if (room == "jade" and not complete) else "")
        if n < nw or nw < 2:
            windows[lab] = dict(ok=False, label=lab, name=name, reason=f"记录只有 {n} 个半庄，不足 {nw} 个")
            continue
        Nl = pval * n if jade_complete else float(n)
        lo, hi = pop.range(lab)
        if Nl < lo - 1e-6:
            full_lo = f"{lo / pval:.0f}" if jade_complete else f"{lo}"
            windows[lab] = dict(ok=False, label=lab, name=name, reason=f"记录短于人群表最短档（{full_lo} 个半庄）")
            continue
        wflags: list[str] = []
        if Nl > hi + 1e-6:
            wflags.append(f"记录长于人群表最长档（{hi}）：先验取最长档的值，不外推")
        x = float((cs[n] - cs[n - nw]) / nw)
        mu = float(pop.lookup(lab, Nl, "mu", fk)) + shift
        V = float(pop.lookup(lab, Nl, "V_day", fk)) if vfun is None else float(vfun(lab, Nl, fk, nw))
        nv = s2 / nw
        R = float(V / (V + nv))
        m = float(mu + R * (x - mu))
        d = float(np.sqrt(V * nv / (V + nv)))
        binfo = _bin_info(pop, lab, Nl)

        sl = slice(n - nw, n)
        mod = _eval_window_models(
            prm, room, fam_key, pop, lab, Nl, nw, n, x,
            dates[sl],
            None if tarr is None else tarr[sl],
            None if snum is None else snum[sl],
            None if sden is None else sden[sl],
            s2, s2_ref, shift, fk, tech_group, vfun=vfun,
        )
        res_w = dict(
            ok=True, label=lab, name=name, n=nw,
            n_eq=(nw / pval if (room == "jade" and not complete) else float(nw)),
            x=x, date_first=int(dates[n - nw]), date_last=int(dates[n - 1]),
            prior_mu=mu, prior_V=V, s2=s2, R=R, post_mean=m, post_sd=d,
            ci80=[m - Z80 * d, m + Z80 * d], ci95=[m - Z95 * d, m + Z95 * d],
            pct_same=float(norm.cdf((m - mu) / np.sqrt(V + d * d))),
            pct_room=_room_pct(pop, lab, m - shift, d, fk),
            bin=binfo, flags=wflags, model=mod,
        )
        windows[lab] = res_w

    # ---- 第一部分：只看成绩记录（数学上有保证）
    w0 = windows["whole"]
    if w0["ok"]:
        part1 = dict(
            ok=True,
            object="整段记录期间的平均水平",
            n=w0["n"], x=w0["x"], s2=w0["s2"],
            prior_mu=w0["prior_mu"], prior_V=w0["prior_V"], R=w0["R"],
            post_mean=w0["post_mean"], post_sd=w0["post_sd"],
            ci80=w0["ci80"], ci95=w0["ci95"],
            pct_same=w0["pct_same"], pct_room=w0["pct_room"],
            bin=w0["bin"], flags=list(w0["flags"]),
            basis=_basis_part1(room, complete, pval, w0["bin"]),
        )
        if room == "jade" and "alpha" in prm["raw"]:       # IND-FINAL 起的参数文件没有 alpha、beta（玉之间的结果量本身就是终局成绩）；旧参数文件才有换算
            a_, b_ = float(prm["raw"]["alpha"]), float(prm["raw"]["beta"])
            part1["final_scale"] = dict(
                post_mean=a_ + b_ * w0["post_mean"],
                ci80=[a_ + b_ * w0["ci80"][0], a_ + b_ * w0["ci80"][1]],
                ci95=[a_ + b_ * w0["ci95"][0], a_ + b_ * w0["ci95"][1]],
                alpha=a_, beta=b_,
            )
    else:
        part1 = dict(ok=False, object="整段记录期间的平均水平", reason=w0["reason"], basis="记录不足，未进入评价范围")

    # ---- 第二部分：加上打法信息（靠模型）
    if w0["ok"]:
        mod0 = w0["model"]
        ch = mod0["chosen"]
        if ch != "none":
            mc = mod0["models"][ch]
            part2 = dict(
                ok=True,
                object="整段记录期间的平均水平",
                method=ch, method_label=mc["label"], reason=mod0["reason"],
                post_mean=mc["post_mean"], post_sd=mc["post_sd"], R=mc["R"],
                sd_ratio_vs_results=float(mc["post_sd"] / w0["post_sd"]),
                ci80=mc["ci80"], ci95=mc["ci95"],
                pct_same=mc["pct_same"], pct_room=mc["pct_room"],
                out_of_range=mc["out_of_range"], table_range=mc["table_range"],
                flags=list(mc["flags"]),
                all_models={k: {kk: vv for kk, vv in mv.items() if kk != "flags"} for k, mv in mod0["models"].items()},
                basis=_basis_part2(room, complete, pval, ch, mc["table_range"], mc["out_of_range"], w0["bin"]),
            )
            if room == "jade" and "alpha" in prm["raw"]:
                a_, b_ = float(prm["raw"]["alpha"]), float(prm["raw"]["beta"])
                part2["final_scale"] = dict(
                    post_mean=a_ + b_ * mc["post_mean"],
                    ci80=[a_ + b_ * mc["ci80"][0], a_ + b_ * mc["ci80"][1]],
                    ci95=[a_ + b_ * mc["ci95"][0], a_ + b_ * mc["ci95"][1]],
                )
        else:
            part2 = dict(
                ok=False, object="整段记录期间的平均水平", method="none",
                method_label="无打法/技术分信息", reason=mod0["reason"],
                post_mean=w0["post_mean"], post_sd=w0["post_sd"], R=w0["R"],
                ci80=w0["ci80"], ci95=w0["ci95"],
                basis="未提供打法计数与技术分，第二部分与第一部分相同",
            )
    else:
        part2 = dict(ok=False, object="整段记录期间的平均水平", method="none", reason=w0["reason"], basis="记录不足，未进入评价范围")

    # ---- 第三部分：预计接下来的水平（第二步向前看回归）
    part3 = _eval_next_level(prm, room, complete, pval, w0, fk_next, shift, level)

    # ---- 第四部分：水平有没有在变（两段之差 + 最近 1,000 / 最近 500 平均水平）
    diffs: dict[str, dict] = {}
    for lab in DIFF_LABELS:
        wn = W_NOM[lab]
        nw = wn if (room == "throne" or complete) else int(sp["w_data"][str(wn)])
        vkey = f"{fam_key}:{lab}"
        if n < 2 * nw or vkey not in vd_tab:
            diffs[lab] = dict(
                ok=False, label=lab,
                name=f"最近 {nw} 个 减 其前 {nw} 个" + (f"（相当于完整记录 {wn} 对 {wn} 个）" if (room == "jade" and not complete) else ""),
                reason=(f"记录只有 {n} 个半庄，不足两段共 {2 * nw} 个" if n < 2 * nw else "人群表无该项 V_D"),
            )
            continue
        Nl = pval * n if jade_complete else float(n)
        vd = vd_tab[vkey]
        VD, VD_lo, VD_hi = float(vd["pt"]), float(vd["lo"]), float(vd["hi"])
        point_zero = bool(vd.get("zero", VD < vd_eps))
        xL = float((cs[n] - cs[n - nw]) / nw)
        xP = float((cs[n - nw] - cs[n - 2 * nw]) / nw)
        raw_diff = xL - xP
        dmu = float(pop.lookup(lab, Nl, "dmu_LP", fk)) if pop.has(lab, "dmu_LP") else 0.0
        nvD = 2.0 * s2 / nw

        def _diff_post(v_val: float) -> dict:
            R_ = float(v_val / (v_val + nvD))
            m_ = float(dmu + R_ * (raw_diff - dmu))
            d_ = float(np.sqrt(max(v_val * nvD / (v_val + nvD), 1e-12)))
            return dict(VD=v_val, R=R_, post_mean=m_, post_sd=d_, ci80=[m_ - Z80 * d_, m_ + Z80 * d_], ci95=[m_ - Z95 * d_, m_ + Z95 * d_], p_positive=float(norm.cdf(m_ / d_)))

        at_hi = _diff_post(max(VD_hi, 1e-9))
        at_lo = _diff_post(VD_lo) if VD_lo >= vd_eps else None
        binfo_d = _bin_info(pop, lab, Nl) if lab in pop.series else dict(lookup_N=float(Nl), bins=[], n_acc=[], table_range=[], out_of_range=False)
        entry = dict(
            ok=True, label=lab,
            name=f"最近 {nw} 个 减 其前 {nw} 个" + (f"（相当于完整记录 {wn} 对 {wn} 个）" if (room == "jade" and not complete) else ""),
            n_each=nw, x_last=xL, x_prev=xP, raw_diff=raw_diff, prior_dmu=dmu,
            VD=VD, VD_ci=[VD_lo, VD_hi], nvD=nvD, point_is_zero=point_zero,
            at_hi=at_hi, at_lo=at_lo, vd_n_cells=vd.get("n_cells"), vd_n_acc=vd.get("n_acc"), vd_source=vd.get("source", ""),
            bin=binfo_d,
        )
        if point_zero:
            entry.update(verdict="看不出变化", R=0.0, post_mean=None, post_sd=None, ci80=None, ci95=None, p_positive=None)
        else:
            pt_res = _diff_post(VD)
            entry.update(verdict="见后验估计", R=pt_res["R"], post_mean=pt_res["post_mean"], post_sd=pt_res["post_sd"],
                         ci80=pt_res["ci80"], ci95=pt_res["ci95"], p_positive=pt_res["p_positive"])
        diffs[lab] = entry

    part4 = dict(
        diff_primary=diffs["w500"],
        diff_w1000=diffs["w1000"],
        recent_w1000=windows["w1000"],
        recent_w500=windows["w500"],
        vmode=vmode,
        basis=_basis_part4(room, complete, pval, vmode, diffs["w500"], windows["w1000"]),
    )

    return dict(
        room=room,
        room_name=P4.ROOM_NAME[room],
        n_games=n,
        level=level,
        complete=bool(complete),
        p=pname,
        p_val=pval,
        family=fam_key,
        fold_used=fk,
        fold_next_used=fk_next,
        s2=s2,
        flags=flags,
        params_version=prm["raw"].get("version", ""),
        part1_results=part1,
        part2_model=part2,
        part3_next=part3,
        part4_change=part4,
        windows=windows,
    )


def _eval_next_level(prm: dict, room: str, complete: bool, pval: float | None, w0: dict, fk_next: str, shift: float, level: str) -> dict:
    if not w0["ok"]:
        return dict(ok=False, reason=w0["reason"], horizons={}, primary_K=None, basis="记录不足，未进入评价范围")
    nd = prm["raw"].get("step2_next", {}).get(room, {})
    if not nd:
        return dict(ok=False, reason="参数文件不含向前看回归", horizons={}, primary_K=None, basis="未提供回归参数")
    Nl = float(w0["bin"]["lookup_N"])
    mod0 = w0["model"]
    has_S = "S" in mod0["models"]
    has_T = "tech" in mod0["models"]
    has_S0 = "S0" in mod0["models"]

    # 玉之间 N_lookup < 260 时同时给 K = 100（主）与 K = 25（较短地平线）；较长记录与王座之间只给 K = 100
    ks = ["100"]
    if room == "jade" and Nl < 260.0 and "25" in nd:
        ks.append("25")

    horizons: dict[str, dict] = {}
    for ks_ in ks:
        if ks_ not in nd:
            continue
        K = int(ks_)
        info = nd[ks_]
        lo, hi = float(info["lo"]), float(info["hi"])
        use_S_next = bool(info.get("use_S_next", True))
        if Nl < lo - 1e-6:
            lo_txt = f"{lo / pval:.0f}" if (room == "jade" and complete and pval) else f"{lo:.0f}"
            horizons[ks_] = dict(ok=False, K=K, reason=f"记录短于向前看回归的最短截断点（{lo_txt} 个半庄）")
            continue
        # 选回归变体（与 v7_40_next_level 成品取法一致）
        if has_S and use_S_next and "P2" in info["fits"]:
            vname, x_in = "P2", mod0["models"]["S"]["post_mean"] - shift
            vdesc = "整段成绩与合成分 S 后验的向前看回归（P2）"
        elif has_T and "P2t" in info["fits"]:
            vname, x_in = "P2t", mod0["models"]["tech"]["post_mean"] - shift
            vdesc = "整段成绩与技术分后验的向前看回归（P2t）"
        elif has_S0 and "P1" in info["fits"]:
            vname, x_in = "P1", mod0["models"]["S0"]["post_mean"] - shift
            vdesc = "整段成绩与打法特征 S₀ 后验的向前看回归（P1）"
        else:
            vname, x_in = "P0", w0["post_mean"] - shift
            vdesc = "只用整段成绩后验的向前看回归（P0）"
        byf = info["fits"][vname]["by_fold"]
        par = byf.get(fk_next) or byf.get("all")
        if par is None:
            horizons[ks_] = dict(ok=False, K=K, reason=f"回归 {vname} 缺少折 {fk_next} 的参数")
            continue
        m_arr, sr_arr, sl_arr = PN.predict(par, np.array([Nl]), np.array([[x_in]]))
        m = float(m_arr[0]) + shift
        d_lvl = float(sl_arr[0])
        d_obs = float(sr_arr[0])
        oor = bool(Nl > hi + 1e-6)
        hflags = []
        if oor:
            hflags.append(f"记录长于向前看回归最长截断点（{hi:.0f}）：按最长档参数给出，不外推")
        if level == "raw":
            hflags.append("向前看回归按修正后成绩口径拟合，未修正口径只作平移近似")
        if room == "jade" and complete and pval:
            hlabel = f"接下来约 {round(K / pval):,} 个完整半庄的平均水平（对应抽样 {K} 个）"
        elif room == "jade":
            hlabel = f"接下来 {K} 个抽到的半庄的平均水平（约合完整记录 {round(K / pval):,} 个）"
        else:
            hlabel = f"接下来 {K} 个半庄的平均水平"
        item = dict(
            ok=True, K=K, horizon_label=hlabel, variant=vname, variant_label=vdesc,
            post_mean=m, post_sd=d_lvl, pred_obs_sd=d_obs,
            ci80=[m - Z80 * d_lvl, m + Z80 * d_lvl], ci95=[m - Z95 * d_lvl, m + Z95 * d_lvl],
            obs_ci80=[m - Z80 * d_obs, m + Z80 * d_obs],
            cutoff_range=[int(lo), int(hi)], out_of_range=oor, flags=hflags,
        )
        if room == "jade" and "alpha" in prm["raw"]:
            a_, b_ = float(prm["raw"]["alpha"]), float(prm["raw"]["beta"])
            item["final_scale"] = dict(post_mean=a_ + b_ * m, ci80=[a_ + b_ * item["ci80"][0], a_ + b_ * item["ci80"][1]])
        horizons[ks_] = item

    prim = "100" if ("100" in horizons and horizons["100"]["ok"]) else next((k for k, v in horizons.items() if v.get("ok")), None)
    ok_any = prim is not None
    basis = _basis_part3(room, complete, pval, horizons.get(prim) if prim else None)
    return dict(ok=ok_any, primary_K=prim, horizons=horizons, basis=basis,
                reason=("" if ok_any else next((v.get("reason", "记录不足") for v in horizons.values()), "记录不足")))


# ---------------------------------------------------------------------------------------------------------------
# 各部分依据说明
# ---------------------------------------------------------------------------------------------------------------
def _basis_part1(room: str, complete: bool, pval: float | None, b: dict) -> str:
    test_s = "IND-3 拆半与抽稀检验、IND-4 拆半/向前看基准行" if room == "throne" else (
        f"IND-3 玉之间按打牌日拆半检验与王座之间抽稀检验（完整记录按 p = {pval} 换算）" if complete else "IND-3 玉之间按打牌日拆半检验与 IND-4 基准行"
    )
    oor = "超出人群表最长档（先验取最长档、不外推）" if b["out_of_range"] else "在人群表范围内"
    return f"依据：{test_s}；人群档：记录长度 {b['lookup_N']:.0f} 处平滑值（相邻逐格档 {b['bins'][0]}–{b['bins'][1]}，账号数 {b['n_acc'][0]:,}/{b['n_acc'][1]:,}，表范围 {b['table_range'][0]}–{b['table_range'][1]}）；{oor}。"


def _basis_part2(room: str, complete: bool, pval: float | None, method: str, trange: list, oor: bool, b: dict) -> str:
    mtxt = {"S": "IND-4 第一步拆半与向前看检验（扩展覆盖合成分 S）",
            "tech": "IND-3 检验 4 与 IND-4 第一步扩展覆盖检验（逐手技术分版）",
            "S0": "IND-4 第一步全部账号拆半与向前看检验（26 项打法特征合成分 S₀）"}[method]
    conv = f"；完整记录由抽样档按 p = {pval} 换算" if (room == "jade" and complete) else ""
    oor_s = f"超出模型人群表最长档 {trange[1]}（取最长档、不外推）" if oor else f"在模型人群表范围 {trange[0]}–{trange[1]} 内"
    return f"依据：{mtxt}{conv}；人群档：记录长度 {b['lookup_N']:.0f} 处平滑值；{oor_s}。"


def _basis_part3(room: str, complete: bool, pval: float | None, h: dict | None) -> str:
    if h is None or not h.get("ok"):
        return "依据：IND-4 第二步向前看回归（记录短于最短截断点，未出预测）。"
    conv = f"；完整记录由抽样档按 p = {pval} 换算" if (room == "jade" and complete) else ""
    oor_s = f"超出回归最长截断点 {h['cutoff_range'][1]}（取最长档、不外推）" if h["out_of_range"] else f"在回归截断点范围 {h['cutoff_range'][0]}–{h['cutoff_range'][1]} 内"
    return f"依据：IND-4 第二步两折交叉向前看回归（与 IND-1 做法 2/3b 并排检验，持平或更准，选用 {h['variant']}）{conv}；{oor_s}。"


def _basis_part4(room: str, complete: bool, pval: float | None, vmode: str, d500: dict, w1000: dict) -> str:
    vm = "(b) 逐档平滑先验方差" if vmode == "b" else "(a) 整段 V + ½ V_D"
    vd_s = f"V_D = {d500['VD']:.2f} [{d500['VD_ci'][0]:.2f}, {d500['VD_ci'][1]:.2f}]（全人群合并，{d500['vd_n_cells']} 格）" if d500.get("ok") else "记录不足两段，未算两段之差"
    w_oor = ("最近 1,000 档" + ("超出人群表范围" if w1000["bin"]["out_of_range"] else f"在表范围 {w1000['bin']['table_range'][0]}–{w1000['bin']['table_range'][1]} 内")) if w1000.get("ok") else "记录不足最近 1,000 个半庄"
    conv = f"；完整记录按 p = {pval} 换算" if (room == "jade" and complete) else ""
    return f"依据：IND-4 第三步（全人群合并 V_D；短窗口先验方差按检验选用 {vm}；{vd_s}；{w_oor}{conv}）。"


# ---------------------------------------------------------------------------------------------------------------
# 两个账号比较（四部分各给“甲高于乙的把握”）
# ---------------------------------------------------------------------------------------------------------------
def _p_gt(ma: float, da: float, mb: float, db: float) -> float:
    return float(norm.cdf((ma - mb) / np.hypot(da, db)))


def compare_records(res_a: dict, res_b: dict, label_a: str = "甲", label_b: str = "乙") -> dict:
    if res_a["room"] != res_b["room"]:
        raise ValueError(f"不能跨房间直接比较：{res_a['room_name']} 与 {res_b['room_name']}")
    out = dict(room=res_a["room"], room_name=res_a["room_name"], label_a=label_a, label_b=label_b,
               n_a=res_a["n_games"], n_b=res_b["n_games"], parts={})

    # 一、只看成绩记录
    p1a, p1b = res_a["part1_results"], res_b["part1_results"]
    if p1a["ok"] and p1b["ok"]:
        out["parts"]["part1_results"] = dict(
            ok=True, title="一、只看成绩记录（数学上有保证，整段平均水平）",
            mean_a=p1a["post_mean"], sd_a=p1a["post_sd"], mean_b=p1b["post_mean"], sd_b=p1b["post_sd"],
            diff=p1a["post_mean"] - p1b["post_mean"], diff_sd=float(np.hypot(p1a["post_sd"], p1b["post_sd"])),
            p_a_gt_b=_p_gt(p1a["post_mean"], p1a["post_sd"], p1b["post_mean"], p1b["post_sd"]),
        )
    else:
        out["parts"]["part1_results"] = dict(ok=False, title="一、只看成绩记录（整段）", reason="至少一方记录不足")

    # 二、加上打法信息
    p2a, p2b = res_a["part2_model"], res_b["part2_model"]
    if p1a["ok"] and p1b["ok"]:
        out["parts"]["part2_model"] = dict(
            ok=True, title="二、加上打法信息（靠模型，整段平均水平）",
            method_a=p2a.get("method", "none"), method_b=p2b.get("method", "none"),
            mean_a=p2a["post_mean"], sd_a=p2a["post_sd"], mean_b=p2b["post_mean"], sd_b=p2b["post_sd"],
            diff=p2a["post_mean"] - p2b["post_mean"], diff_sd=float(np.hypot(p2a["post_sd"], p2b["post_sd"])),
            p_a_gt_b=_p_gt(p2a["post_mean"], p2a["post_sd"], p2b["post_mean"], p2b["post_sd"]),
        )
    else:
        out["parts"]["part2_model"] = dict(ok=False, title="二、加上打法信息（整段）", reason="至少一方记录不足")

    # 三、预计接下来的水平（主地平线 K = 100）
    p3a, p3b = res_a["part3_next"], res_b["part3_next"]
    ka = p3a.get("primary_K")
    kb = p3b.get("primary_K")
    kuse = "100" if ("100" in p3a.get("horizons", {}) and p3a["horizons"]["100"].get("ok") and "100" in p3b.get("horizons", {}) and p3b["horizons"]["100"].get("ok")) else (ka if ka == kb else None)
    if kuse is not None:
        ha, hb = p3a["horizons"][kuse], p3b["horizons"][kuse]
        out["parts"]["part3_next"] = dict(
            ok=True, title=f"三、预计接下来的水平（{ha['horizon_label']}）", K=int(kuse),
            variant_a=ha["variant"], variant_b=hb["variant"],
            mean_a=ha["post_mean"], sd_a=ha["post_sd"], mean_b=hb["post_mean"], sd_b=hb["post_sd"],
            diff=ha["post_mean"] - hb["post_mean"], diff_sd=float(np.hypot(ha["post_sd"], hb["post_sd"])),
            p_a_gt_b=_p_gt(ha["post_mean"], ha["post_sd"], hb["post_mean"], hb["post_sd"]),
        )
    else:
        out["parts"]["part3_next"] = dict(ok=False, title="三、预计接下来的水平", reason="至少一方未达到同一向前看地平线的最短记录长度")

    # 四、近期水平比较（最近 1,000 个半庄；若不足则看最近 500 个）
    p4_items = {}
    for lab, nm in (("w1000", "最近 1,000 个半庄（抽样 130 个）"), ("w500", "最近 500 个半庄（抽样 65 个）")):
        wa, wb = res_a["windows"][lab], res_b["windows"][lab]
        if wa["ok"] and wb["ok"]:
            ma_m = wa["model"]["models"][wa["model"]["chosen"]] if wa["model"]["chosen"] != "none" else wa
            mb_m = wb["model"]["models"][wb["model"]["chosen"]] if wb["model"]["chosen"] != "none" else wb
            p4_items[lab] = dict(
                ok=True, label=nm,
                results_p_a_gt_b=_p_gt(wa["post_mean"], wa["post_sd"], wb["post_mean"], wb["post_sd"]),
                results_diff=wa["post_mean"] - wb["post_mean"],
                model_p_a_gt_b=_p_gt(ma_m["post_mean"], ma_m["post_sd"], mb_m["post_mean"], mb_m["post_sd"]),
                model_diff=ma_m["post_mean"] - mb_m["post_mean"],
                method_a=wa["model"]["chosen"], method_b=wb["model"]["chosen"],
            )
        else:
            p4_items[lab] = dict(ok=False, label=nm, reason="至少一方记录长度不足该近期窗口")
    out["parts"]["part4_change"] = p4_items
    return out


# ---------------------------------------------------------------------------------------------------------------
# 中文纯文本报告排版
# ---------------------------------------------------------------------------------------------------------------
def _fm(v: float | None, d: int = 2, sign: bool = True) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _ci_str(ci: list | None, d: int = 2) -> str:
    if not ci:
        return "—"
    return f"[{_fm(ci[0], d)}, {_fm(ci[1], d)}]"


def format_report(res: dict, title: str | None = None) -> str:
    """生成固定四部分的中文纯文本个人评价报告。"""
    A: list[str] = []
    P = A.append
    unit = "完整半庄" if (res["room"] == "throne" or res["complete"]) else "抽到的半庄"
    level_s = {"old": ("牌运修正后终局得分" if res["room"] == "throne" else "旧格式牌运修正后终局成绩"),
               "full": ("牌运修正后终局得分" if res["room"] == "throne" else "完整信息牌运修正后终局成绩"),
               "raw": "原始未修正得分"}[res["level"]]
    hdr = title or f"{res['room_name']}个人实力评价报告"
    P(f"=== {hdr} ===")
    P(f"房间：{res['room_name']}｜半庄数：{res['n_games']:,} 个{unit}" + (f"（抽样比例 p = {res['p_val']}）" if res["room"] == "jade" else "")
      + f"｜计分口径：{level_s}（账号内方差 s² = {res['s2']:,.0f}）｜参数折：{res['fold_used']}｜版本：{res['params_version']}")
    if res["flags"]:
        P("提示：" + "；".join(res["flags"]))
    P("")

    # 一、只看成绩记录（数学上有保证）
    P("一、只看成绩记录（数学上有保证）")
    p1 = res["part1_results"]
    if p1["ok"]:
        pr = f"{100 * p1['pct_room']:.1f}%" if p1.get("pct_room") is not None else "—"
        P("评价对象为这段记录期间的平均水平。牌运修正后的半庄平均对其无偏，噪声方差为 s²/n，不依赖打法模型。")
        P("| 评价对象 | 半庄数 | 修正后窗口平均 | 估计（后验均值） | 后验标准差 | 80% 区间 | 95% 区间 | 看到真实差距 R | 同长度人群百分位 | 全房间被评价账号百分位 |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        P(f"| {p1['object']} | {p1['n']:,} | {_fm(p1['x'])} | {_fm(p1['post_mean'])} | {p1['post_sd']:.2f} | {_ci_str(p1['ci80'])} | {_ci_str(p1['ci95'])} | {p1['R']:.1%} | {100 * p1['pct_same']:.1f}% | {pr} |")
        if "final_scale" in p1:
            fs = p1["final_scale"]
            P(f"玉之间换算至终局成绩口径（α = {fs['alpha']:+.2f}，β = {fs['beta']:.3f}，未计换算本身误差）：估计 {_fm(fs['post_mean'])}，80% 区间 {_ci_str(fs['ci80'])}，95% 区间 {_ci_str(fs['ci95'])}。")
        if p1["flags"]:
            P("说明：" + "；".join(p1["flags"]))
    else:
        P(f"未能给出估计：{p1['reason']}。")
    P(p1["basis"])
    P("")

    # 二、加上打法信息（靠模型）
    P("二、加上打法信息（靠模型）")
    p2 = res["part2_model"]
    if p2["ok"]:
        pr2 = f"{100 * p2['pct_room']:.1f}%" if p2.get("pct_room") is not None else "—"
        P(f"评价对象同上（整段记录期间的平均水平）。所用模型：{p2['method_label']}（代码 {p2['method']}）。{p2['reason']}。")
        P("| 使用方法 | 估计（后验均值） | 后验标准差 | 相对只看成绩标准差比值 | 80% 区间 | 95% 区间 | 看到真实差距 R | 同长度人群百分位 | 全房间百分位 |")
        P("|---|---|---|---|---|---|---|---|---|")
        P(f"| {p2['method_label']} | {_fm(p2['post_mean'])} | {p2['post_sd']:.2f} | {p2['sd_ratio_vs_results']:.3f} | {_ci_str(p2['ci80'])} | {_ci_str(p2['ci95'])} | {p2['R']:.1%} | {100 * p2['pct_same']:.1f}% | {pr2} |")
        if "final_scale" in p2:
            fs = p2["final_scale"]
            P(f"玉之间换算至终局成绩口径：估计 {_fm(fs['post_mean'])}，80% 区间 {_ci_str(fs['ci80'])}，95% 区间 {_ci_str(fs['ci95'])}。")
        others = [k for k in ("S", "tech", "S0") if k in p2.get("all_models", {}) and k != p2["method"]]
        if others:
            refs = []
            for k in others:
                mv = p2["all_models"][k]
                refs.append(f"{k}：估计 {_fm(mv['post_mean'])}，标准差 {mv['post_sd']:.2f}，80% 区间 {_ci_str(mv['ci80'])}")
            P("其余可用模型对照：" + "；".join(refs) + "。")
        if p2["flags"]:
            P("说明：" + "；".join(p2["flags"]))
    else:
        P(f"未叠加打法模型：{p2['reason']}。")
    P(p2["basis"])
    P("")

    # 三、预计接下来的水平
    P("三、预计接下来的水平")
    p3 = res["part3_next"]
    if p3["ok"]:
        P("该项与“这段记录期间的平均水平”分开，预测接下来一段对局的真实平均水平（不含未来对局自身的牌运与随机起伏；另附未来实际平均得分的 80% 预测区间）。")
        P("| 预测地平线 | 所用回归 | 预计真实水平 | 水平标准差 | 80% 区间 | 95% 区间 | 未来实际均分 80% 区间 |")
        P("|---|---|---|---|---|---|---|")
        for ks_ in ("100", "25"):
            h = p3["horizons"].get(ks_)
            if not h:
                continue
            if not h["ok"]:
                P(f"| K = {ks_} | — | — | — | — | — | 未给出：{h['reason']} |")
                continue
            P(f"| {h['horizon_label']} | {h['variant']}（{h['variant_label']}） | {_fm(h['post_mean'])} | {h['post_sd']:.2f} | {_ci_str(h['ci80'])} | {_ci_str(h['ci95'])} | {_ci_str(h['obs_ci80'])} |")
            if "final_scale" in h:
                fs = h["final_scale"]
                P(f"  （K = {ks_} 玉之间换算至终局成绩口径：估计 {_fm(fs['post_mean'])}，80% 区间 {_ci_str(fs['ci80'])}。）")
            if h["flags"]:
                P(f"  说明（K = {ks_}）：" + "；".join(h["flags"]))
    else:
        P(f"未能给出预测：{p3['reason']}。")
    P(p3["basis"])
    P("")

    # 四、水平有没有在变
    P("四、水平有没有在变")
    p4 = res["part4_change"]
    P("（1）相邻两段水平之差（人群方差 V_D 一律取全部账号合并值；点估计为 0 时不输出概率、写“看不出变化”，并给出 V_D 取 95% 区间上限时的结果）：")
    P("| 比较对象 | 每段半庄数 | 两段观测差（近 − 前） | 人群 V_D [95% 区间] | 结论 / 后验之差 [80% 区间] | 近期高于前段概率 | V_D 取上限时：后验之差 [80% 区间]（概率） |")
    P("|---|---|---|---|---|---|---|")
    for dk in ("diff_primary", "diff_w1000"):
        d = p4[dk]
        if not d["ok"]:
            if dk == "diff_primary":
                P(f"| {d['name']} | — | — | — | 未给出：{d['reason']} | — | — |")
            continue
        hi = d["at_hi"]
        hi_s = f"{_fm(hi['post_mean'])} {_ci_str(hi['ci80'])}（{100 * hi['p_positive']:.1f}%）"
        if d["point_is_zero"]:
            mid_s, prob_s = "看不出变化（V_D 点估计为 0）", "不输出"
        else:
            mid_s, prob_s = f"{_fm(d['post_mean'])} {_ci_str(d['ci80'])}（R = {d['R']:.1%}）", f"{100 * d['p_positive']:.1f}%"
        P(f"| {d['name']} | {d['n_each']:,} | {_fm(d['raw_diff'])}（近 {_fm(d['x_last'])}，前 {_fm(d['x_prev'])}） | {d['VD']:.2f} [{d['VD_ci'][0]:.2f}, {d['VD_ci'][1]:.2f}] | {mid_s} | {prob_s} | {hi_s} |")

    P("")
    P("（2）近期窗口平均水平（保留最近 1,000 个与最近 500 个两档，不再保留最近 200 个档）：")
    P("| 窗口 | 窗口半庄数 | 修正后窗口平均 | 只看成绩：估计 [80% 区间]（标准差） | 加打法信息：方法与估计 [80% 区间]（标准差） |")
    P("|---|---|---|---|---|")
    for wk in ("recent_w1000", "recent_w500"):
        w = p4[wk]
        if not w["ok"]:
            P(f"| {w['name']} | — | — | 未给出：{w['reason']} | — |")
            continue
        m_ch = w["model"]["chosen"]
        if m_ch != "none":
            mv = w["model"]["models"][m_ch]
            ms = f"{m_ch}：{_fm(mv['post_mean'])} {_ci_str(mv['ci80'])}（{mv['post_sd']:.2f}）"
        else:
            ms = "无打法/技术分信息"
        P(f"| {w['name']} | {w['n']:,} | {_fm(w['x'])} | {_fm(w['post_mean'])} {_ci_str(w['ci80'])}（{w['post_sd']:.2f}） | {ms} |")
    P(p4["basis"])
    return "\n".join(A)


def format_compare(cmp: dict) -> str:
    """生成两个账号四部分比较的中文纯文本报告。"""
    la, lb = cmp["label_a"], cmp["label_b"]
    A = [f"=== 两账号比较：{la}（{cmp['n_a']:,} 半庄）对 {lb}（{cmp['n_b']:,} 半庄）｜{cmp['room_name']} ===",
         f"把握定义：Φ((甲后验均值 − 乙后验均值) ÷ √(甲后验方差 + 乙后验方差))，即“{la}高于{lb}”的后验概率。",
         "",
         f"| 部分 | {la} 估计 ± 标准差 | {lb} 估计 ± 标准差 | 之差（{la} − {lb}） | {la} 高于 {lb} 的把握 | 说明 |",
         "|---|---|---|---|---|---|"]
    p1 = cmp["parts"]["part1_results"]
    if p1["ok"]:
        A.append(f"| {p1['title']} | {_fm(p1['mean_a'])} ± {p1['sd_a']:.2f} | {_fm(p1['mean_b'])} ± {p1['sd_b']:.2f} | {_fm(p1['diff'])} ± {p1['diff_sd']:.2f} | {100 * p1['p_a_gt_b']:.1f}% | 数学上有保证 |")
    else:
        A.append(f"| {p1['title']} | — | — | — | — | {p1['reason']} |")
    p2 = cmp["parts"]["part2_model"]
    if p2["ok"]:
        A.append(f"| {p2['title']} | {_fm(p2['mean_a'])} ± {p2['sd_a']:.2f} | {_fm(p2['mean_b'])} ± {p2['sd_b']:.2f} | {_fm(p2['diff'])} ± {p2['diff_sd']:.2f} | {100 * p2['p_a_gt_b']:.1f}% | 方法：{la}={p2['method_a']}，{lb}={p2['method_b']} |")
    else:
        A.append(f"| {p2['title']} | — | — | — | — | {p2['reason']} |")
    p3 = cmp["parts"]["part3_next"]
    if p3["ok"]:
        A.append(f"| {p3['title']} | {_fm(p3['mean_a'])} ± {p3['sd_a']:.2f} | {_fm(p3['mean_b'])} ± {p3['sd_b']:.2f} | {_fm(p3['diff'])} ± {p3['diff_sd']:.2f} | {100 * p3['p_a_gt_b']:.1f}% | 回归：{la}={p3['variant_a']}，{lb}={p3['variant_b']} |")
    else:
        A.append(f"| {p3['title']} | — | — | — | — | {p3['reason']} |")
    for lab, item in cmp["parts"]["part4_change"].items():
        if item["ok"]:
            A.append(f"| 四、近期水平（{item['label']}） | — | — | 只看成绩 {_fm(item['results_diff'])} / 加模型 {_fm(item['model_diff'])} | 只看成绩 {100 * item['results_p_a_gt_b']:.1f}% / 加模型 {100 * item['model_p_a_gt_b']:.1f}% | 模型：{la}={item['method_a']}，{lb}={item['method_b']} |")
        else:
            A.append(f"| 四、近期水平（{item['label']}） | — | — | — | — | {item['reason']} |")
    return "\n".join(A)
