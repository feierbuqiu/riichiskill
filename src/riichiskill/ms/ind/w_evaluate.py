"""IND-3 第四步：按记录窗口评价一个账号（evaluate_windows）。

输入是调用者给的一份内存记录（每个半庄的日期、牌运修正后的得分、可选的技术分）；不读牌谱、不联网、不查昵称；参数文件 ~/riichiskill/ms/runs/ind3/params_windows.json
（v6_50_build_params.py 生成：人群表的平滑拟合、每个修正口径的账号内方差、技术分版的比值）。

评价对象 = 账号在一段记录里的平均水平：整段、最近 1000 个、最近 500 个、最近 200 个（王座之间与玉之间完整记录按完整半庄数；玉之间抽样记录按抽到的半庄数 = 130、65、26 个，
对应完整记录的 1000、500、200 个）。每个窗口：
  后验 L | 数据 ~ 正态–正态：先验 N(μ, V)（同样长度记录的人群，人群表平滑值），观测 x̄ | L ~ N(L, s²/n)，s² = 该修正口径下账号内方差的人群值；
  R = V ÷ (V + s²/n)；后验均值 = μ + R(x̄ − μ)；后验方差 = V (s²/n) ÷ (V + s²/n)；80%、95% 区间 = 后验均值 ± z × 后验标准差；
  百分位（同长度记录的人群）= Φ((后验均值 − μ) ÷ √(V + 后验方差))；百分位（该房间被评价的全部账号）= 正态混合分布的累积分布在后验上的期望；
  最近 w 个与前 w 个之差：先验 N(dμ, V_D)（V_D = 两段水平之差的人群方差），观测 = 两段平均之差，噪声方差 2 s²/w；
  技术分版（有技术分、记录不超过技术分覆盖的长度时）：二元正态，技术分当作额外的先验信息，噪声之间的相关取账号内的半庄层面相关。
complete=True 的玉之间记录：窗口按完整半庄数，人群数取抽样档（记录长度 × p 处的平滑值），噪声按完整半庄数 s²/n。
小于人群表最短档的记录不评价（窗口标 ok = False）；长于最长档的记录先验取最长档的值（不外推，带标记）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from . import w_paths as WP
from . import w_pop as PP
from . import w_post as PO
from . import w_tech as TE

PARAMS_FILE = WP.RUN / "params_windows.json"
LABELS = ("whole", "w1000", "w500", "w200")
W_NOM = {"whole": None, "w1000": 1000, "w500": 500, "w200": 200}
DIFF_LABELS = ("w500", "w200")
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(15)
_GH_W = _GH_W / _GH_W.sum()
_CACHE: dict = {}
Z80, Z95 = PO.Z80, PO.Z95


def params_from_dict(d: dict) -> dict:
    fams = {k: PP.Pop(v) for k, v in d["families"].items()}
    techs = {}
    for room, td in d.get("tech", {}).items():
        techs[room] = TE.TechPop(td, fams["throne"] if room == "throne" else fams["jade:main"])
    return dict(raw=d, fams=fams, tech=techs)


def load_params(path=None) -> dict:
    path = Path(path) if path else PARAMS_FILE
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = params_from_dict(json.loads(path.read_text(encoding="utf-8")))
    return _CACHE[key]


def p_value(p) -> tuple[float, str]:
    if isinstance(p, str):
        return WP.P_SETS[p], p
    for k, v in WP.P_SETS.items():
        if abs(v - float(p)) < 1e-9:
            return v, k
    raise ValueError(f"p 只能取 {WP.P_SETS}")


def _s2(prm: dict, room: str, level: str, fk) -> float:
    tab = prm["raw"]["s2"][room]
    key = {"old": "corrected", "full": "corrected"}.get(level, level) if room == "throne" else level
    if key not in tab:
        raise ValueError(f"{room} 没有修正口径 {level}")
    v = tab[key]
    return float(v[str(fk)]) if isinstance(v, dict) else float(v)


def _room_pct(pop: PP.Pop, lab: str, m: float, d: float, fk) -> float:
    """该房间被评价的全部账号里，水平低于该账号的比例：在后验（正态）上对混合分布的累积分布取期望。"""
    xs = m + d * _GH_X
    return float((pop.mix_cdf(lab, xs, fk) * _GH_W).sum())


def _bin_info(pop: PP.Pop, lab: str, Nl: float) -> dict:
    """用到的人群档：平滑值取自记录长度 Nl；前后两个逐格档及其账号数。"""
    lst = pop.series[lab]
    Ns = [k[0] for k in lst]
    lo = max([N for N in Ns if N <= Nl + 1e-9], default=Ns[0])
    hi = min([N for N in Ns if N >= Nl - 1e-9], default=Ns[-1])
    nacc = {N: pop.cells[k]["n_acc"] for k in lst for N in [k[0]]}
    return dict(lookup_N=float(Nl), bins=[int(lo), int(hi)], n_acc=[int(nacc[lo]), int(nacc[hi])], table_range=[int(Ns[0]), int(Ns[-1])])


def evaluate_windows(room: str, dates, scores, tech=None, complete: bool = False, p="main", level: str = "old", account_fold: int | None = None,
                     tech_group: int | None = None, params: dict | None = None) -> dict:
    """评价一份记录（按先后排好；dates 与 scores、tech 等长）。
    room = 'throne' | 'jade'；scores = 牌运修正后的得分（level='old'：玉之间旧格式修正的截断成绩、王座之间修正后的终局成绩；'full'：玉之间完整信息修正的截断成绩；'raw'：未修正）；
    complete = 玉之间记录是否完整（王座之间总是完整）；p = 'main'|'low'|'high'（完整记录换算用的抽样比例 0.13 / 0.115 / 0.165）；
    account_fold = 0 或 1：该账号在人群表里的折（用另一折估的数，避免账号自己进了先验）；None = 用全部账号的数；
    tech = 每个半庄的技术分（缺的用 nan），tech_group = 评分网络组 0 或 1。返回 dict（windows、diff、flags）。"""
    if room not in ("throne", "jade"):
        raise ValueError("room 只能是 throne 或 jade")
    if level not in ("old", "full", "raw"):
        raise ValueError("level 只能是 old、full、raw")
    prm = params or load_params()
    scores = np.asarray(scores, float)
    dates = np.asarray(dates)
    if len(dates) != len(scores):
        raise ValueError("dates 与 scores 长度不同")
    tarr = None if tech is None else np.asarray(tech, float)
    if tarr is not None and len(tarr) != len(scores):
        raise ValueError("tech 与 scores 长度不同")
    if len(dates) > 1 and np.any(dates[1:] < dates[:-1]):
        order = np.argsort(dates, kind="stable")
        dates, scores = dates[order], scores[order]
        tarr = None if tarr is None else tarr[order]
    ok = np.isfinite(scores)
    n_nan = int((~ok).sum())
    dates, scores = dates[ok], scores[ok]
    tarr = None if tarr is None else tarr[ok]
    n = len(scores)
    flags: list[str] = []
    if n_nan:
        flags.append(f"{n_nan} 个半庄的得分缺失，已去掉")
    jade_complete = room == "jade" and complete
    pval, pname = p_value(p) if room == "jade" else (None, "")
    fam_key = "throne" if room == "throne" else f"jade:{pname if complete else 'main'}"
    pop: PP.Pop = prm["fams"][fam_key]
    sp = pop.d["spec"]
    fk = "all" if account_fold is None else 1 - int(account_fold)
    s2 = _s2(prm, room, level, fk)
    shift = 0.0
    if level == "raw":
        rs = pop.d["room_stats"]
        shift = float(rs["y_mean"] - rs["c_mean"])               # 未修正得分与修正后得分的人群平均之差（先验均值同步移动）
    cs = np.r_[0.0, np.cumsum(scores)]
    csT = None if tarr is None else np.r_[0.0, np.cumsum(np.where(np.isfinite(tarr), tarr, 0.0))]
    cnT = None if tarr is None else np.r_[0, np.cumsum(np.isfinite(tarr))]
    tp = prm["tech"].get(room) if (tarr is not None and (room == "throne" or not complete)) else None
    gm = prm["raw"].get("tech_group_mean", {}).get(room, {})
    if tarr is not None and tp is None:
        flags.append("技术分版只用于王座之间与玉之间的抽样记录；这份记录没用技术分")
    out = dict(room=room, n_games=n, level=level, complete=bool(complete), p=pname, family=fam_key, fold_used=fk, s2=s2, windows={}, diff={}, flags=flags,
               params_version=prm["raw"].get("version", ""))
    for lab in LABELS:
        wn = W_NOM[lab]
        if lab == "whole":
            nw = n
            name = f"整段（{n} 个半庄）"
        else:
            nw = wn if (room == "throne" or complete) else int(sp["w_data"][str(wn)])
            name = f"最近 {nw} 个半庄" + ("（相当于完整记录的最近 %d 个）" % wn if room == "jade" and not complete else "")
        if n < nw or nw < 2:
            out["windows"][lab] = dict(ok=False, label=lab, name=name, reason=f"记录只有 {n} 个半庄，不足 {nw} 个")
            continue
        Nl = pval * n if jade_complete else float(n)
        lo, hi = pop.range(lab)
        if Nl < lo - 1e-6:
            full_lo = f"{lo / pval:.0f}" if jade_complete else f"{lo}"
            out["windows"][lab] = dict(ok=False, label=lab, name=name, reason=f"记录短于人群表的最短档（{full_lo} 个半庄）")
            continue
        wflags = []
        if Nl > hi + 1e-6:
            wflags.append(f"记录长于人群表的最长档（{hi}）：先验取最长档的值，不外推")
        x = float((cs[n] - cs[n - nw]) / nw)
        mu = pop.lookup(lab, Nl, "mu", fk) + shift
        V = pop.lookup(lab, Nl, "V_day", fk)
        nv = s2 / nw
        R = V / (V + nv)
        m = mu + R * (x - mu)
        d = float(np.sqrt(V * nv / (V + nv)))
        res = dict(ok=True, label=lab, name=name, n=nw, n_eq=(nw / pval if (room == "jade" and not complete) else nw), x=x, date_first=dates[n - nw].item() if hasattr(dates[n - nw], "item") else dates[n - nw],
                   date_last=dates[n - 1].item() if hasattr(dates[n - 1], "item") else dates[n - 1], prior_mu=float(mu), prior_V=float(V), s2=s2, R=float(R), post_mean=float(m), post_sd=d,
                   tech_used=False, bin=_bin_info(pop, lab, Nl), flags=wflags)
        res["post_mean_notech"], res["post_sd_notech"], res["R_notech"] = float(m), d, float(R)
        if tp is not None and n <= TE.TECH_MAX[room] and tp.has(lab, int(round(Nl))) and cnT[n] - cnT[n - nw] == nw:
            pr = tp.prior(lab, Nl, fk, "prod")
            pr["mu"] += shift
            if tech_group is None:
                off = float(np.mean([gm.get("0", 0.0), gm.get("1", 0.0)]))
                wflags.append("评分网络组没给：技术分偏移取两组的平均")
            else:
                off = float(gm.get(str(int(tech_group)), 0.0))
            tbar = float((csT[n] - csT[n - nw]) / nw) - off
            cn = tp.rho_w * np.sqrt(s2 * pr["sigt2"]) / nw
            mt, dt = PO.post_tech(x, nw, tbar, nw, pr["mu"], pr["V"], pr["muT"], pr["VT"], pr["C"], s2, pr["sigt2"], cn)
            res.update(post_mean=float(mt), post_sd=float(dt), R=float(1.0 - float(dt) ** 2 / V), tech_used=True, tech_bar=tbar)
        m, d = res["post_mean"], res["post_sd"]
        res["ci80"] = [m - Z80 * d, m + Z80 * d]
        res["ci95"] = [m - Z95 * d, m + Z95 * d]
        res["pct_same"] = float(norm.cdf((m - mu) / np.sqrt(V + d * d)))
        res["pct_room"] = _room_pct(pop, lab, m - shift, d, fk) if pop.d["mix"].get(lab) else None
        out["windows"][lab] = res
    # 最近 w 个与其前 w 个之差
    for lab in DIFF_LABELS:
        wn = W_NOM[lab]
        nw = wn if (room == "throne" or complete) else int(sp["w_data"][str(wn)])
        if n < 2 * nw or not pop.has(lab, "V_D"):
            continue
        Nl = pval * n if jade_complete else float(n)
        xL = float((cs[n] - cs[n - nw]) / nw)
        xP = float((cs[n - nw] - cs[n - 2 * nw]) / nw)
        dmu = pop.lookup(lab, Nl, "dmu_LP", fk)
        VD = pop.lookup(lab, Nl, "V_D", fk)
        nvD = 2.0 * s2 / nw
        RD = VD / (VD + nvD)
        mD = dmu + RD * ((xL - xP) - dmu)
        dD = float(np.sqrt(VD * nvD / (VD + nvD)))
        fit = pop.d["fits"][lab]["V_D"]
        lx = np.log([float(b) for b in fit["bins"]])
        VD_lo = float(np.interp(np.log(max(Nl, 1.0)), lx, fit["ci_lo"]))
        VD_hi = float(np.interp(np.log(max(Nl, 1.0)), lx, fit["ci_hi"]))
        sd_at = lambda v: float(np.sqrt(max(v, 1e-9) * nvD / (max(v, 1e-9) + nvD)))
        out["diff"][lab] = dict(ok=True, label=lab, name=f"最近 {nw} 个 减 其前 {nw} 个", n_each=nw, x_last=xL, x_prev=xP, raw_diff=xL - xP, prior_dmu=float(dmu), prior_VD=float(VD), prior_VD_ci=[VD_lo, VD_hi],
                                R=float(RD), post_mean=float(mD), post_sd=dD, post_sd_at_VD_ci=[sd_at(VD_lo), sd_at(VD_hi)],
                                ci80=[mD - Z80 * dD, mD + Z80 * dD], ci95=[mD - Z95 * dD, mD + Z95 * dD], p_positive=float(norm.cdf(mD / dD)), bin=_bin_info(pop, lab, Nl))
    return out


def pair_confidence(a: dict, b: dict) -> float:
    """两个账号同一窗口的水平，“较高的一方确实更高”的把握 = Φ(|后验均值之差| ÷ √(d₁² + d₂²))。"""
    return float(PO.pair_conf(a["post_mean"], a["post_sd"], b["post_mean"], b["post_sd"]))
