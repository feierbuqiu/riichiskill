"""IND-1b / IND-1c / IND-1d：一个账号的评价（结构模型版；命令 evaluate_account.py 与指定账号报告共用）。只用账号编号；只读本机的账号半庄表与 params_v4.json（IND-1c 的 params_v3.json、IND-1b 的 params_v2.json 仍可用 --params 指定）；不联网。
IND-1d：玉之间按窗口取参数——N ≤ 200 个半庄用第二版，N ≥ 300 用第三版，之间线性过渡（公式与理由见 blend.py）；王座之间只有一套参数。params_v4.json 里 rooms 是第三版的参数，blend.early 是第二版的玉之间参数。

流程：取这个账号的前 upto 个半庄 → 切成块（前 100 个半庄每 25 个一块，之后每 100 个一块）→ 从参数文件（默认 params_v3.json）取该账号折的参数
（折 f 的账号用折 1−f 的账号估的参数，所以这个账号自己的数据不在参数里）→ 做法 2（只用修正后成绩）与做法 3b（成绩加技术分，有技术分时）各给两个对象的后验均值与标准差：
  现在的水平 = 紧接着 100 个半庄的平均真实水平（向前看，已检验）；
  整段记录期间的平均水平 = 这些半庄期间真实水平的平均（params_v3.json 用留出块检验过；params_v2.json 用奇偶拆半检验过）。
主结果固定：有可用的技术分用做法 3b，没有用做法 2（不再按区间宽窄挑选）。后验标准差不得小于结构下限（代码里断言）。
"""
from __future__ import annotations

import json
import os

import numpy as np
import polars as pl
from scipy.stats import norm

from . import blend as BL
from . import paths as P
from . import struct as S
from . import struct_eval as SE
from .struct import Par
from .struct_tech import TPar
from .window import fold_of

Z80 = 1.2815515655446004
Z95 = 1.959963984540054
HORIZON_GAMES = 100
MIN_GAMES = 20
ROOM_NAME = {"jade": "玉之间", "throne": "王座之间"}
LABEL = {"2": "做法 2 只用修正后成绩", "3b": "做法 3b 修正后成绩加技术分"}
TARGETS = (("now", "现在的水平（紧接着 100 个半庄）"), ("rec", "整段记录期间的平均水平"))
TECH_NEED = 0.90          # 一个块里有技术分的半庄不少于 0.9 倍块长才算有技术分的块


PARAMS_DEFAULT = "params_v4.json"           # IND-1d 的参数文件（玉之间按窗口取参数）；总控的检验脚本不带参数调用 load_params()，所以默认值一改，它们检验的就是新模型


def load_params(path=None) -> dict:
    path = path or (P.RUN / PARAMS_DEFAULT)
    d = json.load(open(path, encoding="utf-8"))
    d["file"] = os.path.basename(str(path))
    return d


def get_set(params: dict, room: str, fold: int, use_all: bool = False) -> dict:
    key = "all" if use_all else f"fold{fold}"
    d = params["rooms"][room]["sets"][key]
    return dict(key=key, par=Par.from_dict(d["par"]), s2=float(d["s2"]), sl=d["sl"], tp=TPar.from_dict(d["tp"]), n_acc=int(d["n_acc"]), se=d.get("se"), raw=d)


def load_account(room: str, acc: int) -> pl.DataFrame:
    return pl.scan_parquet(P.RUN / f"{room}_games.parquet").filter(pl.col("acc") == int(acc)).sort("pos").collect()


def _blocks(c: np.ndarray, tech: np.ndarray, g: int):
    s, n = S.partition(g)
    nb = len(s)
    cnt, mean, tcnt, tmean = np.zeros(nb), np.full(nb, np.nan), np.zeros(nb), np.full(nb, np.nan)
    for j in range(nb):
        seg = c[s[j]:s[j] + n[j]]
        v = ~np.isnan(seg)
        cnt[j] = v.sum()
        if cnt[j] > 0:
            mean[j] = seg[v].mean()
        st = tech[s[j]:s[j] + n[j]]
        tv = ~np.isnan(st)
        tcnt[j] = tv.sum()
        if tcnt[j] > 0:
            tmean[j] = st[tv].mean()
    return s, n, cnt, mean, tcnt, tmean


def _target_result(o: dict, name: str, i: int = 0) -> dict:
    t = o[name]
    return dict(m=float(t["m"][i]), d=float(t["d"][i]), prior_m=float(t["prior_m"]), prior_sd=float(t["prior_sd"]), floor=float(o["floor"][i]), n_valid=float(o["n_valid"][i]))


def _finish(r: dict) -> dict:
    """区间、人群百分位、R。人群 = 结构模型对全部账号给出的总体（同一时段、同一对象）。"""
    r["R"] = float(1.0 - r["d"] ** 2 / r["prior_sd"] ** 2)
    r["theta"] = r["m"] - r["prior_m"]
    for lev, z in ((80, Z80), (95, Z95)):
        r[f"ci{lev}"] = (r["m"] - z * r["d"], r["m"] + z * r["d"])
        r[f"pct_ci{lev}"] = (float(norm.cdf((r["theta"] - z * r["d"]) / r["prior_sd"])), float(norm.cdf((r["theta"] + z * r["d"]) / r["prior_sd"])))
    r["pct"] = float(norm.cdf(r["theta"] / r["prior_sd"]))
    return r


def posterior_one(par: Par, tp: TPar, sl: dict, s2_pool: float, s, n, cnt, mean, tcnt, tmean, gid: int, tech_ok: bool, g: int) -> dict:
    """一个账号的两种做法、两个对象。返回 dict：methods[m][target] = 结果 dict，加 s2 与预测半宽用的 s2T。"""
    tg = dict(now=(g, HORIZON_GAMES), rec=("rec",))
    s2v = np.array([s2_pool])
    o2 = SE.posterior_batch(par, s, n, mean[None], cnt[None], s2v, tg)
    s2a = SE.s2_of(sl, o2["rec"]["m"])
    o2 = SE.posterior_batch(par, s, n, mean[None], cnt[None], s2a, tg)          # 内含结构下限断言
    out = dict(methods={"2": {t: _finish(_target_result(o2, t)) for t in ("now", "rec")}}, s2=float(s2a[0]))
    out["methods"]["2"]["s2_fc"] = float(SE.s2_of(sl, o2["now"]["m"])[0])
    out["methods"]["2"]["noise_fc"] = (1.0 + par.f) * out["methods"]["2"]["s2_fc"]
    if tech_ok:
        o3 = SE.posterior_batch_t(par, tp, s, n, mean[None], cnt[None], tmean[None], tcnt[None], np.array([gid]), s2a, tg)    # 内含结构下限断言
        out["methods"]["3b"] = {t: _finish(_target_result(o3, t)) for t in ("now", "rec")}
        out["methods"]["3b"]["s2_fc"] = float(SE.s2_of(sl, o3["now"]["m"])[0])
        out["methods"]["3b"]["noise_fc"] = (1.0 + par.f) * out["methods"]["3b"]["s2_fc"]
        out["methods"]["3b"]["n_both"] = float(o3["n_both"][0])
    return out


def _evaluate_one(room: str, acc: int, params: dict, upto: int | None = None, fold: int | None = None, df: pl.DataFrame | None = None, use_all: bool = False) -> dict:
    """用 params 里的一套参数评价（不做窗口过渡）。返回 dict：account、room、fold、n_games、n_valid、methods（'2'、'3b' → {'now':…, 'rec':…, 's2_fc':…, 'noise_fc':…}）、primary、realized（若有其后的半庄）、conversion（玉之间）。"""
    if df is None:
        df = load_account(room, acc)
    if df.height == 0:
        raise ValueError("这个账号不在该房间的账号半庄表里（表里只收至少 21 个半庄的账号）")
    full = df
    if upto is not None:
        df = df.filter(pl.col("pos") < upto)
    g = df.height
    y = df["y"].to_numpy().astype(np.float64)
    L = df["L"].to_numpy().astype(np.float64)
    tech = df["tech"].to_numpy().astype(np.float64)
    grp = df["grp"].to_numpy().astype(np.int64)
    ok = ~np.isnan(L)
    c = np.where(ok, y - L, np.nan)
    n1 = int(ok.sum())
    if n1 < MIN_GAMES:
        raise ValueError(f"有牌运修正项的半庄只有 {n1} 个，至少需要 {MIN_GAMES} 个")
    f = int(fold_of(np.array([acc]))[0]) if fold is None else int(fold)
    st = get_set(params, room, f, use_all)
    s, n, cnt, mean, tcnt, tmean = _blocks(c, tech, g)
    ht = ~np.isnan(tech)
    gid = int(grp[ht][0]) if ht.any() else -1
    tech_ok = bool(gid in (0, 1) and (tcnt >= TECH_NEED * n).any())
    po = posterior_one(st["par"], st["tp"], st["sl"], st["s2"], s, n, cnt, mean, tcnt, tmean, gid, tech_ok, g)
    res = dict(account=int(acc), room=room, fold=f, set=st["key"], n_games=g, n_valid=n1, upto=upto, g_blocks=int(n.sum()), methods=po["methods"], s2=po["s2"],
               tech=dict(ok=tech_ok, group=gid, n_tech=int(ht.sum()), n_blocks=int((tcnt >= TECH_NEED * n).sum()), cap=int(params["rooms"][room]["tech_cap"])))
    res["primary"] = "3b" if tech_ok else "2"
    if room == "jade":
        cv = params["conversion"]["pooled"]
        res["conversion"] = dict(beta=cv["beta"], beta_se=cv["beta_se"], alpha=cv["alpha"], alpha_se=cv["alpha_se"], source=cv.get("source", ""))
    if upto is not None and full.height > g:
        yy = full["y"].to_numpy().astype(np.float64)
        LL = full["L"].to_numpy().astype(np.float64)
        cc = np.where(~np.isnan(LL), yy - LL, np.nan)
        seg = cc[g:g + HORIZON_GAMES]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= MIN_GAMES:
            res["realized"] = dict(n=int(len(seg)), mean=float(seg.mean()))
    return res


def _view(params: dict, which: str) -> dict:
    """窗口过渡的两段参数各做成与 params 同形状的视图：which = 'early'（第二版的玉之间参数）或 'late'（第三版，即 params 里 rooms 的原样）；file、version、created 取各自来源文件的。"""
    bl = params["blend"]
    meta = bl[f"{which}_meta"]
    rooms = dict(params["rooms"])
    if which == "early":
        rooms[bl["room"]] = bl["early"]
    return dict(params, rooms=rooms, file=meta["file"], version=meta.get("version", ""), created=meta.get("created", ""), blend=None)


def evaluate(room: str, acc: int, params: dict, upto: int | None = None, fold: int | None = None, df: pl.DataFrame | None = None, use_all: bool = False) -> dict:
    """一个账号的评价。params 里有 blend 且房间相同（IND-1d 的玉之间）时按窗口 N（用了的半庄数）取参数：N ≤ 200 第二版，N ≥ 300 第三版，之间线性过渡（blend.py）；
    其余情况（王座之间、没有 blend 的参数文件）就是 _evaluate_one。结果多一项 segment：dict(w, n, lo, hi, kind, parts, views)。"""
    bl = params.get("blend")
    if not bl or room != bl["room"]:
        return _evaluate_one(room, acc, params, upto, fold, df, use_all)
    if df is None:
        df = load_account(room, acc)
    g = int(df.filter(pl.col("pos") < upto).height) if upto is not None else int(df.height)
    w = float(BL.weight(g, bl["lo"], bl["hi"]))
    views = {"early": _view(params, "early"), "late": _view(params, "late")}
    parts = {}
    if w < 1.0:
        parts["early"] = _evaluate_one(room, acc, views["early"], upto, fold, df, use_all)
    if w > 0.0:
        parts["late"] = _evaluate_one(room, acc, views["late"], upto, fold, df, use_all)
    res = dict(parts["late"] if "late" in parts else parts["early"])
    res["segment"] = dict(w=w, n=g, lo=int(bl["lo"]), hi=int(bl["hi"]), kind="第二版" if w <= 0.0 else ("第三版" if w >= 1.0 else "过渡"), parts=parts, views={k: views[k] for k in parts})
    if len(parts) == 2:
        e, l = parts["early"], parts["late"]
        if e["primary"] != l["primary"]:
            raise AssertionError("两版对这个账号的主做法不一致（技术分是否可用只取决于数据，应当一致）")
        methods = {}
        for m in l["methods"]:
            if m not in e["methods"]:
                continue
            mm = {}
            for t in ("now", "rec"):
                r = BL.mix_target(w, e["methods"][m][t], l["methods"][m][t])
                if r["d"] < r["floor"] - 1e-9:
                    raise AssertionError(f"过渡后的后验标准差 {r['d']:.4f} 小于结构下限 {r['floor']:.4f}")
                mm[t] = _finish(r)
            mm["noise_fc"] = w * l["methods"][m]["noise_fc"] + (1.0 - w) * e["methods"][m]["noise_fc"]
            mm["s2_fc"] = l["methods"][m]["s2_fc"]
            if "n_both" in l["methods"][m]:
                mm["n_both"] = l["methods"][m]["n_both"]
            methods[m] = mm
        res["methods"] = methods
    return res


def forecast80(res: dict, params: dict, method: str | None = None, n_future: int = HORIZON_GAMES) -> tuple[float, float]:
    """预测接着 n_future 个半庄的实际平均得分（含那些半庄自己的牌运与发挥波动）：80% 区间。"""
    method = method or res["primary"]
    mm = res["methods"][method]
    r = mm["now"]
    if "noise_fc" in mm:
        noise = mm["noise_fc"]                         # (1 + f) s²(水平)：过渡时已按 w 加权
    else:
        st = get_set(params, res["room"], res["fold"], res["set"] == "all")
        noise = (1.0 + st["par"].f) * mm["s2_fc"]
    half = Z80 * float(np.sqrt(r["d"] ** 2 + noise / max(n_future, 1)))
    return r["m"] - half, r["m"] + half


def conf_pair(ra: dict, rb: dict, target: str = "now") -> float:
    """A 的水平高于 B 的把握：Φ((m_A − m_B) ÷ √(d_A² + d_B²))；各用自己的主结果（有技术分 3b，否则 2）。"""
    a, b = ra["methods"][ra["primary"]][target], rb["methods"][rb["primary"]][target]
    return float(norm.cdf((a["m"] - b["m"]) / np.sqrt(a["d"] ** 2 + b["d"] ** 2)))


# ---------------------------------------------------------------------------------------------------------------
# 名义账号：没有数据时的后验标准差（表 1、表 2 用）
# ---------------------------------------------------------------------------------------------------------------
def nominal(par: Par, tp: TPar, s2: float, N: int, cap: int | None, method: str, K: int = HORIZON_GAMES) -> dict:
    """打满 N 个半庄（每个半庄都有修正项）的名义账号的后验标准差与先验标准差；做法 3b 的技术分覆盖前 cap 个半庄（cap=None 或 method='2' 时没有技术分）。
    后验方差不依赖数据，所以用零数据即可。返回 {'now': (d, prior_sd, floor), 'rec': (...)}。"""
    s, n = S.partition(N)
    cnt = n.astype(np.float64)[None]
    mean = np.zeros((1, len(s)))
    tg = dict(now=(N, K), rec=("rec",))
    s2v = np.array([s2])
    if method == "2":
        o = SE.posterior_batch(par, s, n, mean, cnt, s2v, tg)
    else:
        tc = np.where(s + n <= cap, n, 0).astype(np.float64)[None]
        o = SE.posterior_batch_t(par, tp, s, n, mean, cnt, mean, tc, np.array([0]), s2v, tg)
    return {t: (float(o[t]["d"][0]), float(o[t]["prior_sd"]), float(o["floor"][0])) for t in ("now", "rec")}


# ---------------------------------------------------------------------------------------------------------------
# 报告文字
# ---------------------------------------------------------------------------------------------------------------
def calib_line(params: dict, room: str, method: str, g: int) -> str:
    """向前看检验里最近的格子（现在的水平，K = 100）：区间实际盖住的比例，与这个账号的窗口是否在检验范围内。"""
    rows = [r for r in params["rooms"][room]["calibration"].get(method, []) if r["K"] == HORIZON_GAMES]
    if not rows:
        return ""
    near = min(rows, key=lambda r: abs(np.log(max(g, 1)) - np.log(max(r["N_mean"], 1))))
    lo = min(r["N_c"] - r["W"] for r in rows)
    hi = max(r["N_c"] + r["W"] for r in rows)
    lab = f"{near['N_c']}" + (f"±{near['W']}" if near["W"] else "")
    inside = lo <= g <= hi
    where = f"这个账号的窗口 {g} 个半庄在检验范围 {lo}–{hi} 之内" if inside else f"这个账号的窗口 {g} 个半庄在检验范围 {lo}–{hi} 之外（区间由结构模型外推）"
    sl = f"；其后成绩对后验均值的回归斜率 {near['slope']:.2f} [{near['slope_lo']:.2f}, {near['slope_hi']:.2f}]（1 为对）" if "slope" in near else ""
    return (f"向前看检验（做法 {method}，现在的水平）：最近的格子 窗口 {lab} 个半庄、{near['n_acc']:,} 个账号，名义 80% 的区间实际盖住 {100 * near['cov80']:.1f}%，名义 95% 的实际盖住 {100 * near['cov95']:.1f}%{sl}；{where}")


def split_line(params: dict, room: str, g: int) -> str:
    rows = params["rooms"][room].get("split_half", [])
    if not rows:
        return ""
    near = min(rows, key=lambda r: abs(np.log(max(g, 1)) - np.log(r["N"])))
    kind = "留出块检验（整段记录的平均水平；账号的块隔一块留一块，其余块留在真实位置，对象是留出块期间的平均水平）" if params["rooms"][room].get("split_half_kind") == "holdout_blocks" else "奇偶拆半检验（整段记录的平均水平）"
    srt = sorted(rows, key=lambda r: r["N"])
    er = f"；这一档的平均误差 {near['err']:+.1f} 分/半庄（实际 − 预测；偏差集中在账号开头 100 个半庄的块）" if "err" in near else ""
    zz = (f"，z 均值 {near['z_mean']:+.2f}（正 = 留出块里的实际平均高于预测；各窗口档的 z 均值：" + "，".join(f"N = {r['N']}：{r['z_mean']:+.2f}" for r in srt) + f"{er}；详见 progress/IND-1.txt “IND-1c 任务 4”“IND-1d 任务 2”）") if "留出" in kind else ""
    return (f"{kind}：最近的窗口 {near['N']} 个半庄、{near['n_acc']:,} 个账号，名义 80% 实际盖住 {100 * near['cov80']:.1f}%，名义 95% 实际盖住 {100 * near['cov95']:.1f}%{zz}")


def _conv_line(res: dict, r: dict) -> str:
    cv = res["conversion"]
    a, b = cv["alpha"], cv["beta"]
    return (f"真实终局成绩口径（期望终局成绩 = {a:+.2f} + {b:.3f} × 期望截断成绩；斜率标准误 {cv['beta_se']:.3f}，截距标准误 {cv['alpha_se']:.2f}，区间未含换算式本身的不确定）："
            f"{a + b * r['m']:+.2f}；80% 区间 [{a + b * r['ci80'][0]:+.2f}, {a + b * r['ci80'][1]:+.2f}]；95% 区间 [{a + b * r['ci95'][0]:+.2f}, {a + b * r['ci95'][1]:+.2f}]")


def segment_lines(res: dict) -> list[str]:
    """报告里说明这个账号用的是哪一段参数（只有按窗口取参数的房间才有）。"""
    seg = res.get("segment")
    if not seg:
        return []
    n, w, lo, hi = seg["n"], seg["w"], seg["lo"], seg["hi"]

    def pdesc(tag):
        v = seg["views"][tag]
        rm = v["rooms"][res["room"]]
        return f"{v.get('file')}（成绩形式 {rm['form_c']}，技术分形式 {rm['form_t']}）"
    if seg["kind"] == "第二版":
        txt = f"参数段：玉之间按窗口取参数；这个账号用了 {n} 个半庄，不超过 {lo}，整个评价用第二版 {pdesc('early')}。"
    elif seg["kind"] == "第三版":
        txt = f"参数段：玉之间按窗口取参数；这个账号用了 {n} 个半庄，不少于 {hi}，整个评价用第三版 {pdesc('late')}。"
    else:
        txt = (f"参数段：玉之间按窗口取参数；这个账号用了 {n} 个半庄，在 {lo} 与 {hi} 之间，两版线性过渡：w = (N − {lo}) ÷ {hi - lo} = {w:.2f}。"
               f"后验均值 = w × 第三版 + (1 − w) × 第二版；后验方差 = w × d3² + (1 − w) × d2² + w (1 − w) (m3 − m2)²；人群的均值与标准差（算百分位用）、预测接下来半庄的噪声项同样按 w 过渡。"
               f"第二版 {pdesc('early')}；第三版 {pdesc('late')}。")
    return [txt, ""]


def fmt_report(res: dict, params: dict, vs: list[dict] | None = None, show_params: bool = True, name: str | None = None, vs_names: list[str] | None = None) -> str:
    """name：报告里对这个账号的称呼（默认“账号 编号”；指定账号的私人文件里用标签甲到辛，不出现编号）。"""
    room = res["room"]
    who = name or f"账号 {res['account']}"
    cut = f"（只用前 {res['upto']} 个半庄）" if res.get("upto") else ""
    st = get_set(params, room, res["fold"], res["set"] == "all")
    L = [f"{who}　房间：{ROOM_NAME[room]}　用了 {res['n_games']} 个半庄{cut}（有牌运修正项的 {res['n_valid']} 个）　参数：{'全部账号估的一套' if res['set'] == 'all' else '折 %d（由折 %d 的 %s 个账号估；这个账号自己的数据不在这套参数里）' % (res['fold'], 1 - res['fold'], format(st['n_acc'], ','))}",
         "两个评价对象（单位：分/半庄，按该房间的名次权重计分，牌运已修正；“相对人群”= 减去人群平均；人群 = 模型对全部账号给出的总体，同一时段、同一对象）：",
         f"　现在的水平 = 紧接着的 {HORIZON_GAMES} 个半庄的平均真实水平（向前看检验过）；整段记录期间的平均水平 = 这 {res['n_games']} 个半庄期间真实水平的平均（{'留出块检验过' if params['rooms'][room].get('split_half_kind') == 'holdout_blocks' else '奇偶拆半检验过'}）。",
         f"区间 = 后验均值 ± {Z80:.4f}（80%）或 {Z95:.4f}（95%）× 后验标准差；人群百分位 = 按该对象在人群里的正态分布（均值与标准差由结构参数给出）换算。主结果固定：有可用的技术分用做法 3b，否则用做法 2。", ""]
    L[-1:] = [L[-1]] + segment_lines(res) if res.get("segment") else [L[-1]]
    pm = res["primary"]
    tinfo = res["tech"]
    for m in ("2", "3b"):
        if m not in res["methods"]:
            continue
        star = "　〔主结果〕" if m == pm else ""
        L.append(f"{LABEL[m]}{star}")
        for t, tl in TARGETS:
            r = res["methods"][m][t]
            L.append(f"　{tl}：估计 {r['m']:+.2f}（相对人群 {r['theta']:+.2f}）；后验标准差 {r['d']:.2f}（结构下限 {r['floor']:.2f}）；80% 区间 [{r['ci80'][0]:+.2f}, {r['ci80'][1]:+.2f}]；95% 区间 [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]")
            L.append(f"　　人群百分位 {100 * r['pct']:.0f}（80% 区间 {100 * r['pct_ci80'][0]:.0f}–{100 * r['pct_ci80'][1]:.0f}；95% 区间 {100 * r['pct_ci95'][0]:.0f}–{100 * r['pct_ci95'][1]:.0f}）；人群里该对象的标准差 {r['prior_sd']:.2f}；这个做法看到的真实差距的比例 R = {100 * r['R']:.0f}%")
            if r["R"] < 0.15:
                L.append("　　注意：这个做法只看到不到 15% 的真实差距，对这个账号几乎没有区分力。")
            if room == "jade":
                L.append("　　" + _conv_line(res, r))
        lo, hi = forecast80(res, params, m)
        L.append(f"　预测接下来 {HORIZON_GAMES} 个半庄的实际平均得分（含那 {HORIZON_GAMES} 个半庄自己的牌运与发挥波动）：80% 区间 [{lo:+.2f}, {hi:+.2f}]")
        cl = calib_line(params, room, m, res["n_games"])
        if cl:
            L.append("　" + cl)
        L.append("")
    sl = split_line(params, room, res["n_games"])
    if sl:
        L.append(sl)
        L.append("")
    if not tinfo["ok"]:
        why = "没有技术分" if tinfo["n_tech"] == 0 else "技术分覆盖不足（没有一个块里有技术分的半庄达到九成）或不属于已知打分网络组"
        scope = "玉之间只给至少 100 个半庄的账号打了分" if room == "jade" else "王座之间只有部分账号打了分"
        L.append(f"这个账号没有可用的技术分（{why}；{scope}，且技术分只覆盖前 {tinfo['cap']} 个半庄），只给做法 2。")
        L.append("")
    else:
        L.append(f"技术分：打分网络组 {tinfo['group']}；有技术分的半庄 {tinfo['n_tech']} 个，达到九成覆盖的块 {tinfo['n_blocks']} 个；技术分只覆盖前 {tinfo['cap']} 个半庄，更后面的半庄只用成绩。")
        L.append("")
    if "realized" in res:
        rl = res["realized"]
        lo, hi = forecast80(res, params, pm, rl["n"])
        r = res["methods"][pm]["now"]
        L.append(f"对照（只作检查，不参与评价）：这个账号其后紧接着的 {rl['n']} 个半庄的实际修正后平均 {rl['mean']:+.2f}，主结果的预测 {r['m']:+.2f}，80% 预测区间 [{lo:+.2f}, {hi:+.2f}]，实际{'落在区间内' if lo <= rl['mean'] <= hi else '落在区间外'}。")
        L.append("")
    if vs:
        L.append("和其他账号比（同房间；把握 = 前者的水平高于后者的概率 Φ((m前 − m后) ÷ √(d前² + d后²))，d = 后验标准差，各用自己的主结果）：")
        for t, tl in TARGETS:
            for i, o in enumerate(vs):
                on = vs_names[i] if vs_names else f"账号 {o['account']}"
                L.append(f"　{tl}　{who} 对 {on}：{100 * conf_pair(res, o, t):.0f}%")
        L.append("")
    if show_params:
        L.extend(fmt_params(res, params))
    return "\n".join(L).rstrip() + "\n"


def fmt_params(res: dict, params: dict) -> list[str]:
    """本次评价用到的全部参数（都来自参数文件，默认 params_v4.json）。按窗口过渡时两版的参数各列一份。"""
    seg = res.get("segment")
    if not seg:
        return _fmt_params_one(res, params)
    L = []
    for tag, nm in (("early", "第二版"), ("late", "第三版")):
        if tag in seg["parts"]:
            L.append(f"【{nm}的参数】")
            L.extend(_fmt_params_one(seg["parts"][tag], seg["views"][tag]))
    return L


def _fmt_params_one(res: dict, params: dict) -> list[str]:
    """一套参数（一个版本）的列表。"""
    room = res["room"]
    st = get_set(params, room, res["fold"], res["set"] == "all")
    par, tp, sl = st["par"], st["tp"], st["sl"]
    rm = params["rooms"][room]
    L = [f"本次评价用到的参数（全部来自 ~/riichiskill/ms/runs/ind1/{params.get('file', 'params_v3.json')}；版本 {params.get('version', '')}，生成于 {params.get('created', '')}；折 = 账号编号经 splitmix64（盐 20261205）取模 2）",
         f"  成绩部分（形式 {rm['form_c']}，所有窗口长度共用）：持续的真实实力方差 τ² = {par.tau2:.2f}" + (f"；短期漂移方差 ω1² = {par.w1:.2f}，相关长度 ℓ1 = {par.l1:.0f} 个半庄" + ("（这两个值固定：向前看检验里 (8, 60)、(12, 40)、(16, 30) 三个候选的斜率相差不超过 0.04，取中间的 (12, 40)；不是最大似然估出的）" if rm.get("form_c", "").startswith("Z1w") else "") if par.w1 > 0.01 else "；没有短期漂移项（最大似然给出的漂移方差接近 0，任何相关长度的漂移都不比无漂移的模型更好地拟合）")
         + (f"；账号开头的偏离（方差 ξ² = {par.xi2:.1f}，随半庄数衰减，衰减长度 ℓ0 = {par.l0:.0f} 个半庄）" if par.xi2 > 0.5 else "")
         + f"；块平均噪声放大 f = {par.f:.3f}；账号内方差（合并）s² = {st['s2']:,.0f}",
         ("  长期漂移（相关长度 1,000 到 3,000 个半庄的慢变化）：没有检出；方差的 95% 上界 " + "；".join(f"相关长度 {int(float(k))}：" + (f"{v:.1f}" if v is not None else "大于 16（到检验的上限仍未达到）") for k, v in rm["slow_drift_upper"].items()) + f"（对照持续部分方差 τ² = {par.tau2:.1f}；这些上界下的后验标准差见 progress/IND-1.txt）") if rm.get("slow_drift_upper") else "",
         f"  账号内方差随水平：s²(水平) = {sl['a0']:,.0f} + ({sl['b']:.1f}) × (水平 − ({sl['L0']:+.1f}))（下限 a0 的一半）；本账号用的 s² = {res['s2']:,.0f}",
         f"  人群平均路径 μ（前 8 项，分/半庄；前 4 项是前 100 个半庄的每 25 个半庄，之后每 100 个半庄一项）：" + "，".join(f"{x:+.1f}" for x in par.mu[:8])]
    if res["tech"]["ok"]:
        gid = res["tech"]["group"]
        L.append(f"  技术分部分（形式 {rm['form_t']}）：对持续部分的载荷 λa = {tp.lam_a:.3f}" + (f"，对账号开头的偏离的载荷 λz = {tp.lam_z:.3f}" if par.xi2 > 0.5 else "") + (f"，对短期漂移的载荷 λ1 = {tp.lam_1:.3f}" if par.w1 > 0.01 else "") + f"；技术分自己的持续部分方差 σg² = {tp.sg2:.2f}；自己的短期部分方差 νv² = {tp.nv2:.2f}（相关长度 {tp.lv:.0f}）；"
                 f"噪声放大 f_t = {tp.ft:.3f}；账号内技术分方差 σt² = {tp.s2t:.1f}；账号内技术分与成绩的协方差 σtc = {tp.stc:.1f}；组 {gid} 的偏移（前 5 项）：" + "，".join(f"{x:+.2f}" for x in tp.nu[gid][:5]))
    if room == "jade":
        cv = res["conversion"]
        L.append(f"  换算（玉之间截断成绩 → 真实终局成绩，玉之间权重）：期望终局成绩 = α + β × 期望截断成绩；α = {cv['alpha']:+.2f}（标准误 {cv['alpha_se']:.2f}），β = {cv['beta']:.3f}（标准误 {cv['beta_se']:.3f}）；来源：{cv.get('source', '')}")
    return [x for x in L if x]


def fmt_matrix(results: list[dict], names: list[str] | None = None, target: str = "now") -> str:
    """两两比较矩阵：第 i 行第 j 列 = 账号 i 的水平高于账号 j 的把握（各用自己的主结果）。"""
    n = len(results)
    ids = names or [str(r["account"]) for r in results]
    tl = dict(TARGETS)[target]
    L = [f"两两比较——{tl}（行账号高于列账号的把握；各用自己的主结果）：", "  | 账号 | " + " | ".join(ids) + " |", "  |---|" + "---|" * n]
    for i, ri in enumerate(results):
        cells = ["—" if i == j else f"{100 * conf_pair(ri, rj, target):.0f}%" for j, rj in enumerate(results)]
        L.append(f"  | {ids[i]} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# IND-2 新增入口：内存里的一份记录（完整记录）。现行默认行为（evaluate、load_params、命令）不变。
# ---------------------------------------------------------------------------------------------------------------
def evaluate_record(room: str, dates, scores, tech=None, *, complete: bool = True, **kw) -> dict:
    """IND-2：评价调用者给的一份内存记录（每个半庄的日期、修正后得分、可选的技术分；不读牌谱、不联网、不查昵称）。
    complete=True：玉之间的记录是完整的（每个半庄都在），用完整记录的参数 ~/riichiskill/ms/runs/ind2/params_jade_complete.json（p 的主值/低值/高值、牌运修正水平 old/full/raw、时间轴 games/games+day 用关键字选）；
    complete=False：抽样记录，用 IND-1 的现行参数。细节与参数见 c_evaluate.evaluate_record。"""
    from . import c_evaluate as CEV
    return CEV.evaluate_record(room, dates, scores, tech, complete=complete, **kw)
