"""IND-1 第四步：一个账号的评价（命令 evaluate_account.py 与指定账号报告共用）。只用账号编号；只读本机的账号半庄表与 params.json；不联网。

流程：取这个账号的前 upto 个半庄 → 算原始记录平均、修正后记录平均、技术分窗口平均 → 从 params.json 取该账号折的参数（折 f 的账号用折 1−f 的账号估的参数，所以这个账号自己的数据不在参数里）
→ 三种做法各给后验均值与标准差 → 加上额外方差 ω² 得到校准过的区间 → 人群百分位及其区间 → 玉之间另给换算后的真实终局成绩口径。
参数按窗口长度 N 在已拟合的网格（玉之间 20、50、100、200、500；王座之间再加 1,000）之间对 log N 线性内插；超出最大网格的部分沿用最大网格的参数并标“外推”。
视野：h100 = 评价的对象是紧接着的 100 个半庄的平均得分水平（第二步固定视野检验通过的口径，默认）；all = 其后全部半庄的平均（受“其后还打多少”影响）。
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl
from scipy.stats import norm

from . import model as M
from . import paths as P
from .window import fold_of

Z80 = 1.2815515655446004
Z95 = 1.959963984540054
LABEL = {"r": "做法 1 只用原始记录", "c": "做法 2 只用修正后记录", "3b": "做法 3 修正后记录加技术分"}
MIN_GAMES = 20
HORIZON_GAMES = 100
ROOM_NAME = {"jade": "玉之间", "throne": "王座之间"}


def load_params(path=None) -> dict:
    return json.load(open(path or (P.RUN / "params.json"), encoding="utf-8"))


def _interp(sa: dict, sb: dict, w: float) -> dict:
    out = {}
    for k, v in sa.items():
        if isinstance(v, dict):
            out[k] = {kk: (1 - w) * vv + w * sb[k][kk] for kk, vv in v.items()}
        else:
            out[k] = (1 - w) * v + w * sb[k]
    return out


def get_set(params: dict, room: str, hz: str, kind: str, N: float, fold: int) -> dict:
    """该房间、视野、类（rec / tech）、折的参数，按 N 对 log N 线性内插。附带 N_lo、N_hi、w_hi（内插权重）、extrapolated、N_grid_max。"""
    fits = params["rooms"][room]["fits"][hz][kind]
    Ns = sorted(int(k) for k in fits)
    key = f"fold{fold}" if fold in (0, 1) else "all"
    N = float(N)
    ext = N > Ns[-1]
    if N <= Ns[0]:
        out, lo, hi, w = dict(fits[str(Ns[0])][key]), Ns[0], Ns[0], 0.0
    elif N >= Ns[-1]:
        out, lo, hi, w = dict(fits[str(Ns[-1])][key]), Ns[-1], Ns[-1], 0.0
    else:
        hi = next(k for k in Ns if k > N)
        lo = max(k for k in Ns if k <= N)
        w = float((np.log(N) - np.log(lo)) / (np.log(hi) - np.log(lo)))
        out = _interp(fits[str(lo)][key], fits[str(hi)][key], w)
    out.update(extrapolated=bool(ext), N_grid_max=Ns[-1], N_lo=lo, N_hi=hi, w_hi=w, N_query=N)
    return out


def load_account(room: str, acc: int) -> pl.DataFrame:
    return pl.scan_parquet(P.RUN / f"{room}_games.parquet").filter(pl.col("acc") == int(acc)).sort("pos").collect()


def tech_prefix(has_t: np.ndarray, need: float = 0.9) -> int:
    """技术分覆盖够用的最长前缀：前 p 个半庄里有技术分的不少于 0.9 p，且第 p 个半庄自己有技术分；p 取满足条件的最大值（至少 20）；没有则 0。"""
    has_t = np.asarray(has_t, bool)
    p = np.arange(1, len(has_t) + 1)
    cum = np.cumsum(has_t)
    ok = (cum >= need * p) & (p >= MIN_GAMES) & has_t
    return int(p[ok].max()) if ok.any() else 0


def evaluate(room: str, acc: int, params: dict, upto: int | None = None, hz: str = "h100", fold: int | None = None, df: pl.DataFrame | None = None) -> dict:
    """返回 dict：account、room、fold、n_games、hz、methods（r、c、3b 各一个结果 dict）、primary（校准后区间最窄的做法）、conversion（玉之间）、realized（若有其后的半庄）。"""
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
    res = dict(account=int(acc), room=room, fold=f, n_games=g, n_valid=n1, hz=hz, methods={}, upto=upto)
    xr, xc = float(y[ok].mean()), float(c[ok].mean())
    # ---- 做法 1、2：只用记录 ----
    pr = get_set(params, room, hz, "rec", g, f)
    res["set_rec"] = pr
    for m, tau2k, mux, x in (("r", "tau2_r", "mu_xr", xr), ("c", "tau2_c", "mu_xc", xc)):
        tau2 = pr[tau2k]
        s2 = pr["sr2"] if m == "r" else pr["sc2"]
        kap = tau2 / (tau2 + s2 / n1)
        th = kap * (x - pr[mux])
        d = float(np.sqrt(tau2 * (1 - kap)))
        res["methods"][m] = dict(window=g, n_valid=n1, theta=float(th), m=float(pr["mu_o"] + th), d=d, omega2=float(pr["omega2"][m]), tau=float(np.sqrt(tau2)), s2_forecast=float(pr["sc2"]),
                                 mu_o=float(pr["mu_o"]), extrapolated=pr["extrapolated"], x=x, mu_x=float(pr[mux]), kappa=float(kap), n_fit=float(pr["n"]))
    # ---- 做法 3：技术分覆盖够的最长前缀 ----
    ht = ~np.isnan(tech)
    pl_len = tech_prefix(ht)
    if pl_len >= MIN_GAMES and ht.any() and int(grp[ht][0]) in (0, 1):
        okp = ok[:pl_len]
        n1p = int(okp.sum())
        xcp = float(c[:pl_len][okp].mean())
        tp = float(tech[:pl_len][ht[:pl_len]].mean())
        pt = get_set(params, room, hz, "tech", pl_len, f)
        res["set_tech"] = pt
        gid = int(grp[ht][0])
        off = pt["off0"] if gid == 0 else pt["off1"]
        tt = tp - off
        par = dict(S_tt=pt["S_tt"], c_t=pt["c_t"], tau2=pt["tau2_c"], s2=pt["sc2"], sig_tc=pt["sig_tc"])
        A_t, A_x, d2 = M.m3_weights(par, np.array([float(n1p)]), corr=True)
        th = float(A_t[0] * tt + A_x[0] * (xcp - pt["mu_xc"]))
        res["methods"]["3b"] = dict(window=pl_len, n_valid=n1p, theta=th, m=float(pt["mu_o"] + th), d=float(np.sqrt(d2[0])), omega2=float(pt["omega2"]["3b"]), tau=float(np.sqrt(pt["tau2_c"])),
                                    s2_forecast=float(pt["sc2"]), mu_o=float(pt["mu_o"]), extrapolated=pt["extrapolated"], x=xcp, mu_x=float(pt["mu_xc"]), t=tp, tt=float(tt), group=gid, group_offset=float(off),
                                    a_t=float(A_t[0]), a_x=float(A_x[0]), n_fit=float(pt["n"]))
    # ---- 区间与百分位 ----
    for m, r in res["methods"].items():
        r["d_eff"] = float(np.sqrt(r["d"] ** 2 + r["omega2"]))
        # 人群百分位：评价对象 = 接着 100 个半庄的实力水平 S = θ + 漂移；人群里 S 的标准差 = √(τ² + ω²)；S 的后验标准差 = d_eff（= √(d² + ω²)），所以区间与点估计一致、且后验方差不会超过先验方差
        r["sig_pop"] = float(np.sqrt(r["tau"] ** 2 + r["omega2"]))
        r["R"] = float(1.0 - r["d"] ** 2 / r["tau"] ** 2)
        for lev, z in ((80, Z80), (95, Z95)):
            r[f"ci{lev}"] = (r["m"] - z * r["d_eff"], r["m"] + z * r["d_eff"])
            r[f"pct_ci{lev}"] = (float(norm.cdf((r["theta"] - z * r["d_eff"]) / r["sig_pop"])), float(norm.cdf((r["theta"] + z * r["d_eff"]) / r["sig_pop"])))
        r["pct"] = float(norm.cdf(r["theta"] / r["sig_pop"]))
        if hz == "h100":
            half = Z80 * float(np.sqrt(r["d_eff"] ** 2 + r["s2_forecast"] / HORIZON_GAMES))
            r["fc80"] = (r["m"] - half, r["m"] + half)
    res["primary"] = min(res["methods"], key=lambda k: res["methods"][k]["d_eff"])
    if room == "jade":
        cv = params["conversion"]["pooled"]
        res["conversion"] = dict(beta=cv["beta"], beta_se=cv["beta_se"], alpha=cv["alpha"], alpha_se=cv["alpha_se"], source=cv.get("source", ""))
    # ---- 若给了 upto 且其后还有半庄：紧接着 100 个半庄的实际（只作对照，不参与评价）----
    if upto is not None and full.height > g:
        yy = full["y"].to_numpy().astype(np.float64)
        LL = full["L"].to_numpy().astype(np.float64)
        cc = np.where(~np.isnan(LL), yy - LL, np.nan)
        seg = cc[g:g + HORIZON_GAMES]
        seg = seg[~np.isnan(seg)]
        if len(seg) >= MIN_GAMES:
            res["realized"] = dict(n=int(len(seg)), mean=float(seg.mean()))
    return res


def conf_pair(ra: dict, rb: dict) -> float:
    """A 的真实实力高于 B 的把握：Φ((m_A − m_B) ÷ √(d_effA² + d_effB²))；各用自己的主做法（校准过的区间最窄的做法）。"""
    a, b = ra["methods"][ra["primary"]], rb["methods"][rb["primary"]]
    return float(norm.cdf((a["m"] - b["m"]) / np.sqrt(a["d_eff"] ** 2 + b["d_eff"] ** 2)))


# ---------------------------------------------------------------------------------------------------------------
# 报告文字
# ---------------------------------------------------------------------------------------------------------------
def calib_line(params: dict, room: str, hz: str, N: float, method: str) -> str:
    """该 N 最近的、同视野的第二步检验结果（校准后版本）：区间实际盖住的比例。"""
    cal = params.get("calibration", {}).get(room, {}).get(hz)
    if not cal:
        return ""
    Ns = sorted(int(k) for k in cal)
    near = min(Ns, key=lambda k: abs(np.log(max(N, 1)) - np.log(k)))
    row = cal[str(near)].get(method) or cal[str(near)].get("3b") or cal[str(near)].get("c")
    if not row:
        return ""
    return (f"同类检验：第二步检验里窗口 {near} 个半庄、{row['n_acc']:,} 个账号，区间加上 ω² 之后，名义 80% 的实际盖住 {100 * row['cov80']:.1f}%，名义 95% 的实际盖住 {100 * row['cov95']:.1f}%"
            f"（详见 progress/IND-1.txt 第二步校准表）")


def fmt_report(res: dict, params: dict, vs: list[dict] | None = None, show_params: bool = True, name: str | None = None, vs_names: list[str] | None = None) -> str:
    """name：报告里对这个账号的称呼（默认“账号 编号”；指定账号的私人文件里用标签甲到辛，不出现编号）。"""
    room = res["room"]
    who = name or f"账号 {res['account']}"
    hzn = {"h100": f"紧接着的 {HORIZON_GAMES} 个半庄的平均得分水平（假如这个账号接着打满 {HORIZON_GAMES} 个半庄）",
           "all": "其后全部半庄的平均得分水平（受“其后还打多少”影响，偏乐观）"}[res["hz"]]
    cut = f"（只用前 {res['upto']} 个半庄）" if res.get("upto") else ""
    popu = (f"打满评价窗口之后又接着打满 {HORIZON_GAMES} 个半庄的账号（与第二步固定视野检验用的同一类账号）" if res["hz"] == "h100" else "评价窗口之后至少还有 1 个半庄的账号（与第二步主检验用的同一类账号）")
    L = [f"{who}　房间：{ROOM_NAME[room]}　用了 {res['n_games']} 个半庄{cut}（有牌运修正项的 {res['n_valid']} 个）　参数折 {res['fold']}（这个账号自己的数据不在它用的这套参数里）",
         f"实力 = {hzn}；单位：分/半庄，按该房间的名次权重计分，牌运已修正；“相对人群”= 减去人群平均。人群 = {popu}。"
         f"区间 = 后验标准差平方加额外方差 ω² 后开方，乘 1.2816（80%）或 1.9600（95%）；人群百分位按这个实力水平在人群里的正态分布（均值 μo，标准差 √(τ² + ω²)）换算。", ""]
    pm = res["primary"]
    for m in ("r", "c", "3b"):
        if m not in res["methods"]:
            continue
        r = res["methods"][m]
        star = "　〔主结果：区间最窄的做法〕" if m == pm else ""
        L.append(f"{LABEL[m]}（用前 {r['window']} 个半庄）{star}")
        L.append(f"　实力估计 {r['m']:+.2f}（相对人群 {r['theta']:+.2f}）；后验标准差 {r['d']:.2f}；ω² = {r['omega2']:.1f}；用于区间的标准差 {r['d_eff']:.2f}")
        L.append(f"　80% 区间 [{r['ci80'][0]:+.2f}, {r['ci80'][1]:+.2f}]；95% 区间 [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]")
        L.append(f"　人群百分位 {100 * r['pct']:.0f}（80% 区间 {100 * r['pct_ci80'][0]:.0f}–{100 * r['pct_ci80'][1]:.0f}；95% 区间 {100 * r['pct_ci95'][0]:.0f}–{100 * r['pct_ci95'][1]:.0f}）；"
                 f"人群里{'接下来 %d 个半庄' % HORIZON_GAMES if res['hz'] == 'h100' else '其后全部半庄'}实力水平的标准差 √(τ² + ω²) = {r['sig_pop']:.2f}（持续的真实实力 τ = {r['tau']:.2f}，加随时间的漂移 ω²）；"
                 f"这个做法看到的真实差距的比例 R = {100 * r['R']:.0f}%")
        if r["R"] < 0.15:
            L.append("　注意：这个做法只看到不到 15% 的真实差距，对这个账号几乎没有区分力。")
        if "fc80" in r:
            L.append(f"　预测接下来 {HORIZON_GAMES} 个半庄的实际平均得分（含那 {HORIZON_GAMES} 个半庄自己的牌运与发挥波动之后）：80% 区间 [{r['fc80'][0]:+.2f}, {r['fc80'][1]:+.2f}]")
        if r["extrapolated"]:
            L.append(f"　这个账号的窗口 {r['window']} 个半庄超出已拟合的最大窗口 {params['rooms'][room]['grid_N'][-1]}，人群参数沿用最大窗口的一套，把握更低")
        if room == "jade":
            cv = res["conversion"]
            L.append(f"　真实终局成绩口径（期望终局成绩 = {cv['alpha']:+.2f} + {cv['beta']:.3f} × 期望截断成绩；斜率标准误 {cv['beta_se']:.3f}，截距标准误 {cv['alpha_se']:.2f}，区间未含换算式本身的不确定）："
                     f"实力 {cv['alpha'] + cv['beta'] * r['m']:+.2f}；80% 区间 [{cv['alpha'] + cv['beta'] * r['ci80'][0]:+.2f}, {cv['alpha'] + cv['beta'] * r['ci80'][1]:+.2f}]；"
                     f"95% 区间 [{cv['alpha'] + cv['beta'] * r['ci95'][0]:+.2f}, {cv['alpha'] + cv['beta'] * r['ci95'][1]:+.2f}]")
        cl = calib_line(params, room, res["hz"], r["window"], m)
        if cl:
            L.append("　" + cl)
        L.append("")
    if "3b" not in res["methods"]:
        L.append("这个账号没有可用的技术分（玉之间只给至少 100 个半庄的账号打了分），只给做法 1、2。")
        L.append("")
    if "realized" in res:
        rl = res["realized"]
        pr = res["methods"][pm]
        half = Z80 * float(np.sqrt(pr["d_eff"] ** 2 + pr["s2_forecast"] / max(rl["n"], 1)))
        inside = abs(rl["mean"] - pr["m"]) <= half
        L.append(f"对照（只作检查，不参与评价）：这个账号其后紧接着的 {rl['n']} 个半庄的实际修正后平均 {rl['mean']:+.2f}，主结果的预测 {pr['m']:+.2f}，"
                 f"80% 预测区间 [{pr['m'] - half:+.2f}, {pr['m'] + half:+.2f}]，实际{'落在区间内' if inside else '落在区间外'}。")
        L.append("")
    if vs:
        L.append("和其他账号比（同房间；把握 = 前者的实力水平高于后者的概率 Φ((m前 − m后) ÷ √(d前² + d后²))，d = 用于区间的标准差（后验标准差平方加 ω² 后开方），各用自己的主结果）：")
        for i, o in enumerate(vs):
            on = vs_names[i] if vs_names else f"账号 {o['account']}"
            L.append(f"　{who} 对 {on}：{100 * conf_pair(res, o):.0f}%")
        L.append("")
    if show_params:
        L.extend(fmt_params(res, params))
    return "\n".join(L).rstrip() + "\n"


def fmt_params(res: dict, params: dict) -> list[str]:
    """本次评价用到的全部参数（都来自 params.json）。"""
    room, hz, f = res["room"], res["hz"], res["fold"]
    L = ["本次评价用到的参数（全部来自 ~/riichiskill/ms/runs/ind1/params.json；这个账号在折 %d，所以用折 %d 的账号估出的一套；窗口长度在已拟合的窗口之间按对数内插）" % (f, 1 - f),
         f"  版本 {params.get('version', '')}，生成于 {params.get('created', '')}；折 = 账号编号经 splitmix64（盐 20261205）取模 2"]

    def hdr(s):
        return f"  {s['kind']}：窗口 {s['N']:.0f}（插在 {s['lo']} 与 {s['hi']} 之间，较大一档的权重 {s['w']:.2f}；估这套参数的账号数约 {s['n']:,.0f}）"
    sr = res["set_rec"]
    L.append(hdr(dict(kind="记录类参数（做法 1、2）", N=sr["N_query"], lo=sr["N_lo"], hi=sr["N_hi"], w=sr["w_hi"], n=sr["n"])))
    L.append(f"    μo（评价对象的人群平均）= {sr['mu_o']:+.2f}；μxr（原始记录平均的人群平均）= {sr['mu_xr']:+.2f}；μxc（修正后记录平均的人群平均）= {sr['mu_xc']:+.2f}")
    L.append(f"    账号内方差：原始 s²r = {sr['sr2']:.0f}，修正后 s²c = {sr['sc2']:.0f}；真实差距的方差：τ1²（原始记录）= {sr['tau2_r']:.2f}，τ2²（修正后记录）= {sr['tau2_c']:.2f}")
    L.append(f"    额外方差 ω²：做法 1 = {sr['omega2']['r']:.1f}，做法 2 = {sr['omega2']['c']:.1f}")
    if "set_tech" in res:
        st = res["set_tech"]
        L.append(hdr(dict(kind="技术分类参数（做法 3）", N=st["N_query"], lo=st["N_lo"], hi=st["N_hi"], w=st["w_hi"], n=st["n"])))
        L.append(f"    μo = {st['mu_o']:+.2f}；μxc = {st['mu_xc']:+.2f}；技术分各组的组内偏移：组 0 = {st['off0']:+.2f}，组 1 = {st['off1']:+.2f}（这个账号在组 {res['methods']['3b']['group']}）")
        L.append(f"    技术分窗口平均的方差 Stt = {st['S_tt']:.2f}；技术分与其后平均的协方差 cθt = {st['c_t']:.2f}；技术分单用的先验斜率 b = cθt ÷ Stt = {st['b']:.3f}；"
                 f"技术分解释之后剩下的真实差距方差 τ²剩 = {st['tau2_res']:.2f}")
        L.append(f"    账号内每个半庄的技术分与修正后成绩的协方差 σtc = {st['sig_tc']:.1f}（相关 ρ = {st['rho_tc']:.4f}）；技术分账号内方差 σt² = {st['st2']:.1f}；τ2² = {st['tau2_c']:.2f}；s²c = {st['sc2']:.0f}")
        L.append(f"    做法 3 的后验权重（这个账号）：θ̂ = {res['methods']['3b']['a_t']:.3f} × 去偏移的技术分 + {res['methods']['3b']['a_x']:.3f} × 修正后记录平均的偏差；额外方差 ω²（做法 3b）= {st['omega2']['3b']:.1f}")
    if room == "jade":
        cv = res["conversion"]
        L.append(f"  换算（玉之间截断成绩 → 真实终局成绩，玉之间权重）：期望终局成绩 = α + β × 期望截断成绩；α = {cv['alpha']:+.2f}（标准误 {cv['alpha_se']:.2f}），β = {cv['beta']:.3f}（标准误 {cv['beta_se']:.3f}）；"
                 f"来源：{cv.get('source', '')}")
    pm = res["methods"][res["primary"]]
    qs = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    L.append(f"  人群里实力水平的分位数（按主做法的参数：μo + √(τ² + ω²) × Φ⁻¹(q) = {pm['mu_o']:+.2f} + {pm['sig_pop']:.2f} × Φ⁻¹(q)；分/半庄）："
             + "；".join(f"{int(q * 100)}% = {pm['mu_o'] + pm['sig_pop'] * float(norm.ppf(q)):+.2f}" for q in qs))
    pq = params.get("population_quantiles", {}).get(room)
    if pq:
        Ns = sorted({int(r["N"]) for r in pq})
        near = min(Ns, key=lambda k: abs(np.log(max(pm["window"], 1)) - np.log(k)))
        rows = [r for r in pq if int(r["N"]) == near]
        cols = [("q01", "1%"), ("q05", "5%"), ("q10", "10%"), ("q25", "25%"), ("q50", "50%"), ("q75", "75%"), ("q90", "90%"), ("q95", "95%"), ("q99", "99%")]
        L.append(f"  评价人群里的分位数表（第三步表 3，窗口 {near} 个半庄：前两行 = 预测值 μo + θ̂ 在评价账号里的分位数，最后一行 = 模型给出的持续真实实力分位数 μo + τΦ⁻¹(q)；"
                 "分/半庄；每个分位点两侧至少 20 个账号，空缺 = 不足 20 个）：")
        L.append("    | 量 | 账号数 | " + " | ".join(t for _, t in cols) + " |")
        L.append("    |---|---|" + "---|" * len(cols))
        for r in rows:
            vals = [(f"{float(r[k]):+.2f}" if r.get(k) not in ("", None) else "") for k, _ in cols]
            L.append(f"    | {r['method']} | {int(float(r['n_acc'])):,} | " + " | ".join(vals) + " |")
    return L


def fmt_matrix(results: list[dict], names: list[str] | None = None) -> str:
    """两两比较矩阵：第 i 行第 j 列 = 账号 i 的真实实力高于账号 j 的把握（各用自己的主结果）。names：行列的称呼（默认账号编号）。"""
    n = len(results)
    ids = names or [str(r["account"]) for r in results]
    L = ["两两比较（行账号的真实实力高于列账号的把握；各用自己的主结果）：",
         "  | 账号 | " + " | ".join(ids) + " |", "  |---|" + "---|" * n]
    for i, ri in enumerate(results):
        cells = ["—" if i == j else f"{100 * conf_pair(ri, rj):.0f}%" for j, rj in enumerate(results)]
        L.append(f"  | {ids[i]} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
