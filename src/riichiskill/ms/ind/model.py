"""IND-1 的模型：参数估计（向前看的回归）、三种做法的后验、检验统计量。纯 numpy / scipy，不碰任何数据文件。

记号见 progress/IND-1.txt 开头的“模型与检验办法”。
  x   前 N 个半庄的成绩平均（原始 xr 或修正后 xc）；t 技术分窗口平均；o 其后全部半庄的修正后平均（n2 个半庄）。
  τ²  真实差距的方差（由向前看的回归反推）；s²  账号内方差；μ  人群均值（估参数那一折的账号平均，不加权）。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

ZQ = {0.5: 0.6744897501960817, 0.8: 1.2815515655446004, 0.95: 1.959963984540054}
V_FLOOR = 0.05


# ---------------------------------------------------------------------------------------------------------------
# 向前看的协方差与可预测方差（含抽样误差抬高的三明治修正）
# ---------------------------------------------------------------------------------------------------------------
def tau2_from_V(V: float, s2: float, N: float) -> float:
    """V = τ⁴ ÷ (τ² + s²/N) 的解。"""
    return float((V + np.sqrt(V * V + 4.0 * V * s2 / N)) / 2.0)


def prec_weights(tau2: float, s2: float, n2: np.ndarray) -> np.ndarray:
    w = 1.0 / (2.0 * tau2 + s2 / n2)
    return w / w.sum()


def fwd_cov(Z: np.ndarray, o: np.ndarray, w: np.ndarray):
    """Z (n,p)：预测量（已居中）；返回 (协方差向量 c (p,)，加权均值 zb (p,)，ob)。w 归一化。"""
    zb = (w[:, None] * Z).sum(0)
    ob = float((w * o).sum())
    c = ((w * (o - ob))[:, None] * (Z - zb)).sum(0)
    return c, zb, ob


def fwd_V(Z: np.ndarray, o: np.ndarray, w: np.ndarray, S: np.ndarray | None = None):
    """可预测部分的方差 V = c' S⁻¹ c，S = Z 的不加权协方差矩阵；并给抽样误差抬高的修正：
    E[ĉ'S⁻¹ĉ] ≈ V + tr(S⁻¹ Σ ŵ² e² z̃ z̃')，e = 回归残差（三明治）。返回 dict(V_raw, bias, V, c, beta, S)。"""
    Z = np.atleast_2d(Z.T).T if Z.ndim == 1 else Z
    if S is None:
        S = np.atleast_2d(np.cov(Z.T, bias=True))
    c, zb, ob = fwd_cov(Z, o, w)
    Sinv = np.linalg.inv(S)
    beta = Sinv @ c
    e = (o - ob) - (Z - zb) @ beta
    zc = Z - zb
    M = (zc * (w * e)[:, None]).T @ (zc * (w * e)[:, None])
    bias = float(np.trace(Sinv @ M))
    Vraw = float(c @ beta)
    return dict(V_raw=Vraw, bias=bias, V=max(Vraw - bias, V_FLOOR), c=c, beta=beta, S=S)


# ---------------------------------------------------------------------------------------------------------------
# 参数估计：做法 1、2（单个预测量）与做法 3（技术分加修正后记录）
# ---------------------------------------------------------------------------------------------------------------
def fit_single(x: np.ndarray, o: np.ndarray, n2: np.ndarray, N: float, s2: float, iters: int = 3, tau2_start: float = 10.0) -> dict:
    """做法 1、2：x = 前 N 个半庄的平均（原始或修正后）。"""
    mu_x = float(x.mean())
    mu_o = float(o.mean())
    xt = (x - mu_x)[:, None]
    S = np.atleast_2d(np.cov(xt.T, bias=True))
    tau2 = tau2_start
    for _ in range(iters):
        w = prec_weights(tau2, s2, n2)
        r = fwd_V(xt, o, w, S)
        tau2 = tau2_from_V(r["V"], s2, N)
    return dict(mu_x=mu_x, mu_o=mu_o, S=float(S[0, 0]), c=float(r["c"][0]), V_raw=r["V_raw"], bias=r["bias"], V=r["V"], tau2=tau2, s2=s2, N=float(N), n=int(len(x)))


def fit_tech(t: np.ndarray, grp: np.ndarray, x: np.ndarray, o: np.ndarray, n2: np.ndarray, N: float, s2: float, sig_tc: float, base: dict) -> dict:
    """做法 3 的参数。t = 技术分窗口平均（未居中），grp = 打分网络的组（0/1）；x = 修正后的前 N 个半庄平均；base = 同一批账号上做法 2 的 fit_single 结果。
    cθt（技术分与其后平均的协方差，已扣抽样误差抬高）、Stt（技术分的方差）、b = cθt ÷ Stt、τ²剩 = τ² − cθt²/Stt。"""
    off = np.array([t[grp == g].mean() if (grp == g).sum() > 0 else 0.0 for g in (0, 1)])
    tt = t - off[grp]
    mu_x = base["mu_x"]
    xt = x - mu_x
    tau2 = base["tau2"]
    w = prec_weights(tau2, s2, n2)
    Z = np.c_[tt, xt]
    S = np.atleast_2d(np.cov(Z.T, bias=True))
    r1 = fwd_V(tt[:, None], o, w, S[:1, :1])
    r2 = fwd_V(Z, o, w, S)
    c_t_raw = float(r1["c"][0])
    # 已扣抽样误差抬高的协方差：c_t_corr² ÷ Stt = V_tech
    c_t = float(np.sign(c_t_raw) * np.sqrt(r1["V"] * S[0, 0]))
    V_tech = r1["V"]
    # 保证 τ²剩 > 0
    V_cap = 0.98 * tau2
    if V_tech > V_cap:
        c_t *= float(np.sqrt(V_cap / V_tech))
        V_tech = V_cap
    return dict(off=off.tolist(), S_tt=float(S[0, 0]), S_tx=float(S[0, 1]), S_xx=float(S[1, 1]), c_t=c_t, c_t_raw=c_t_raw, V_tech=float(V_tech), b=float(c_t / S[0, 0]),
                tau2_res=float(tau2 - V_tech), V_comb_reg=float(r2["V"]), V_comb_reg_raw=float(r2["V_raw"]), sig_tc=float(sig_tc), tau2=float(tau2), s2=float(s2), N=float(N))


def m3_weights(par: dict, n1, corr: bool = True):
    """做法 3 的后验：返回 (a_t, a_x, d2)：θ̂ = a_t × t̃ + a_x × (x − μx)，后验方差 d2；n1 可以是每个账号的前 N 窗口里有修正项的半庄数。"""
    n1 = np.asarray(n1, np.float64)
    a = par["S_tt"]
    off = par["c_t"] + (par["sig_tc"] / n1 if corr else 0.0)
    d = par["tau2"] + par["s2"] / n1
    det = a * d - off * off
    det = np.where(det > 1e-9, det, 1e-9)
    A_t = (d * par["c_t"] - off * par["tau2"]) / det
    A_x = (-off * par["c_t"] + a * par["tau2"]) / det
    V = A_t * par["c_t"] + A_x * par["tau2"]
    return A_t, A_x, np.maximum(par["tau2"] - V, 1e-6)


# ---------------------------------------------------------------------------------------------------------------
# 后验：给定估好的参数，对另一批账号给出 (预测的其后平均 pred，后验标准差 d)
# ---------------------------------------------------------------------------------------------------------------
def posterior(method: str, fit: dict, tech: dict | None, acc_arr: dict, mu_o: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """method：'r'（做法 1，只用原始记录）、'c'（做法 2，只用修正后记录）、'3b'（做法 3，带误差相关）、'3a'（做法 3，独立处理）。
    acc_arr：要评价的账号的数组（xr、xc、t、grp、n1）。返回 (θ̂, d, pred = μo + θ̂)。"""
    n1 = acc_arr["n1"]
    if method in ("r", "c"):
        key = "xr" if method == "r" else "xc"
        kap = fit["tau2"] / (fit["tau2"] + fit["s2"] / n1)
        th = kap * (acc_arr[key] - fit["mu_x"])
        d2 = fit["tau2"] * (1.0 - kap)
    else:
        tt = acc_arr["t"] - np.asarray(tech["off"])[acc_arr["grp"]]
        A_t, A_x, d2 = m3_weights(tech, n1, corr=(method == "3b"))
        th = A_t * tt + A_x * (acc_arr["xc"] - fit["mu_x"])
    return th, np.sqrt(d2), mu_o + th


# ---------------------------------------------------------------------------------------------------------------
# 检验统计量
# ---------------------------------------------------------------------------------------------------------------
def wilson(k: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(mid - h), float(mid + h)


def coverage(o: np.ndarray, pred: np.ndarray, sd: np.ndarray, levels=(0.5, 0.8, 0.95)) -> dict:
    """区间 pred ± z × sd 盖住 o 的比例；标准化残差的均值与标准差。"""
    z = (o - pred) / sd
    n = len(z)
    out = dict(n=n, z_mean=float(z.mean()), z_mean_se=float(z.std(ddof=1) / np.sqrt(n)), z_sd=float(z.std(ddof=1)), z_sd_se=float(z.std(ddof=1) / np.sqrt(2.0 * n)),
               tail3=float((np.abs(z) > 3).mean()))
    for lev in levels:
        k = float((np.abs(z) <= ZQ[lev]).sum())
        lo, hi = wilson(k, n)
        out[f"cov{int(lev * 100)}"] = k / n
        out[f"cov{int(lev * 100)}_lo"] = lo
        out[f"cov{int(lev * 100)}_hi"] = hi
    return out


def pair_sample(n_acc: int, n_pairs: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    a = rng.integers(0, n_acc, n_pairs)
    b = rng.integers(0, n_acc - 1, n_pairs)
    b = np.where(b >= a, b + 1, b)
    return a, b


def pair_calibration(pred: np.ndarray, sd_out: np.ndarray, th: np.ndarray, d: np.ndarray, o: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                     nbin: int = 10, boot: int = 200, seed: int = 0) -> dict:
    """预测“其后平均 A 高于 B”的概率 p = Φ((pred_A − pred_B) ÷ √(sd_A² + sd_B²))，每对摆成预测较高的在前（p ≥ 0.5）；
    十个等量档的（预测平均概率，实际比例，区间）；整体的校准斜率；对真实实力的判对把握的分布。sd_out = √(d² + ω² + s²/n2)；th、d = 后验均值与标准差。"""
    mu = pred[pa] - pred[pb]
    sd = np.sqrt(sd_out[pa] ** 2 + sd_out[pb] ** 2)
    swap = mu < 0
    a = np.where(swap, pb, pa)
    b = np.where(swap, pa, pb)
    p = norm.cdf(np.abs(mu) / sd)
    win = (o[a] > o[b]).astype(np.float64) + 0.5 * (o[a] == o[b])
    c_true = norm.cdf(np.abs(th[pa] - th[pb]) / np.sqrt(d[pa] ** 2 + d[pb] ** 2))
    edges = np.quantile(p, np.linspace(0, 1, nbin + 1))
    bi = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nbin - 1)
    rng = np.random.default_rng(seed)
    n_acc = len(pred)
    pa2, pb2 = a, b
    B = np.empty((boot, nbin))
    for k in range(boot):
        m = rng.poisson(1.0, n_acc).astype(np.float64)
        wgt = m[pa2] * m[pb2]
        num = np.bincount(bi, weights=wgt * win, minlength=nbin)
        den = np.bincount(bi, weights=wgt, minlength=nbin)
        B[k] = num / np.maximum(den, 1e-12)
    rows = []
    for j in range(nbin):
        m = bi == j
        rows.append(dict(bin=j + 1, n=int(m.sum()), p_pred=float(p[m].mean()), p_obs=float(win[m].mean()), lo=float(np.percentile(B[:, j], 2.5)), hi=float(np.percentile(B[:, j], 97.5))))
    # 校准斜率：十档的 Φ⁻¹(实际比例) 对 Φ⁻¹(预测概率) 的最小二乘斜率（理想 1）；区间用同一批账号泊松重抽样得到的各档实际比例重算
    xs = norm.ppf(np.array([r["p_pred"] for r in rows]))
    ys = norm.ppf(np.clip(np.array([r["p_obs"] for r in rows]), 1e-4, 1 - 1e-4))
    slope = float(np.polyfit(xs, ys, 1)[0])
    sl_b = np.array([np.polyfit(xs, norm.ppf(np.clip(B[k], 1e-4, 1 - 1e-4)), 1)[0] for k in range(boot)])
    brier = float(((p - win) ** 2).mean())
    brier0 = float(((0.5 - win) ** 2).mean())
    out = dict(rows=rows, slope=slope, slope_lo=float(np.percentile(sl_b, 2.5)), slope_hi=float(np.percentile(sl_b, 97.5)), brier=brier, brier_skill=1 - brier / brier0, n_pairs=int(len(p)),
               p_obs_all=float(win.mean()), p_pred_all=float(p.mean()),
               frac80=float((c_true >= 0.8).mean()), frac90=float((c_true >= 0.9).mean()), frac95=float((c_true >= 0.95).mean()), c_true_mean=float(c_true.mean()))
    return out


def pred_slope(o: np.ndarray, pred: np.ndarray, sd: np.ndarray) -> dict:
    """账号层面的校准斜率：其后平均 ō 对预测 pred 的加权回归（权重 1/sd²）；理想斜率 1（后验均值的大小正好）；三明治标准误。"""
    w = 1.0 / sd ** 2
    w = w / w.sum()
    pb = (w * pred).sum()
    ob = (w * o).sum()
    sxx = (w * (pred - pb) ** 2).sum()
    b = (w * (pred - pb) * (o - ob)).sum() / sxx
    e = (o - ob) - b * (pred - pb)
    se = float(np.sqrt(((w * (pred - pb) * e) ** 2).sum()) / sxx)
    return dict(slope=float(b), slope_se=se)


def group_table(z: np.ndarray, key: np.ndarray, ngroup: int = 5) -> list[dict]:
    """按 key 分 ngroup 个等量组（组界取 key 的分位数）；每组：账号数、z 的均值与标准误、z 的标准差、80% 覆盖率。"""
    edges = np.quantile(key, np.linspace(0, 1, ngroup + 1))
    gi = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, ngroup - 1)
    rows = []
    for g in range(ngroup):
        m = gi == g
        zz = z[m]
        rows.append(dict(group=g + 1, n=int(m.sum()), key_lo=float(key[m].min()), key_hi=float(key[m].max()), z_mean=float(zz.mean()), z_se=float(zz.std(ddof=1) / np.sqrt(len(zz))),
                         z_sd=float(zz.std(ddof=1)), cov80=float((np.abs(zz) <= ZQ[0.8]).mean())))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# 额外方差 ω²（补救办法）：矩方法，嵌套交叉拟合
# ---------------------------------------------------------------------------------------------------------------
def omega2_moment(o: np.ndarray, pred: np.ndarray, d: np.ndarray, s2: float, n2: np.ndarray, w: np.ndarray) -> float:
    r = (o - pred) ** 2 - d ** 2 - s2 / n2
    return float(max(0.0, (w * r).sum() / w.sum()))
