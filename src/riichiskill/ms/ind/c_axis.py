"""IND-2：结构模型的“时间轴”可选版本（抽到的半庄序号 g / 日历天数 d / 两者各一项）。

IND-1 的结构模型（struct.py）把潜在水平写成 θ(t) = a + u1(t) + z(t)，时间 t = 抽到的第几个半庄。这里把每一项挂在可选的时间轴上：
    θ = a + Σ_i u_i(t^(轴_i)) + Σ_e z_e(t^(轴_e))
    a   ：账号持续的真实实力，方差 τ²
    u_i ：OU 漂移（相关 exp(−|Δt|/ℓ)），方差 ω_i²，轴 g（Δ = 半庄序号之差）或 d（Δ = 日历天数之差）
    z_e ：账号开头的偏离 z(t) = ζ exp(−t/ℓ)，方差 ξ_e²，t = 从该账号第一个半庄起数的半庄序号（g，从 1 起）或天数（d，第一天 = 1）
块平均（前 100 个半庄每 25 个一块，之后每 100 个一块；只取完整的块；有修正项的半庄不少于 95% 的块才算）：x_j = μ(j) + 块内全部半庄的 θ 的平均 + 噪声，噪声方差 (1 + f) s² / m_j（拟合似然里与 IND-1 一样取块长 m_j；后验里取块里有修正项的半庄数）。
块平均之间的协方差只需要每个块的几个统计量（对每个 OU 项 A、B、W、S、T，对每个衰减项 D），与块内半庄的具体时间有关：
    j 块在 k 块之前：Cov = ω² exp(−(S_k − T_j)/ℓ) A_j B_k / (m_j m_k)；块自己：ω² W_j / m_j²（m_j = 块长）
    A_j = Σ_{i∈j} exp(−(T_j − t_i)/ℓ)，B_j = Σ_{i∈j} exp(−(t_i − S_j)/ℓ)，W_j = Σ_{i,i'∈j} exp(−|t_i − t_i'|/ℓ)，S、T = 块里第一个与最后一个半庄的时间
    衰减项：D_j = 块内 exp(−t_i/ℓ0) 的平均，Cov = ξ² D_j D_k
在半庄序号轴上（t_i = 序号）这些式子化成 struct.py 的 ou_cross 与 decay_mean（测试里逐项核对）。
似然与 IND-1 的 struct_fit.Lik 同形（人群平均路径 μ 每块一个自由值，按广义最小二乘消去），只是每个账号用自己的协方差矩阵（日历轴上每个账号的块间隔不同），
所以不再把相同缺失形态的账号合并，而是用 numba 逐账号做 Cholesky。−2logL 的常数与 IND-1 相同，可以直接对比。
"""
from __future__ import annotations

import time

import numpy as np
import polars as pl
from numba import njit
from scipy.optimize import minimize

from .window import Games

JMU = 30                    # 人群平均路径的自由块数（之后沿用最后一个值）
NEED = 0.95                 # 块里有修正项的半庄不少于 NEED × 块长才算有效块
Z80 = 1.2815515655446004
Z95 = 1.959963984540054


# ---------------------------------------------------------------------------------------------------------------
# 数据：账号半庄表 + 日历天数
# ---------------------------------------------------------------------------------------------------------------
class GamesD(Games):
    """Games 加上每个半庄的日期（天，整数）与两条时间轴：gidx = 抽到的半庄序号（从 1 起），day = 从该账号第一个半庄起数的天数（第一天 = 1）。"""

    def __init__(self, df: pl.DataFrame, **kw):
        super().__init__(df, **kw)
        d = df["date"].to_numpy().astype(np.float64)
        self.date = d
        self.day = d - np.repeat(d[self.start], self.ng) + 1.0
        self.gidx = (self.pos + 1).astype(np.float64)
        dd = np.diff(d)
        inner = np.ones(len(dd), bool)
        inner[self.start[1:] - 1] = False
        if (dd[inner] < 0).any():
            raise RuntimeError("同一账号内日期不是不减的")

    def axis(self, ax: str) -> np.ndarray:
        return self.gidx if ax == "g" else self.day


def reindex(df: pl.DataFrame, keep: np.ndarray | None = None, min_games: int = 21) -> pl.DataFrame:
    """（抽稀后）重新给每个账号的半庄编号 pos 与总数 G；只留至少 min_games 个半庄的账号。df 必须已按（账号，原次序）排好。"""
    if keep is not None:
        df = df.filter(pl.Series(keep))
    df = df.with_columns(pl.int_range(pl.len()).over("acc").cast(pl.Int32).alias("pos"), pl.len().over("acc").cast(pl.Int32).alias("G"))
    return df.filter(pl.col("G") >= min_games)


# ---------------------------------------------------------------------------------------------------------------
# 块表
# ---------------------------------------------------------------------------------------------------------------
def make_blocks(G: Games, acc_sel: np.ndarray | None = None, q: int = 25, B: int = 100, need: float = NEED) -> dict:
    """每个账号的块（前 100 个半庄每 q 个一块，之后每 B 个一块，只取完整的块；有修正项的半庄不足 need × 块长的块丢掉）。
    返回按账号排好的扁平数组（只含有效块）：acc（账号序号）、s（起点）、n（块长）、pidx（人群平均路径的序号）、lo、hi（半庄表里的行区间）、
    cnt（有修正项的半庄数）、xbar（块平均）、ss（块内平方和）、ptr（每个账号的块在扁平数组里的起点，长度 = 账号数 + 1）、accs（出现的账号序号）。"""
    ng = G.ng
    accs = np.arange(G.n_acc) if acc_sel is None else np.asarray(acc_sel, np.int64)
    ngs = ng[accs]
    nq = np.minimum(B // q, ngs // q)
    nB = np.maximum(ngs // B - 1, 0)
    Ja = nq + nB
    tot = int(Ja.sum())
    aid = np.repeat(np.arange(len(accs)), Ja)
    off = np.cumsum(Ja) - Ja
    w = np.arange(tot) - np.repeat(off, Ja)
    nq_b = nq[aid]
    isq = w < nq_b
    jj = w - nq_b + 1
    s = np.where(isq, w * q, jj * B).astype(np.int64)
    n = np.where(isq, q, B).astype(np.int64)
    pidx = np.where(isq, 0, jj)
    acc_b = accs[aid]
    lo = G.start[acc_b] + s
    hi = lo + n
    c0 = np.where(G.ok, G.c, 0.0)
    Cn = np.r_[0, np.cumsum(G.ok.astype(np.int64))]
    Cs = np.r_[0.0, np.cumsum(c0)]
    Cq = np.r_[0.0, np.cumsum(c0 ** 2)]
    cnt = (Cn[hi] - Cn[lo]).astype(np.float64)
    sm = Cs[hi] - Cs[lo]
    sq = Cq[hi] - Cq[lo]
    good = cnt >= need * n
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = sm / cnt
        ss = sq - sm ** 2 / cnt
    acc_k = aid[good]
    ptr = np.r_[0, np.cumsum(np.bincount(acc_k, minlength=len(accs)))].astype(np.int64)
    return dict(acc=acc_b[good], s=s[good], n=n[good].astype(np.float64), pidx=np.minimum(pidx[good], JMU - 1).astype(np.int64), lo=lo[good].astype(np.int64), hi=hi[good].astype(np.int64),
                cnt=cnt[good], xbar=xbar[good], ss=ss[good], ptr=ptr, accs=accs, nb=int(good.sum()), q=q, B=B)


def s2_pooled(bk: dict) -> float:
    """块内合并的账号内方差（修正后成绩）。"""
    return float(bk["ss"].sum() / (bk["cnt"].sum() - len(bk["cnt"])))


def subset_blocks(bk: dict, acc_mask: np.ndarray) -> dict:
    """只留 acc_mask（对 bk['accs'] 的布尔，长度 = 账号数）为真的账号的块，重算 ptr。"""
    per = np.diff(bk["ptr"])
    keep_b = np.repeat(acc_mask, per)
    out = {}
    for k, v in bk.items():
        if k in ("ptr", "accs", "nb", "q", "B"):
            out[k] = v
        elif isinstance(v, np.ndarray) and len(v) == bk["nb"]:
            out[k] = v[keep_b]
        else:
            out[k] = v
    out["ptr"] = np.r_[0, np.cumsum(np.where(acc_mask, per, 0))].astype(np.int64)
    out["nb"] = int(keep_b.sum())
    return out


# ---------------------------------------------------------------------------------------------------------------
# numba：块的时间统计与协方差
# ---------------------------------------------------------------------------------------------------------------
@njit(cache=False)
def ou_block_stats(t, lo, hi, L):
    """每个块（半庄表的行区间 [lo, hi)）的 A、B、W、S、T（见模块说明）。t 在账号内不减。"""
    nb = lo.shape[0]
    A = np.zeros(nb)
    B = np.zeros(nb)
    W = np.zeros(nb)
    S = np.zeros(nb)
    T = np.zeros(nb)
    for b in range(nb):
        first = t[lo[b]]
        last = t[hi[b] - 1]
        S[b] = first
        T[b] = last
        a = 0.0
        bb = 0.0
        F = 0.0
        ws = 0.0
        prev = first
        cnt = 0
        for i in range(lo[b], hi[b]):
            ti = t[i]
            a += np.exp(-L * (last - ti))
            bb += np.exp(-L * (ti - first))
            if cnt > 0:
                F = np.exp(-L * (ti - prev)) * (F + 1.0)
                ws += F
            prev = ti
            cnt += 1
        A[b] = a
        B[b] = bb
        W[b] = cnt + 2.0 * ws
    return A, B, W, S, T


@njit(cache=False)
def dec_block_stats(t, lo, hi, L0):
    """每个块里 exp(−L0·t) 的平均。"""
    nb = lo.shape[0]
    D = np.zeros(nb)
    for b in range(nb):
        s = 0.0
        for i in range(lo[b], hi[b]):
            s += np.exp(-L0 * t[i])
        D[b] = s / (hi[b] - lo[b])
    return D


@njit(cache=False)
def fill_cov(Sg, b0, J, tau2, ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, nn):
    """块 b0 .. b0+J−1（同一个账号，按时间先后）的潜在水平块平均的协方差矩阵（不含噪声），写进 Sg 的左上 J×J。"""
    nou = ou_var.shape[0]
    ndec = dec_var.shape[0]
    for j in range(J):
        bj = b0 + j
        for k in range(j, J):
            bk = b0 + k
            v = tau2
            if k == j:
                for c in range(nou):
                    v += ou_var[c] * ou_W[c, bj] / (nn[bj] * nn[bj])
            else:
                for c in range(nou):
                    v += ou_var[c] * np.exp(-ou_L[c] * (ou_S[c, bk] - ou_T[c, bj])) * ou_A[c, bj] * ou_B[c, bk] / (nn[bj] * nn[bk])
            for e in range(ndec):
                v += dec_var[e] * dec_D[e, bj] * dec_D[e, bk]
            Sg[j, k] = v
            Sg[k, j] = v


@njit(cache=False)
def nll_core(ptr, pidx, nn, nz, xbar, tau2, f, s2, ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, jmu):
    """逐账号的 −2logL 各部分：Σ log|Σ_a|、Σ x'Σ_a⁻¹x、Σ Z'Σ_a⁻¹Z（jmu × jmu）、Σ Z'Σ_a⁻¹x（jmu）。协方差矩阵不正定时 ok = False。"""
    n_acc = ptr.shape[0] - 1
    maxJ = 0
    for a in range(n_acc):
        J = ptr[a + 1] - ptr[a]
        if J > maxJ:
            maxJ = J
    Sg = np.zeros((maxJ, maxJ))
    Lc = np.zeros((maxJ, maxJ))
    Li = np.zeros((maxJ, maxJ))
    y = np.zeros(maxJ)
    u = np.zeros(maxJ)
    Aa = np.zeros((jmu, jmu))
    ba = np.zeros(jmu)
    ld = 0.0
    qd = 0.0
    ok = True
    for a in range(n_acc):
        b0 = ptr[a]
        J = ptr[a + 1] - b0
        if J == 0:
            continue
        fill_cov(Sg, b0, J, tau2, ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, nn)
        for j in range(J):
            Sg[j, j] += s2 * (1.0 + f) / nz[b0 + j]
        for i in range(J):
            for j in range(i + 1):
                s = Sg[i, j]
                for k in range(j):
                    s -= Lc[i, k] * Lc[j, k]
                if i == j:
                    if s <= 1e-12:
                        ok = False
                        s = 1e-12
                    Lc[i, i] = np.sqrt(s)
                else:
                    Lc[i, j] = s / Lc[j, j]
        for i in range(J):
            s = xbar[b0 + i]
            for k in range(i):
                s -= Lc[i, k] * y[k]
            y[i] = s / Lc[i, i]
            ld += 2.0 * np.log(Lc[i, i])
            qd += y[i] * y[i]
        for j in range(J):
            Li[j, j] = 1.0 / Lc[j, j]
            for i in range(j + 1, J):
                s = 0.0
                for k in range(j, i):
                    s += Lc[i, k] * Li[k, j]
                Li[i, j] = -s / Lc[i, i]
        for j in range(J):
            s = 0.0
            for i in range(j, J):
                s += Li[i, j] * y[i]
            u[j] = s
            ba[pidx[b0 + j]] += s
            for k in range(j, J):
                p = 0.0
                for i in range(k, J):
                    p += Li[i, j] * Li[i, k]
                Aa[pidx[b0 + j], pidx[b0 + k]] += p
                if k != j:
                    Aa[pidx[b0 + k], pidx[b0 + j]] += p
    return ld, qd, Aa, ba, ok


# ---------------------------------------------------------------------------------------------------------------
# 形式
# ---------------------------------------------------------------------------------------------------------------
BOUNDS = dict(tau2=(0.05, 300.0), w=(0.01, 300.0), x=(0.01, 300.0), f=(0.0, 0.25),
              lu_g=(8.0, 3000.0), lu_d=(0.3, 8000.0), ld_g=(5.0, 1000.0), ld_d=(5.0, 8000.0))


class Form:
    """成绩模型的一种形式：OU 项的轴列表 ou（每项 'g' 或 'd'）、衰减项的轴列表 dec；参数名：tau2、w<i>、lu<i>（第 i 个 OU 项的方差与相关长度）、x<e>、ld<e>（第 e 个衰减项的方差与衰减长度）、f。
    free：要估的参数名（默认全部）；fixed：{名: 值} 固定的参数（自然单位）。"""

    def __init__(self, name: str, ou: tuple = (), dec: tuple = (), free: tuple | None = None, fixed: dict | None = None):
        self.name = name
        self.ou = tuple(ou)
        self.dec = tuple(dec)
        names = ["tau2"]
        for i in range(len(self.ou)):
            names += [f"w{i}", f"lu{i}"]
        for e in range(len(self.dec)):
            names += [f"x{e}", f"ld{e}"]
        names += ["f"]
        self.names = tuple(names)
        self.fixed = dict(fixed or {})
        self.free = tuple(n for n in (free if free is not None else names) if n not in self.fixed)

    def bound(self, nm: str) -> tuple[float, float]:
        if nm in ("tau2", "f"):
            return BOUNDS[nm]
        if nm.startswith("w"):
            return BOUNDS["w"]
        if nm.startswith("x"):
            return BOUNDS["x"]
        if nm.startswith("lu"):
            return BOUNDS["lu_" + self.ou[int(nm[2:])]]
        if nm.startswith("ld"):
            return BOUNDS["ld_" + self.dec[int(nm[2:])]]
        raise KeyError(nm)

    def pack(self, par: dict) -> np.ndarray:
        return np.array([par[n] if n == "f" else np.log(par[n]) for n in self.free])

    def unpack(self, z: np.ndarray, base: dict) -> dict:
        par = dict(base)
        par.update(self.fixed)
        for n, v in zip(self.free, z):
            par[n] = float(v) if n == "f" else float(np.exp(v))
        return par

    def pop_var(self, par: dict) -> float:
        """现在的水平的人群方差（不含衰减项）：τ² + Σ OU 方差。"""
        return float(par["tau2"] + sum(par[f"w{i}"] for i in range(len(self.ou))))

    def spec(self) -> dict:
        return dict(name=self.name, ou=list(self.ou), dec=list(self.dec), free=list(self.free), fixed=dict(self.fixed))

    @staticmethod
    def from_spec(d: dict) -> "Form":
        return Form(d["name"], tuple(d["ou"]), tuple(d["dec"]), tuple(d["free"]), d.get("fixed"))


def form_by_name(name: str) -> Form:
    """形式的名字：F0 = 只有持续部分 τ²；F1g / F1d = 再加一个 OU 漂移（半庄序号轴 / 日历轴）；Z0g / Z0d = 再加账号开头的偏离（衰减）而没有漂移；
    Z1<x><y> = OU 漂移在 x 轴、开头的偏离在 y 轴（x、y 取 g 或 d），可以加 w<ω²>l<ℓ> 固定漂移的方差与相关长度（例：Z1ggw12l40 就是 IND-1 玉之间第三版的成绩形式）；
    M<x><y>_<z> = 两个 OU 漂移（一个在 g 轴、一个在 d 轴，写作 Mgd）加开头的偏离在 z 轴。"""
    import re
    if name == "F0":
        return Form(name)
    m = re.fullmatch(r"F1([gd])", name)
    if m:
        return Form(name, ou=(m.group(1),))
    m = re.fullmatch(r"Z0([gd])", name)
    if m:
        return Form(name, dec=(m.group(1),))
    m = re.fullmatch(r"Z1([gd])([gd])(?:w([0-9.]+)l([0-9.]+))?", name)
    if m:
        fixed = {"w0": float(m.group(3)), "lu0": float(m.group(4))} if m.group(3) else None
        return Form(name, ou=(m.group(1),), dec=(m.group(2),), fixed=fixed)
    m = re.fullmatch(r"Mgd_([gd])", name)
    if m:
        return Form(name, ou=("g", "d"), dec=(m.group(1),))
    raise ValueError(name)


def default_par(form: Form, scale_days: float = 3.0) -> dict:
    """起点：IND-1 的量级（半庄序号轴上的长度），日历轴上的长度乘 scale_days（每个半庄大约多少天）。"""
    par = dict(tau2=8.0, f=0.01)
    for i, ax in enumerate(form.ou):
        par[f"w{i}"] = 12.0
        par[f"lu{i}"] = 40.0 * (scale_days if ax == "d" else 1.0)
    for e, ax in enumerate(form.dec):
        par[f"x{e}"] = 28.0
        par[f"ld{e}"] = 170.0 * (scale_days if ax == "d" else 1.0)
    return par


# ---------------------------------------------------------------------------------------------------------------
# 似然
# ---------------------------------------------------------------------------------------------------------------
class StatsCache:
    """块的时间统计按（轴，长度）缓存，同一个长度只算一次。"""

    def __init__(self, G: GamesD, bk: dict, maxsize: int = 24):
        self.bk = bk
        self.cache: dict = {}
        self.maxsize = maxsize
        self.t = {ax: np.ascontiguousarray(G.axis(ax)) for ax in ("g", "d")}

    def _put(self, key, val):
        if len(self.cache) >= self.maxsize:
            self.cache.pop(next(iter(self.cache)))
        self.cache[key] = val
        return val

    def ou(self, ax: str, length: float):
        key = ("ou", ax, round(float(length), 9))
        if key not in self.cache:
            self._put(key, ou_block_stats(self.t[ax], self.bk["lo"], self.bk["hi"], 1.0 / float(length)))
        return self.cache[key]

    def dec(self, ax: str, length: float):
        key = ("dec", ax, round(float(length), 9))
        if key not in self.cache:
            self._put(key, dec_block_stats(self.t[ax], self.bk["lo"], self.bk["hi"], 1.0 / float(length)))
        return self.cache[key]


def stat_arrays(sc: StatsCache, form: Form, par: dict):
    """按形式与参数取出（或算出）块统计量，打包成 numba 函数要的数组。"""
    nb = len(sc.bk["lo"])
    nou, nd = len(form.ou), len(form.dec)
    ou_A = np.zeros((nou, nb)); ou_B = np.zeros((nou, nb)); ou_W = np.zeros((nou, nb)); ou_S = np.zeros((nou, nb)); ou_T = np.zeros((nou, nb))
    for i, ax in enumerate(form.ou):
        A, B, W, S, T = sc.ou(ax, par[f"lu{i}"])
        ou_A[i], ou_B[i], ou_W[i], ou_S[i], ou_T[i] = A, B, W, S, T
    dec_D = np.zeros((nd, nb))
    for e, ax in enumerate(form.dec):
        dec_D[e] = sc.dec(ax, par[f"ld{e}"])
    ou_var = np.array([par[f"w{i}"] for i in range(nou)], dtype=np.float64)
    ou_L = np.array([1.0 / par[f"lu{i}"] for i in range(nou)], dtype=np.float64)
    dec_var = np.array([par[f"x{e}"] for e in range(nd)], dtype=np.float64)
    return ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D


class Lik:
    """一个账号集合（已经做成块表 bk）上、某个形式的 −2logL（与 IND-1 的 struct_fit.Lik.nll 同一个常数）。"""

    def __init__(self, G: GamesD, bk: dict, form: Form, s2: float):
        self.G, self.bk, self.form, self.s2 = G, bk, form, float(s2)
        self.sc = StatsCache(G, bk)
        self.n_acc = int((np.diff(bk["ptr"]) > 0).sum())
        self.ptr = np.ascontiguousarray(bk["ptr"].astype(np.int64))
        self.pidx = np.ascontiguousarray(bk["pidx"].astype(np.int64))
        self.nn = np.ascontiguousarray(bk["n"])
        self.cnt = np.ascontiguousarray(bk["cnt"])
        self.xbar = np.ascontiguousarray(bk["xbar"])

    def nll(self, par: dict, want_mu: bool = False):
        ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D = stat_arrays(self.sc, self.form, par)
        ld, qd, Aa, ba, ok = nll_core(self.ptr, self.pidx, self.nn, self.nn, self.xbar, float(par["tau2"]), float(par["f"]), self.s2,
                                      ou_var, ou_L, ou_A, ou_B, ou_W, ou_S, ou_T, dec_var, dec_D, JMU)
        if not ok:
            return (1e30, None) if want_mu else 1e30
        Aa = Aa + 1e-9 * np.eye(JMU)
        mu = np.linalg.solve(Aa, ba)
        val = float(ld + qd - ba @ mu)
        return (val, mu) if want_mu else val


def fit(G: GamesD, bk: dict, form: Form, s2: float, start: dict | None = None, nstart: int = 2, seed: int = 1, verbose: bool = False, maxiter: int = 200, want_se: bool = True) -> dict:
    """最大似然。返回 par（自然单位的 dict）、mu、nll、se（自由参数的标准误；对数尺度，f 为原尺度）、at_bound、n_acc。"""
    L = Lik(G, bk, form, s2)
    base = default_par(form)
    if start:
        base.update(start)
    base.update(form.fixed)
    names = form.free
    bnds = []
    for nm in names:
        lo, hi = form.bound(nm)
        bnds.append((lo, hi) if nm == "f" else (np.log(lo), np.log(hi)))

    def fun(z):
        return L.nll(form.unpack(z, base))

    z0 = np.clip(form.pack(base), [b[0] for b in bnds], [b[1] for b in bnds])
    rng = np.random.default_rng(seed)
    starts = [z0]
    for _ in range(max(nstart - 1, 0)):
        starts.append(np.clip(z0 + rng.normal(0, 0.5, len(z0)) * np.array([0.02 if nm == "f" else 1.0 for nm in names]), [b[0] for b in bnds], [b[1] for b in bnds]))
    if any(ax == "d" for ax in form.ou):          # 日历轴上的漂移可能是很短的（以天计）：加一个短相关长度的起点
        alt = dict(base)
        for i, ax in enumerate(form.ou):
            if ax == "d" and f"lu{i}" not in form.fixed:
                alt[f"lu{i}"] = 2.0
                alt[f"w{i}"] = 30.0
        starts.append(np.clip(form.pack(alt), [b[0] for b in bnds], [b[1] for b in bnds]))
    best = None
    for zs in starts:
        t0 = time.time()
        r = minimize(fun, zs, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-6, eps=1e-5))
        if verbose:
            print("  start", np.round(zs, 3), "->", round(r.fun, 3), "iter", r.nit, "用时", round(time.time() - t0), "秒", flush=True)
        if best is None or r.fun < best.fun:
            best = r
    par = form.unpack(best.x, base)
    val, mu = L.nll(par, want_mu=True)
    se = {}
    if want_se and len(names) > 0:
        try:
            h = 1e-3
            n = len(names)
            H = np.zeros((n, n))
            for i in range(n):
                for j in range(i, n):
                    def at(di, dj):
                        z = best.x.copy(); z[i] += di; z[j] += dj
                        return fun(z)
                    H[i, j] = H[j, i] = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4 * h * h)
            cov = 2.0 * np.linalg.inv(H)
            sd = np.sqrt(np.maximum(np.diag(cov), 0))
            se = {nm: float(sd[k]) for k, nm in enumerate(names)}
        except Exception:
            pass
    at_bound = [nm for k, nm in enumerate(names) if abs(best.x[k] - bnds[k][0]) < 1e-6 or abs(best.x[k] - bnds[k][1]) < 1e-6]
    return dict(par=par, mu=mu, nll=float(val), se=se, at_bound=at_bound, n_acc=L.n_acc, s2=float(s2), n_iter=int(best.nit))
