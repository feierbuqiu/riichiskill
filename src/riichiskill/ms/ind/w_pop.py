"""IND-3 第一步：人群表（不靠结构模型）。

一个“家族”= 一个房间（玉之间再加抽样比例 p 的一个取值）的一套记录长度档 N_j 与窗口类型（整段；最近 w 个）：
  每格（N, w）= 打满 N 个半庄的账号，取其前 N 个半庄里最后 w 个半庄（整段：w = N）的修正后平均 x̄；
    μ = x̄ 的人群均值；V = 窗口内按打牌日单双分两半、两半平均在账号之间的协方差（同一天的半庄在同一半里），并排给按序号单双分的值 V_par；
    s² = 窗口内修正后得分的账号内样本方差的人群均值（并排给原始得分的）；比值 = 两半之差的方差 ÷ 公式 s²(1/n₁ + 1/n₂)。
  窗口短于记录时再给：前一段（紧挨着窗口之前、同样长）和更早的全部（窗口之前的全部半庄）的均值 μ_P、μ_E，各自的 V_P、V_E，
    与窗口之间的协方差 C_LP、C_LE（两段不重叠，协方差里没有噪声）。
  逐格估计的标准误与区间由账号重抽样（泊松权重 B 次）给出。
  总控 14:35 的要求：V 逐格估不稳，所以人群表里的 V（和 μ 等）沿记录长度（取对数）平滑（w_smooth），逐格值与平滑值并排保存；
  两折交叉（评价某个账号时用另一折估的数）：每一折各自的逐格估计与各自的平滑拟合。
家族存成一个 dict（JSON），读出来用 Pop 类取值。全部 numpy；个别账号的数只在内存里；每格不少于 MIN_ACC 个账号，不足的格不给。
"""
from __future__ import annotations

import numpy as np

from . import w_paths as WP
from . import w_smooth as SM
from .w_rec import Rec

MIN_ACC = 20
NOM_N_JADE = [200, 300, 500, 1000, 1500, 2000, 3000, 5000]      # 玉之间完整记录的名义档（完整半庄数）
NOM_N_THRONE = [200, 500, 1000, 1500, 2000, 3000]
NOM_W = [1000, 500, 200]                                           # 名义窗口（完整半庄数）；None = 整段
# 平滑的统计量及其连接：指数连接（取值恒正）用于方差与协方差，恒等连接用于均值
SMOOTH = (("V_day", "exp"), ("mu", "lin"), ("V_par", "exp"), ("V_P", "exp"), ("mu_P", "lin"), ("C_LP", "exp"), ("V_D", "exp"), ("dmu_LP", "lin"),
          ("V_E", "exp"), ("mu_E", "lin"), ("C_LE", "exp"))
KIND = dict(SMOOTH)
BOOT_STATS = ("V_day", "mu")                                       # 存重抽样拟合系数的统计量（取任意记录长度处的区间用）
N_MIX = 60                                                          # 全房间账号混合分布的组数


def _round(v: float) -> int:
    return int(np.floor(v + 0.5))


def spec(room: str, pset: str = "main") -> dict:
    """一个家族的档与窗口（数据里的半庄数）。玉之间：完整半庄数 × p 取整 = 抽样半庄数。"""
    if room == "throne":
        p = None
        nom = NOM_N_THRONE
        bins = list(nom)
        wd = {w: w for w in NOM_W}
    else:
        p = WP.P_SETS[pset]
        nom = NOM_N_JADE
        bins = [_round(p * n) for n in nom]
        wd = {w: _round(p * w) for w in NOM_W}
    return dict(room=room, pset=pset if room == "jade" else "", p=p, nominal_N=list(nom), bins=bins, w_nominal=list(NOM_W),
                w_data={str(k): v for k, v in wd.items()})


def label_of(w_nom) -> str:
    return "whole" if w_nom is None else f"w{int(w_nom)}"


def cells_of(sp: dict) -> tuple[list, dict]:
    """返回 (格的列表, 各窗口类型的格序列)。格 = (N, w)，N、w 都是数据里的半庄数。"""
    cells, series = [], {}
    for wn in [None] + list(sp["w_nominal"]):
        lab = label_of(wn)
        lst = []
        for N in sp["bins"]:
            w = N if wn is None else sp["w_data"][str(wn)]
            if w > N:
                continue
            if (N, w) not in cells:
                cells.append((N, w))
            lst.append((N, w))
        series[lab] = lst
    return cells, series


# -------------------------------------------------------------------------------------------------------
# 逐格统计（带权重矩阵：第 0 列全部账号、第 1、2 列两个折、其后是账号重抽样）
# -------------------------------------------------------------------------------------------------------
def weight_matrix(rec: Rec, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Wm = np.empty((rec.n_acc, 3 + B))
    Wm[:, 0] = 1.0
    Wm[:, 1] = (rec.fold == 0)
    Wm[:, 2] = (rec.fold == 1)
    Wm[:, 3:] = rng.poisson(1.0, size=(rec.n_acc, B))
    return Wm


def wcov(a, b, mask, Wm):
    """加权样本协方差（权重 = Wm 的各列；mask = 0/1 取哪些账号）；a、b 在 mask 之外为 0。"""
    sw = mask @ Wm
    Sa, Sb, Sab = a @ Wm, b @ Wm, (a * b) @ Wm
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Sab - Sa * Sb / sw) / (sw - 1.0)


def wmean(a, mask, Wm):
    sw = mask @ Wm
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a @ Wm) / sw


def _full(n_acc, ids, v, fill=0.0):
    out = np.full(n_acc, fill)
    out[ids] = v
    return out


def _vseg(rec: Rec, ids, sg, Wm, kind: str = "day"):
    """区间汇总 sg 的两半协方差（kind = 'day' 按打牌日分半；'par' 按序号分半），每半至少一个半庄。"""
    n = rec.n_acc
    if kind == "day":
        mk = (sg["nA"] >= 1) & (sg["nB"] >= 1)
        a, b = sg["xA"], sg["xB"]
    else:
        mk = (sg["nE"] >= 1) & (sg["nO"] >= 1)
        a, b = sg["xE"], sg["xO"]
    mkf = _full(n, ids, mk.astype(float))
    return wcov(_full(n, ids, np.where(mk, a, 0.0)), _full(n, ids, np.where(mk, b, 0.0)), mkf, Wm), int(mk.sum())


def cell_stats(rec: Rec, N: int, w: int, Wm: np.ndarray) -> dict | None:
    """一格（打满 N 个半庄的账号，取前 N 个里最后 w 个）的逐格统计：每个统计量是长度 K 的数组（第 0 列全部账号、第 1、2 列折 0、折 1、其后重抽样）。账号不足 MIN_ACC 返回 None。"""
    ids = rec.ids_ge(N)
    if len(ids) < MIN_ACC:
        return None
    n = rec.n_acc
    sg = rec.seg(ids, N - w, N)
    one = _full(n, ids, 1.0)
    out = dict(N=int(N), w=int(w), n_acc=int(len(ids)))
    xs = _full(n, ids, sg["x"])
    out["mu"] = wmean(xs, one, Wm)
    out["mu_raw"] = wmean(_full(n, ids, sg["xr"]), one, Wm)
    out["V_day"], out["n_day"] = _vseg(rec, ids, sg, Wm, "day")
    out["V_par"], _ = _vseg(rec, ids, sg, Wm, "par")
    if w >= 2:
        for tag, (na, nb, xa, xb) in (("day", ("nA", "nB", "xA", "xB")), ("par", ("nE", "nO", "xE", "xO"))):
            m2 = (sg[na] >= 2) & (sg[nb] >= 2)
            m2f = _full(n, ids, m2.astype(float))
            D2 = np.where(m2, (sg[xa] - sg[xb]) ** 2, 0.0)
            pr = np.where(m2, sg["s2"] * (1.0 / np.maximum(sg[na], 1) + 1.0 / np.maximum(sg[nb], 1)), 0.0)
            out["ratio_" + tag] = wmean(_full(n, ids, D2), m2f, Wm) / wmean(_full(n, ids, pr), m2f, Wm)
        out["s2"] = wmean(_full(n, ids, np.nan_to_num(sg["s2"])), one, Wm)
        out["s2_raw"] = wmean(_full(n, ids, np.nan_to_num(sg["s2r"])), one, Wm)
    if w < N:
        if N >= 2 * w:                                   # 紧挨着窗口之前、同样长的一段
            sp = rec.seg(ids, N - 2 * w, N - w)
            out["mu_P"] = wmean(_full(n, ids, sp["x"]), one, Wm)
            out["V_P"], _ = _vseg(rec, ids, sp, Wm, "day")
            out["C_LP"] = wcov(xs, _full(n, ids, sp["x"]), one, Wm)
            with np.errstate(invalid="ignore", divide="ignore"):
                out["corr_LP"] = out["C_LP"] / np.sqrt(out["V_day"] * out["V_P"])
            out["V_D"] = out["V_day"] + out["V_P"] - 2.0 * out["C_LP"]       # 最近一段与前一段的水平之差的方差
            out["dmu_LP"] = out["mu"] - out["mu_P"]
        if N - w >= 20:                                  # 窗口之前的全部
            se_ = rec.seg(ids, 0, N - w)
            out["mu_E"] = wmean(_full(n, ids, se_["x"]), one, Wm)
            out["V_E"], _ = _vseg(rec, ids, se_, Wm, "day")
            out["C_LE"] = wcov(xs, _full(n, ids, se_["x"]), one, Wm)
            with np.errstate(invalid="ignore", divide="ignore"):
                out["corr_LE"] = out["C_LE"] / np.sqrt(out["V_day"] * out["V_E"])
            out["dmu_LE"] = out["mu"] - out["mu_E"]
    return out


def _stat_dict(arr: np.ndarray) -> dict:
    bt = arr[3:]
    bt = bt[np.isfinite(bt)]
    if len(bt) < 10:
        return dict(all=float(arr[0]), f0=float(arr[1]), f1=float(arr[2]), se=float("nan"), lo=float("nan"), hi=float("nan"))
    return dict(all=float(arr[0]), f0=float(arr[1]), f1=float(arr[2]), se=float(bt.std(ddof=1)),
                lo=float(np.quantile(bt, 0.025)), hi=float(np.quantile(bt, 0.975)))


def build_family(rec: Rec, sp: dict, Wm: np.ndarray, log=print) -> dict:
    """一个家族：逐格统计 + 平滑拟合（每个窗口类型、每个统计量、每个折键）+ 重抽样拟合系数 + 全房间账号的混合分布。返回可存成 JSON 的 dict。"""
    B = Wm.shape[1] - 3
    cell_keys, series = cells_of(sp)
    cs = {}
    for key in cell_keys:
        st = cell_stats(rec, key[0], key[1], Wm)
        if st is not None:
            cs[key] = st
    ser = {lab: [k for k in lst if k in cs] for lab, lst in series.items()}
    ser = {lab: lst for lab, lst in ser.items() if len(lst) >= 1}
    cells = []
    for key in sorted(cs):
        st = cs[key]
        d = dict(N=st["N"], w=st["w"], n_acc=st["n_acc"], n_day=st["n_day"])
        for k, v in st.items():
            if isinstance(v, np.ndarray):
                d[k] = _stat_dict(v)
        cells.append(d)
    fits, boot = {}, {}
    for lab, lst in ser.items():
        fits[lab], boot[lab] = {}, {}
        for stat, kind in SMOOTH:
            ks = [k for k in lst if stat in cs[k]]
            if len(ks) < 3:
                continue
            x = np.log([k[0] for k in ks])
            M = np.array([cs[k][stat] for k in ks])                  # (J, K)
            se = np.maximum(M[:, 3:].std(1, ddof=1), 1e-6)
            md = 1 if (kind == "exp" and lab != "whole") else 2          # 窗口短于记录时，方差类的统计量最多取对数线性（逐格噪声大，二次会过拟合）
            if stat == "V_D" and lab != "whole":
                md = 0                                                  # 两段水平之差的方差：信号弱，各档合并成一个常数
            sm_all = SM.smooth_series(x, M[:, 0], se, kind, max_deg=md)
            f = {"all": sm_all}
            for fo in (0, 1):
                f[str(fo)] = SM.smooth_series(x, M[:, 1 + fo], se * np.sqrt(2.0), kind, deg=sm_all["deg"])
            fits[lab][stat] = {fk: dict(deg=s["deg"], coef=s["coef"], x0=s["x0"], fitted=[float(z) for z in s["fitted"]]) for fk, s in f.items()}
            bf, bc = [], []
            for r in range(3, M.shape[1]):
                s = SM.smooth_series(x, M[:, r], se, kind, deg=sm_all["deg"])
                bf.append(s["fitted"])
                bc.append(s["coef"])
            bf = np.array(bf)
            fits[lab][stat]["ci_lo"] = [float(z) for z in np.quantile(bf, 0.025, axis=0)]
            fits[lab][stat]["ci_hi"] = [float(z) for z in np.quantile(bf, 0.975, axis=0)]
            fits[lab][stat]["bins"] = [int(k[0]) for k in ks]
            fits[lab][stat]["cv"] = {str(d_): float(v) for d_, v in (sm_all["cv"] or {}).items()}
            if stat in BOOT_STATS:
                boot[lab][stat] = [[float(z) for z in c] for c in bc]
    d = dict(spec=sp, B=int(B), n_acc_room=int(rec.n_acc), cells=cells, series={lab: [[int(a), int(b)] for a, b in lst] for lab, lst in ser.items()},
             fits=fits, boot=boot)
    d["mix"] = _mixtures(rec, d)
    return d


class Pop:
    """读一个家族 dict：按记录长度取平滑后的 μ、V 等。"""

    def __init__(self, d: dict):
        self.d = d
        self.series = {lab: [tuple(k) for k in lst] for lab, lst in d["series"].items()}
        self.cells = {(c["N"], c["w"]): c for c in d["cells"]}

    def labels(self) -> list:
        return list(self.series)

    def range(self, lab: str) -> tuple[int, int]:
        xs = [k[0] for k in self.series[lab]]
        return min(xs), max(xs)

    def has(self, lab: str, stat: str) -> bool:
        return lab in self.d["fits"] and stat in self.d["fits"][lab]

    def _clamp_log(self, lab: str, N) -> np.ndarray:
        lo, hi = self.range(lab)
        return np.clip(np.log(np.asarray(N, float)), np.log(lo), np.log(hi))

    def lookup(self, lab: str, N, stat: str = "V_day", fold="all"):
        """平滑后的统计量在记录长度 N 处的取值（N 在档的范围之外取端点的值，不外推）。fold = 'all'、0、1（用哪一折估的数）。"""
        f = self.d["fits"][lab][stat][str(fold)]
        z = SM.predict(f["coef"], np.atleast_1d(self._clamp_log(lab, N)) - f["x0"], KIND[stat])
        return float(z[0]) if np.ndim(N) == 0 else z

    def lookup_boot(self, lab: str, N, stat: str = "V_day") -> np.ndarray:
        """全部重抽样拟合在 N 处的取值（长度 B）；区间取分位数。"""
        f = self.d["fits"][lab][stat]["all"]
        x = float(self._clamp_log(lab, N)) - f["x0"]
        return np.array([SM.predict(c, x, KIND[stat])[0] for c in self.d["boot"][lab][stat]])

    def lookup_ci(self, lab: str, N, stat: str = "V_day", q=(0.025, 0.975)):
        b = self.lookup_boot(lab, N, stat)
        return float(np.quantile(b, q[0])), float(np.quantile(b, q[1]))

    def raw(self, lab: str, N: int, stat: str, key: str = "all"):
        w = [k for k in self.series[lab] if k[0] == N]
        c = self.cells[w[0]]
        return c[stat][key] if stat in c else float("nan")

    def s2_at(self, lab: str, N, fold="all", raw: bool = False) -> float:
        """窗口内账号内方差的人群均值（各档逐格值沿记录长度线性插值，取对数；范围之外取端点）。"""
        ks = [k for k in self.series[lab] if "s2" in self.cells[k]]
        if not ks:
            return float("nan")
        key = {"all": "all", "0": "f0", "1": "f1", 0: "f0", 1: "f1"}[fold]
        st = "s2_raw" if raw else "s2"
        xs = np.log([k[0] for k in ks])
        ys = np.array([self.cells[k][st][key] for k in ks])
        return float(np.interp(np.log(N), xs, ys))

    def mix_cdf(self, lab: str, x, fold="all") -> np.ndarray:
        """全房间（该窗口类型下被评价的全部账号）里，窗口水平低于 x 的账号比例：各组正态混合。"""
        from scipy.stats import norm
        m = self.d["mix"][lab][str(fold)]
        w, mu, V = np.array(m["w"]), np.array(m["mu"]), np.array(m["V"])
        x = np.atleast_1d(np.asarray(x, float))
        return (w[None, :] * norm.cdf((x[:, None] - mu[None, :]) / np.sqrt(V)[None, :])).sum(1)

    def mix_moments(self, lab: str, fold="all") -> tuple[float, float]:
        m = self.d["mix"][lab][str(fold)]
        w, mu, V = np.array(m["w"]), np.array(m["mu"]), np.array(m["V"])
        mean = float((w * mu).sum())
        var = float((w * (V + mu ** 2)).sum() - mean ** 2)
        return mean, var


def _mixtures(rec: Rec, d: dict) -> dict:
    """全房间账号的窗口水平分布（正态混合）：对每个窗口类型，把可评价的账号（记录不短于该类型的最短档）按记录长度分成约 N_MIX 组（每组人数相同，至少 MIN_ACC），
    每组的 μ、V = 组内各账号在其记录长度处的平滑取值的平均。"""
    pop = Pop(d)
    out = {}
    for lab in pop.labels():
        if not (pop.has(lab, "V_day") and pop.has(lab, "mu")):
            continue
        lo, hi = pop.range(lab)
        G = np.sort(rec.G[rec.G >= lo])
        if len(G) < MIN_ACC:
            continue
        K = max(1, min(N_MIX, len(G) // MIN_ACC))
        groups = np.array_split(G, K)
        out[lab] = {}
        for fk in ("all", "0", "1"):
            mus = np.array([np.mean(pop.lookup(lab, g.astype(float), "mu", fk)) for g in groups])
            Vs = np.array([np.mean(pop.lookup(lab, g.astype(float), "V_day", fk)) for g in groups])
            ws = np.array([len(g) for g in groups], float)
            out[lab][fk] = dict(w=[float(z) for z in ws / ws.sum()], mu=[float(z) for z in mus], V=[float(z) for z in Vs])
    return out


def cell_rows(d: dict) -> list[dict]:
    """家族的逐格表（一格一行）：逐格值、区间，与平滑值、区间并排。"""
    pop = Pop(d)
    sp = d["spec"]
    p = sp["p"]
    rows = []
    for lab, lst in pop.series.items():
        for (N, w) in lst:
            c = pop.cells[(N, w)]
            r = dict(room=sp["room"], pset=sp["pset"], window=lab, N_data=N, w_data=w, n_acc=c["n_acc"])
            if p:
                r["N_complete_main"] = round(N / p)
                r["N_complete_range"] = f"{round(N / WP.P_SETS['high'])}-{round(N / WP.P_SETS['low'])}"
            for st in ("mu", "mu_raw", "V_day", "V_par", "ratio_day", "ratio_par", "s2", "s2_raw", "mu_P", "V_P", "C_LP", "corr_LP", "V_D", "dmu_LP",
                       "mu_E", "V_E", "C_LE", "corr_LE", "dmu_LE"):
                if st in c:
                    r[st] = c[st]["all"]
                    r[st + "_lo"] = c[st]["lo"]
                    r[st + "_hi"] = c[st]["hi"]
                    if st in ("mu", "V_day"):
                        r[st + "_f0"] = c[st]["f0"]
                        r[st + "_f1"] = c[st]["f1"]
            for st in ("V_day", "mu", "V_par", "V_P", "C_LP", "V_E", "C_LE", "mu_P", "mu_E"):
                if pop.has(lab, st):
                    f = d["fits"][lab][st]
                    if N in f["bins"]:
                        j = f["bins"].index(N)
                        r[st + "_smooth"] = f["all"]["fitted"][j]
                        r[st + "_smooth_lo"] = f["ci_lo"][j]
                        r[st + "_smooth_hi"] = f["ci_hi"][j]
                        if st == "V_day":
                            r["smooth_deg"] = f["all"]["deg"]
            rows.append(r)
    return rows
