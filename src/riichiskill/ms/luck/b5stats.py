"""MS-5 的统计：分片合并、（对局，座位）单位上的修正项列、矩累计、系数拟合、方差比与刀切标准误、零均值检验。

约定（与 MS-4 的 stats.py 相同，只换了结果量与修正项的构成）
  * 一个“样本”是（对局，座位）。结果量 Y = 截断成绩（最后一个小局开局时的名次、点数）：
        玉之间规则 Y = 125/60/−5/−195[pre_rank] + ceil((pre_pts − 25000)/1000)；王座之间规则同式换权重；平均顺位 Y = pre_rank（只有名次部分）。
  * 一类修正项在对局里的合计 X_c[对局, 座位, 名次分量(4×4) + 素点分量(4)]（绝对座位）；投影到计分 w 上：名次部分 R_c = Σ_r w_r X_c[·, r]，素点部分 P_c = X_c 的素点分量。
    修正后的量 Z = Y − Σ_c (β_c R_c + γ_c P_c)。β = γ = 1（第 0 组与起家）、第 1 组取 0 是“事先定的做法”；估出的系数见 fit_*。
  * 方差比 = Var(Z)/Var(Y)，标准误：把范围内的对局按顺序分成 100 块的块刀切（每块留出一次，系数重估），与 MS-4 相同。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import b5common as C

NB = 100

# 矩累计的列：结果量（截断成绩 Y、真实终局成绩 Yf）、13 个拟合用的修正项列、对照用的修正项列
COLS = ["Y", "Yf", "start", "deal0_R", "deal0_P", "deal1_R", "deal1_P", "ind0_R", "ind0_P", "ind1_R", "ind1_P", "draw0_R", "draw0_P", "draw1_R", "draw1_P",
        "ak_draw0", "ak_draw1", "ak_ind", "ura", "wrong"]
CI = {c: i for i, c in enumerate(COLS)}
REG = COLS[2:15]                                   # 13 个拟合用的修正项列（起家为名次与素点合并的一列，其余各类名次、素点各一列）
D = len(COLS)


def tie_matrix(variant: str, has_pts: bool) -> tuple[np.ndarray, list[str]]:
    """拟合变体 → (13 × k 的捆绑矩阵 M, 参数名)：系数向量 = M @ θ。
    C：13 个系数全部自由（没有素点部分的计分只用名次列）；A：每类名次与素点共用一个系数（7 个）；B：每类名次部分一个系数，素点部分共用一个 γ。"""
    nreg = len(REG)
    names, cols = [], []
    def unit(i):
        v = np.zeros(nreg)
        v[i] = 1.0
        return v
    if not has_pts:
        cls = ["start", "deal0", "deal1", "ind0", "ind1", "draw0", "draw1"]
        for c in cls:
            names.append(c)
            cols.append(unit(REG.index("start" if c == "start" else c + "_R")))
        return np.stack(cols, axis=1), names
    if variant == "C":
        for r in REG:
            names.append(r)
            cols.append(unit(REG.index(r)))
    elif variant == "A":
        names.append("start")
        cols.append(unit(0))
        for c in ["deal0", "deal1", "ind0", "ind1", "draw0", "draw1"]:
            names.append(c)
            cols.append(unit(REG.index(c + "_R")) + unit(REG.index(c + "_P")))
    elif variant == "B":
        names.append("start")
        cols.append(unit(0))
        for c in ["deal0", "deal1", "ind0", "ind1", "draw0", "draw1"]:
            names.append(c + "_R")
            cols.append(unit(REG.index(c + "_R")))
        names.append("P_all")
        cols.append(sum(unit(REG.index(c + "_P")) for c in ["deal0", "deal1", "ind0", "ind1", "draw0", "draw1"]))
    else:
        raise ValueError(variant)
    return np.stack(cols, axis=1), names


def naive_coef(has_pts: bool, with_g1: bool = False) -> np.ndarray:
    """“事先定的做法”：起家、第 0 组的三类系数 1，第 1 组 0（with_g1 时第 1 组也取 1）。返回 13 个修正项列上的系数。"""
    u = np.zeros(len(REG))
    for i, r in enumerate(REG):
        if r == "start":
            u[i] = 1.0
        elif r.endswith("_P") and not has_pts:
            u[i] = 0.0
        else:
            grp1 = r.startswith(("deal1", "ind1", "draw1"))
            u[i] = 1.0 if (with_g1 or not grp1) else 0.0
    return u


class MomAcc:
    """分块矩累计：n (NB,)、S1 (NB,D)、S2 (NB,D,D)。"""

    def __init__(self):
        self.n = np.zeros(NB)
        self.S1 = np.zeros((NB, D))
        self.S2 = np.zeros((NB, D, D))

    def add(self, Z: np.ndarray, blk: np.ndarray):
        """Z (m,4,D)（或 (m,D)）；blk (m,) 每个对局的块号。"""
        Z = np.asarray(Z, np.float64)
        if Z.ndim == 2:
            Z = Z[:, None, :]
        m, k, d = Z.shape
        for b in np.unique(blk):
            sel = blk == b
            Zb = Z[sel].reshape(-1, d)
            self.n[b] += Zb.shape[0]
            self.S1[b] += Zb.sum(0)
            self.S2[b] += Zb.T @ Zb

    def merge(self, o: "MomAcc"):
        self.n += o.n
        self.S1 += o.S1
        self.S2 += o.S2

    def tot(self, drop: int | None = None):
        if drop is None:
            return self.n.sum(), self.S1.sum(0), self.S2.sum(0)
        return self.n.sum() - self.n[drop], self.S1.sum(0) - self.S1[drop], self.S2.sum(0) - self.S2[drop]


def _cov(n, S1, S2):
    mu = S1 / n
    return S2 / n - np.outer(mu, mu)


def fit_theta(cov: np.ndarray, ycol: str, M: np.ndarray) -> np.ndarray:
    """θ：回归 Y ~ Σ θ_j (M 的第 j 列所捆绑的修正项列)。最小化 Var(Y − Xβ)，β = Mθ。"""
    idx = [CI[r] for r in REG]
    Sxx = cov[np.ix_(idx, idx)]
    Sxy = cov[idx, CI[ycol]]
    A = M.T @ Sxx @ M
    b = M.T @ Sxy
    return np.linalg.solve(A + 1e-12 * np.eye(A.shape[0]), b)


def var_corrected(cov: np.ndarray, ycol: str, beta: np.ndarray, extra: dict | None = None) -> float:
    """Var(Y − Σ β_j X_j − Σ extra[col] · col)；beta 在 REG 列上，extra：{列名: 系数}（对照用的列）。"""
    u = np.zeros(D)
    u[CI[ycol]] = 1.0
    for r, b in zip(REG, beta):
        u[CI[r]] -= b
    for c, b in (extra or {}).items():
        u[CI[c]] -= b
    return float(u @ cov @ u)


def ratio_jk(mom: MomAcc, ycol: str, coef_fn) -> tuple[float, float, np.ndarray]:
    """方差比与块刀切标准误。coef_fn(cov) → (beta (13,), extra dict)：系数可以由 cov 估出（刀切时每块留出一次、重估）。返回 (全体比值, 标准误, 全体系数向量)。"""
    n, S1, S2 = mom.tot()
    cov = _cov(n, S1, S2)
    beta, extra = coef_fn(cov)
    full = var_corrected(cov, ycol, beta, extra) / cov[CI[ycol], CI[ycol]]
    r = []
    for i in range(NB):
        ni, s1, s2 = mom.tot(i)
        ci = _cov(ni, s1, s2)
        bi, ei = coef_fn(ci)
        r.append(var_corrected(ci, ycol, bi, ei) / ci[CI[ycol], CI[ycol]])
    r = np.array(r)
    return float(full), float(np.sqrt((NB - 1) / NB * ((r - r.mean()) ** 2).sum())), beta


def fixed_coef(beta, extra=None):
    return lambda cov: (np.asarray(beta, float), extra or {})


def ratio_u(mom: MomAcc, ycol: str, a: dict) -> tuple[float, float]:
    """Var(Y − Σ a[列]·列)/Var(Y) 与块刀切标准误（系数固定）。a：{列名: 系数}，列可以是 REG 或对照列。"""
    u = np.zeros(D)
    u[CI[ycol]] = 1.0
    for c, b in a.items():
        u[CI[c]] -= b
    def r(drop=None):
        n, S1, S2 = mom.tot(drop)
        cov = _cov(n, S1, S2)
        return float(u @ cov @ u) / float(cov[CI[ycol], CI[ycol]])
    full = r()
    rs = np.array([r(i) for i in range(NB)])
    return full, float(np.sqrt((NB - 1) / NB * ((rs - rs.mean()) ** 2).sum()))


def coef_dict(beta: np.ndarray) -> dict:
    return {r: float(b) for r, b in zip(REG, beta)}


def fitted_coef(ycol: str, M: np.ndarray):
    return lambda cov: (M @ fit_theta(cov, ycol, M), {})


def theta_jk(mom: MomAcc, ycol: str, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """θ 的估计与块刀切标准误。"""
    n, S1, S2 = mom.tot()
    th = fit_theta(_cov(n, S1, S2), ycol, M)
    ths = []
    for i in range(NB):
        ni, s1, s2 = mom.tot(i)
        ths.append(fit_theta(_cov(ni, s1, s2), ycol, M))
    ths = np.array(ths)
    return th, np.sqrt((NB - 1) / NB * ((ths - ths.mean(0)) ** 2).sum(0))


def block_ids(ng: int, offset: int = 0, total: int | None = None) -> np.ndarray:
    total = total or ng
    return ((np.arange(ng) + offset) * NB // total).astype(np.int64)


def jk_mean(x: np.ndarray, blk: np.ndarray) -> tuple[float, float, float]:
    """x (m,k)（k 个座位或 1 列）、blk (m,)：（对局，座位）样本的均值、块刀切标准误、z。"""
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    k = x.shape[1]
    n = np.bincount(blk, minlength=NB).astype(np.float64) * k
    s = np.bincount(blk, weights=x.sum(1), minlength=NB)
    mean = s.sum() / n.sum()
    loo = (s.sum() - s) / (n.sum() - n)
    se = float(np.sqrt((NB - 1) / NB * ((loo - loo.mean()) ** 2).sum()))
    return float(mean), se, float(mean / se) if se > 0 else float("nan")


def jk_var_ratio(num: np.ndarray, den: np.ndarray, blk: np.ndarray) -> tuple[float, float]:
    """Var(num)/Var(den)，（对局，座位）样本，块刀切。"""
    out = []
    parts = []
    for x in (num, den):
        x = np.asarray(x, np.float64)
        k = x.shape[1]
        n = np.bincount(blk, minlength=NB).astype(np.float64) * k
        s1 = np.bincount(blk, weights=x.sum(1), minlength=NB)
        s2 = np.bincount(blk, weights=(x * x).sum(1), minlength=NB)
        parts.append((n, s1, s2))
    def var(p, drop=None):
        n, s1, s2 = (a.sum() - (a[drop] if drop is not None else 0.0) for a in p)
        return s2 / n - (s1 / n) ** 2
    full = var(parts[0]) / var(parts[1])
    r = np.array([var(parts[0], i) / var(parts[1], i) for i in range(NB)])
    return float(full), float(np.sqrt((NB - 1) / NB * ((r - r.mean()) ** 2).sum()))


# ---------------------------------------------------------------------------------------------------------------
# 分片的读取与合并
# ---------------------------------------------------------------------------------------------------------------
def shard_files(tag: str, name: str, folds=(0, 1)) -> list[Path]:
    d = C.RUN / "apply"
    out = []
    for F in folds:
        fs = [p for p in d.glob(f"{tag}_{name}_f{F}_s*.npz") if ".tmp" not in p.name]          # 正在写的临时文件不算
        out += sorted(fs, key=lambda p: int(p.stem.rsplit("_s", 1)[1]))
    return out


def load_shards(tag: str, name: str, folds=(0, 1), keys=None) -> dict | None:
    """合并一个（标签，名字）的全部分片：对局序号升序；cells / adj 求和；stats 为各分片的列表。没有分片返回 None。"""
    files = shard_files(tag, name, folds)
    if not files:
        return None
    parts: dict[str, list] = {}
    stats = []
    adj = np.zeros(3)
    for f in files:
        z = np.load(f, allow_pickle=False)
        stats.append(json.loads(str(z["stats"])))
        adj = adj + z["adj"]
        for k in z.files:
            if k in ("stats", "adj"):
                continue
            if keys is not None and k not in keys and not k.startswith(("cell_", "sim_cell_")):
                continue
            parts.setdefault(k, []).append(z[k])
    out = {"stats": stats, "adj": adj}
    for k, v in parts.items():
        out[k] = np.sum(v, axis=0) if k.startswith(("cell_", "sim_cell_")) else np.concatenate(v, axis=0)
    order = np.argsort(out["games"], kind="stable")
    for k in list(out):
        if k not in ("stats", "adj") and not k.startswith(("cell_", "sim_cell_")):
            out[k] = out[k][order]
    return out


def score_Y(pre_rank: np.ndarray, pre_pts: np.ndarray, w: np.ndarray, has_pts: bool) -> np.ndarray:
    """截断成绩 (ng,4)。pre_rank 1..4，pre_pts 点数。"""
    r = w[pre_rank.astype(np.int64) - 1]
    if not has_pts:
        return r
    return r + np.ceil((pre_pts.astype(np.float64) - 25000.0) / 1000.0 - 1e-9)


def score_final(rank0: np.ndarray, final_pts: np.ndarray, w: np.ndarray, has_pts: bool) -> np.ndarray:
    """真实终局成绩 (ng,4)；rank0 为 0..3。"""
    r = w[rank0.astype(np.int64)]
    if not has_pts:
        return r
    return r + np.ceil((final_pts.astype(np.float64) - 25000.0) / 1000.0 - 1e-9)


def class_sums(acc: np.ndarray) -> np.ndarray:
    """A 通道的全槽数组 (ng,24,20) → 六个节点类（deal0, deal1, ind0, ind1, draw0, draw1；开杠之前，两个“最后小局”维度相加）(ng,6,20)。
    B 通道保存的数组 (ng,3,2,20)（类别 × 组，开杠之前）→ (ng,6,20)。"""
    if acc.ndim == 4:
        return acc.reshape(acc.shape[0], 6, C.NVAL).astype(np.float64)
    out = np.zeros((acc.shape[0], 6, C.NVAL))
    for ci, name in enumerate(C.CLASSES[1:]):
        out[:, ci] = acc[:, C.class_slots(ci + 1)].sum(1)
    return out


def project(x20: np.ndarray, w: np.ndarray, has_pts: bool) -> tuple[np.ndarray, np.ndarray]:
    """(…,20) → 名次部分 R (…,4) = Σ_r w_r X[座位, r]，素点部分 P (…,4)（没有素点的计分取 0）。"""
    R = x20[..., :16].reshape(*x20.shape[:-1], 4, 4) @ w
    P = x20[..., 16:] if has_pts else np.zeros_like(R)
    return R, P


def start_const_path():
    return C.run_dir("work") / "start_const.npz"
