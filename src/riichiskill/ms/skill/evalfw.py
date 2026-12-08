"""DEC-2 第一步：新的评价办法（今后各级决策层都用它）。纯 numpy，不依赖任何数据文件。

向前看的评价（主）
  账号范围：打满 N+1 个半庄以上的账号（不按“其后还有多少局”筛）；预测量只用前 N 个半庄；
  结果：其后每一个半庄的修正后得分；统计量：把预测量对其后每个半庄的修正后得分做回归，等价于按其后半庄数加权的账号级回归，
  可预测部分的方差 V = 加权协方差的平方 ÷ 预测量的加权方差（得分平方），及其平方根；区间用账号重抽样（同一组重抽样下标用于所有预测量，
  所以“相对修正后成绩记录的比值”是成对的）。
  多个特征合成一个预测量：加权岭回归、按账号的散列分 10 折交叉拟合，权重 = 其后半庄数，惩罚强度在训练折内按账号分 5 折选；
  拿交叉拟合的预测值算同一个统计量。

同期的评价（辅）
  至少 2N 个半庄的账号的前 2N 个半庄：位置为偶数（0 起数）的 N 个半庄算预测量、位置为奇数的 N 个半庄的修正后平均得分当结果，再反过来；
  报两个方向的平均：实测相关，以及除以结果一侧可靠度（用修正后得分在窗内估）的平方根之后的相关。受筛选影响，只作对照。
"""
from __future__ import annotations

import numpy as np

CLIP = 5.0
LAM_GRID = 10.0 ** np.linspace(-3, 3, 25)       # λ ÷ 训练账号数
FOLD_SALT = 20261204


# ---------------------------------------------------------------------------------------------------------------
# 折：账号编号的散列
# ---------------------------------------------------------------------------------------------------------------
def splitmix64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x).astype(np.uint64)
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def account_fold(ids: np.ndarray, nfold: int = 10, salt: int = FOLD_SALT) -> np.ndarray:
    """账号编号 → 折号（0..nfold−1），由编号的散列决定，与账号出现的次序、范围无关。"""
    h = splitmix64(np.asarray(ids).astype(np.uint64) + np.uint64(salt))
    return (h % np.uint64(nfold)).astype(np.int64)


# ---------------------------------------------------------------------------------------------------------------
# 加权协方差与向前看的统计量
# ---------------------------------------------------------------------------------------------------------------
def wcov(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    return float(((a - (a * w).sum()) * (b - (b * w).sum()) * w).sum())


def v_stat(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """可预测部分的方差 = wcov(p, y)² ÷ wcov(p, p)。"""
    v = wcov(p, p, w)
    if v <= 0:
        return 0.0
    c = wcov(p, y, w)
    return c * c / v


def v_null(y: np.ndarray, w: np.ndarray) -> float:
    """预测量与结果无关时，可预测部分的方差的期望：Σ（归一化权重² × 结果偏差²）。（协方差 = Σ ŵ (p − p̄)(y − ȳ)，p 与 y 无关时
    方差 ≈ var(p) × Σ ŵ² (y − ȳ)²，除以 var(p) 后得到 V 的期望。）打乱对照里的行应当落在这个数的一两倍之内。"""
    wn = w / w.sum()
    return float((wn ** 2 * (y - (y * wn).sum()) ** 2).sum())


def boot_index(n: int, B: int = 1000, seed: int = 20261204) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (B, n))


def v_boot(p: np.ndarray, y: np.ndarray, w: np.ndarray, S: np.ndarray) -> np.ndarray:
    """账号重抽样（S：(B, n) 下标）下的 V，形状 (B,)。"""
    P, Y, W = p[S], y[S], w[S]
    ws = W.sum(1, keepdims=True)
    mp = (P * W).sum(1, keepdims=True) / ws
    my = (Y * W).sum(1, keepdims=True) / ws
    cov = (W * (P - mp) * (Y - my)).sum(1) / ws[:, 0]
    var = (W * (P - mp) ** 2).sum(1) / ws[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(var > 0, cov * cov / var, 0.0)
    return out


def interval(x: np.ndarray, q=(2.5, 97.5)) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, q)
    return float(lo), float(hi)


# ---------------------------------------------------------------------------------------------------------------
# 加权岭回归（标准化、截尾 ±5、缺失填训练均值；惩罚强度在训练折内按账号分折选）
# ---------------------------------------------------------------------------------------------------------------
def fit_std(F: np.ndarray):
    with np.errstate(all="ignore"):
        mu = np.nanmean(F, axis=0)
        sd = np.nanstd(F, axis=0)
    mu = np.where(np.isnan(mu), 0.0, mu)
    sd = np.where((sd < 1e-12) | np.isnan(sd), 1.0, sd)
    return mu, sd


def apply_std(F: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Z = np.clip((F - mu) / sd, -CLIP, CLIP)
    return np.where(np.isnan(Z), 0.0, Z)


def ridge_path(Z: np.ndarray, y: np.ndarray, w: np.ndarray, pen: np.ndarray, lams: np.ndarray):
    """加权岭回归在一组 λ 上的解。目标 Σ w (y − b0 − z·β)² + λ Σ pen_j β_j²。返回 (β (L, d), b0 (L,))。"""
    wn = w / w.sum()
    zm = wn @ Z
    ym = float(wn @ y)
    ps = 1.0 / np.sqrt(pen)
    sw = np.sqrt(w)
    Zs = (Z - zm) * ps * sw[:, None]
    yc = (y - ym) * sw
    A = Zs.T @ Zs
    ev, V = np.linalg.eigh(A)
    ev = np.maximum(ev, 0.0)
    vb = V.T @ (Zs.T @ yc)
    beta_s = (vb[None, :] / (ev[None, :] + np.asarray(lams)[:, None])) @ V.T
    beta = beta_s * ps[None, :]
    b0 = ym - beta @ zm
    return beta, b0


def choose_lambda(Z, y, w, pen, inner_fold, lams) -> float:
    sse = np.zeros(len(lams))
    for f in np.unique(inner_fold):
        va = inner_fold == f
        tr = ~va
        if va.sum() == 0 or tr.sum() < 5:
            continue
        beta, b0 = ridge_path(Z[tr], y[tr], w[tr] / w[tr].mean(), pen, lams)
        pred = Z[va] @ beta.T + b0[None, :]
        sse += (w[va][:, None] * (y[va][:, None] - pred) ** 2).sum(0)
    return float(lams[int(np.argmin(sse))])


def crossfit_ridge(F: np.ndarray, y: np.ndarray, w: np.ndarray | None, fold: np.ndarray, pen: np.ndarray | None = None,
                   inner: int = 5, seed: int = 0, lam_grid: np.ndarray = LAM_GRID):
    """按 fold 交叉拟合的加权岭回归。F (n, d)，y (n,)，w (n,) 权重（None = 全 1）。
    返回 (交叉拟合的预测 (n,), 各折所选的 λ ÷ 训练账号数 (折数,))。

    预测值不带各折的截距：用训练折的结果均值做截距时，各折的截距与该折（留出折）的结果均值负相关（留出折的结果多一点，
    训练折的均值就少一点），把各折的预测值并在一起算协方差会得到一个与实力无关的正的方差（打乱结果后也不为零）。
    所以预测值取“留出折的特征（用训练折的均值与标准差标准化）减去全体账号的特征均值，乘以训练折的系数”：
    全体账号的特征均值只用特征、不用任何结果；评价统计量对整体加一个常数不变。"""
    n, d = F.shape
    w = np.ones(n) if w is None else np.asarray(w, np.float64)
    pen = np.ones(d) if pen is None else np.asarray(pen, np.float64)
    pred = np.full(n, np.nan)
    lam_sel = []
    for k in np.unique(fold):
        te = fold == k
        tr = ~te
        ntr = int(tr.sum())
        mu, sd = fit_std(F[tr])
        Zall = apply_std(F, mu, sd)
        Ztr = Zall[tr]
        zbar = Zall.mean(axis=0)
        wtr = w[tr] / w[tr].mean()
        rng = np.random.default_rng(seed + 7919 * (int(k) + 1))
        inner_fold = rng.permutation(ntr) % inner
        lam = choose_lambda(Ztr, y[tr], wtr, pen, inner_fold, lam_grid * ntr)
        beta, _ = ridge_path(Ztr, y[tr], wtr, pen, np.array([lam]))
        pred[te] = (Zall[te] - zbar) @ beta[0]
        lam_sel.append(lam / ntr)
    return pred, np.array(lam_sel)


# ---------------------------------------------------------------------------------------------------------------
# 同期的评价
# ---------------------------------------------------------------------------------------------------------------
def corr_boot(p: np.ndarray, y: np.ndarray, S: np.ndarray) -> np.ndarray:
    P, Y = p[S], y[S]
    P = P - P.mean(1, keepdims=True)
    Y = Y - Y.mean(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (P * Y).sum(1) / np.sqrt((P * P).sum(1) * (Y * Y).sum(1))


def reliability(y: np.ndarray, noise: np.ndarray) -> float:
    """结果窗平均的可靠度 = 1 − 平均抽样方差 ÷ 账号间的样本方差。noise = 每个账号窗平均的抽样方差（窗内样本方差 ÷ 窗长）。"""
    return float(1.0 - noise.mean() / y.var(ddof=1))


def reliability_boot(y: np.ndarray, noise: np.ndarray, S: np.ndarray) -> np.ndarray:
    Y, Nz = y[S], noise[S]
    return 1.0 - Nz.mean(1) / Y.var(axis=1, ddof=1)


def concurrent_stats(dirs: list[dict], S: np.ndarray) -> dict:
    """dirs：两个方向，每个是 dict(p=预测 (n,), y=结果窗平均 (n,), noise=结果窗平均的抽样方差 (n,))。
    返回两个方向平均后的实测相关与除以结果窗可靠度平方根之后的相关，以及各自的账号重抽样区间。"""
    r, radj, rel = [], [], []
    rb, rab = [], []
    for d in dirs:
        c = float(np.corrcoef(d["p"], d["y"])[0, 1])
        rl = reliability(d["y"], d["noise"])
        r.append(c)
        rel.append(rl)
        radj.append(c / np.sqrt(rl) if rl > 0.03 else np.nan)
        cb = corr_boot(d["p"], d["y"], S)
        rlb = reliability_boot(d["y"], d["noise"], S)
        rb.append(cb)
        with np.errstate(invalid="ignore", divide="ignore"):
            rab.append(np.where(rlb > 0.03, cb / np.sqrt(np.maximum(rlb, 1e-12)), np.nan))
    rb, rab = np.mean(rb, axis=0), np.mean(rab, axis=0)
    out = dict(corr=float(np.mean(r)), corr_adj=float(np.mean(radj)), rel=float(np.mean(rel)))
    out["corr_lo"], out["corr_hi"] = interval(rb)
    out["corr_adj_lo"], out["corr_adj_hi"] = interval(rab)
    return out
