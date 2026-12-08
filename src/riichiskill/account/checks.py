"""定理六（docs/定理与证明_v1.md 第十一节）的检验统计量与赛前不可预测检验（SIM-1）。

一、两条恒等式（任意由战绩决定的有界停时 N 下）：
    E[ Σ_{g≤N} D_g ] = 0，        E[ (Σ_{g≤N} D_g)² - Σ_{g≤N} D_g² ] = 0。
  D_g 是该账号第 g 局的修正项（平均顺位口径）。按账号求统计量：
    S_i = Σ_g D_ig，      Q_i = S_i² - Σ_g D_ig²。
  对一个“赛前已知”的账号分组（分组变量必须只用 F_{g0-1} 里的信息），组内求
    mean(S_i)、mean(Q_i)，标准误取账号间样本标准差 / √(组内账号数)，得 z 值。
  注意：全体账号的 Σ_i S_i 在封闭世界里恒为零（同桌四人的修正项之和为零），所以不能拿“全体”做检验，
  要拿不依赖结局的分组（例如按前半段成绩分组，检验后半段的 S、Q）。

二、赛前不可预测检验：
  特征 = 账号此前的修正后均值、此前的原始均值、此前局数、赛前段位；目标 = 这一局的修正项 D_g。
  训练集、测试集按账号随机二分；在训练集上做最小二乘，报告测试集上的样本外 R²：
      R²_oos = 1 - Σ(D - D̂)² / Σ(D - D̄_train)²，
  以及“模型对常数基线的平方误差改善”的账号聚类 z 值（按账号求和后，对账号间差异算标准误）。
  零假设（修正项不可被赛前信息预测）下 R²_oos 略小于 0，z 值近似标准正态。
"""
from __future__ import annotations

import numpy as np

from .basic import segment_sums


def identity_statistics(D: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐账号的 S_i 与 Q_i。D 是逐局修正项（账号内按时间排好）。"""
    s1, s2 = segment_sums(np.ascontiguousarray(D, dtype=np.float64), offsets)
    return s1, s1 * s1 - s2


def group_z(values: np.ndarray, mask: np.ndarray) -> dict:
    """组内账号的均值、标准误与 z。"""
    v = values[mask & np.isfinite(values)]
    n = len(v)
    if n < 2:
        return {"n": n, "mean": np.nan, "se": np.nan, "z": np.nan}
    m = float(v.mean())
    se = float(v.std(ddof=1) / np.sqrt(n))
    return {"n": n, "mean": m, "se": se, "z": m / se if se > 0 else np.nan}


def pregame_features(y_raw: np.ndarray, y_corr: np.ndarray, dan: np.ndarray | None, offsets: np.ndarray,
                     n_min: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """逐局的赛前特征矩阵与有效行掩码（此前至少 n_min 局）。

    特征列：此前修正后均值、此前原始均值、此前局数、段位（若有则按 7..11 取数值）。
    """
    from .basic import prior_stats

    cnt, pm_corr = prior_stats(np.ascontiguousarray(y_corr, dtype=np.float64), offsets)
    _, pm_raw = prior_stats(np.ascontiguousarray(y_raw, dtype=np.float64), offsets)
    cols = [pm_corr, pm_raw, cnt.astype(np.float64)]
    if dan is not None:
        cols.append(dan.astype(np.float64))
    X = np.column_stack(cols)
    valid = cnt >= n_min
    return X, valid


def predictability_test(target: np.ndarray, X: np.ndarray, valid: np.ndarray, offsets: np.ndarray,
                        seed: int = 0, train_frac: float = 0.5) -> dict:
    """赛前不可预测检验：按账号二分，训练集最小二乘，测试集 R²_oos 与聚类 z。"""
    A = len(offsets) - 1
    rng = np.random.default_rng(seed)
    is_train_acc = rng.random(A) < train_frac
    acc_of_row = np.repeat(np.arange(A), np.diff(offsets))
    tr = valid & is_train_acc[acc_of_row]
    te = valid & ~is_train_acc[acc_of_row]
    Xtr = np.column_stack([np.ones(tr.sum()), X[tr]])
    # 标准化特征以保证数值稳定
    mu = Xtr[:, 1:].mean(axis=0)
    sd = Xtr[:, 1:].std(axis=0)
    sd[sd == 0] = 1.0
    Xtr[:, 1:] = (Xtr[:, 1:] - mu) / sd
    coef, *_ = np.linalg.lstsq(Xtr, target[tr], rcond=None)
    Xte = np.column_stack([np.ones(te.sum()), (X[te] - mu) / sd])
    pred = Xte @ coef
    base = float(target[tr].mean())
    yte = target[te]
    sse_model = (yte - pred) ** 2
    sse_base = (yte - base) ** 2
    r2 = 1.0 - sse_model.sum() / sse_base.sum()
    # 账号聚类 z：每个账号测试局上“基线平方误差 - 模型平方误差”之和
    diff = sse_base - sse_model
    acc_te = acc_of_row[te]
    per_acc = np.bincount(acc_te, weights=diff, minlength=A)
    used = np.bincount(acc_te, minlength=A) > 0
    pa = per_acc[used]
    z = float(pa.sum() / (pa.std(ddof=1) * np.sqrt(len(pa)))) if len(pa) > 2 else float("nan")
    return {"r2_oos": float(r2), "z_improve": z, "n_train_rows": int(tr.sum()), "n_test_rows": int(te.sum()),
            "coef_std": coef[1:].tolist()}
