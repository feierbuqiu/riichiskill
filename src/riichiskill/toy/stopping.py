"""「看到结果就停手」的蒙特卡洛演示。

许多玩家各自反复打牌（每局按穷举出的叶子分布抽样），累计得分一旦低于下限就停手（最多打 g_max 局）。
比较：每个玩家的样本均值、合并均值（总分/总局数）、修正后的每玩家均值 与真实期望 μ 的偏差；
并验证 E[Σ修正项] = 0 与 E[(Σ修正项)² − Σ(修正项²)] = 0（可选停止下仍成立）。
"""
from __future__ import annotations

import numpy as np


def stopping_demo(w: np.ndarray, Ri: np.ndarray, T: np.ndarray, floor: float, g_max: int,
                  n_players: int, seed: int, chunk: int = 50_000) -> dict:
    """w：叶子概率；Ri：该座位得分；T：各叶子上各节点的修正项 (L, C)。
    floor=None 表示不停手（打满 g_max 局，作对照）。"""
    L = len(w)
    cdf = np.cumsum(w)
    cdf /= cdf[-1]
    D = T.sum(1)                  # 每个叶子上的修正项总和
    Q = (T ** 2).sum(1)           # 每个叶子上各节点修正项的平方和
    corr = Ri - D
    rng = np.random.default_rng(seed)
    stats = {k: [] for k in ("sa", "sc", "games", "sd", "cross", "stopped")}
    done = 0
    while done < n_players:
        m = min(chunk, n_players - done)
        idx = np.minimum(np.searchsorted(cdf, rng.random((m, g_max)), side="right"), L - 1)
        a, c, d, q = Ri[idx], corr[idx], D[idx], Q[idx]
        if floor is None:
            first = np.full(m, g_max - 1)
            stopped = np.zeros(m, bool)
        else:
            below = np.cumsum(a, axis=1) < floor
            stopped = below.any(1)
            first = np.where(stopped, below.argmax(1), g_max - 1)
        mask = np.arange(g_max)[None, :] <= first[:, None]
        sd = (d * mask).sum(1)
        stats["sa"].append((a * mask).sum(1))
        stats["sc"].append((c * mask).sum(1))
        stats["games"].append(first + 1)
        stats["sd"].append(sd)
        stats["cross"].append(sd ** 2 - (q * mask).sum(1))
        stats["stopped"].append(stopped)
        done += m
    s = {k: np.concatenate(v) for k, v in stats.items()}
    P = n_players
    g = s["games"].astype(float)
    mu = float(np.dot(w, Ri))

    def mean_se(x):
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))

    def ratio_se(num, den):
        r = num.sum() / den.sum()
        res = num - r * den
        return float(r), float(res.std(ddof=1) / np.sqrt(len(num)) / den.mean())

    out = dict(mu=mu, n_players=P, g_max=g_max, floor=floor, stop_share=float(s["stopped"].mean()),
               mean_games=float(g.mean()))
    out["per_player_mean"] = mean_se(s["sa"] / g)
    out["pooled_mean"] = ratio_se(s["sa"], g)
    out["corr_per_player_mean"] = mean_se(s["sc"] / g)
    out["corr_pooled_mean"] = ratio_se(s["sc"], g)
    out["sum_corrections"] = mean_se(s["sd"])
    out["cross_term"] = mean_se(s["cross"])
    return out
