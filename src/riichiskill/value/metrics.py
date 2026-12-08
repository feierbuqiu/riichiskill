"""G 的评价指标：24 类对数损失、换算成座位 × 名次后的对数损失与 Brier 分、可靠性表（十档）。

对数损失一律用自然对数。座位级指标的定义：对每个样本、每个座位 s，M[s, r] 是该座位得名次 r 的概率，
  座位级对数损失 = −log M[s, 真实名次]，按四个座位与全部样本求平均；
  Brier 分 = Σ_r (M[s, r] − 1[r = 真实名次])²，同样求平均（四类的 Brier 分，范围 0..2；均匀预测为 0.75）。
可靠性表：每个样本有 16 个格子（座位 × 名次），每格有预测概率与是否命中；把预测概率按 [0,0.1)…[0.9,1] 分十档，
对照每档的平均预测概率与实际命中频率。累加器按局序（0..15）分别累加，分组时再相加。
"""
from __future__ import annotations

import numpy as np

from .perms import PERMS, SEAT_RANK_MATRIX

N_RIDX = 16
N_BINS = 10
_EPS = 1e-300

# 局序分组（任务单要求的六组）；“全部”另算
GROUP_DEFS = (("东一", (0,)), ("东四", (3,)), ("南一", (4,)), ("南三", (6,)), ("南四", (7,)), ("西场", tuple(range(8, 16))))
ALL_RIDX = tuple(range(N_RIDX))
RIDX_NAMES = ["东一", "东二", "东三", "东四", "南一", "南二", "南三", "南四", "西一", "西二", "西三", "西四",
              "北一", "北二", "北三", "北四"]


class EvalAccumulator:
    def __init__(self):
        self.n = np.zeros(N_RIDX)
        self.nll24 = np.zeros(N_RIDX)
        self.nll_seat = np.zeros(N_RIDX)
        self.brier = np.zeros(N_RIDX)
        self.rel_n = np.zeros((N_RIDX, N_BINS))
        self.rel_pred = np.zeros((N_RIDX, N_BINS))
        self.rel_hit = np.zeros((N_RIDX, N_BINS))

    def update(self, P, y, ridx):
        """P：(n, 24) float64 排列概率（每行和为 1）；y：(n,) 真实排列编号；ridx：(n,) 局序 0..15。
        返回逐样本的 (24 类对数损失, 座位级对数损失, Brier 分)，供按对局聚类算标准误。"""
        P = np.asarray(P, dtype=np.float64)
        n = P.shape[0]
        y = np.asarray(y, dtype=np.int64)
        ridx = np.minimum(np.asarray(ridx, dtype=np.int64), N_RIDX - 1)
        M = P @ SEAT_RANK_MATRIX                                              # (n, 16)
        cols = 4 * np.arange(4)[None, :] + PERMS[y].astype(np.int64)         # (n, 4) 每个座位真实名次对应的格子
        m_true = np.take_along_axis(M, cols, axis=1)
        nll24 = -np.log(np.maximum(P[np.arange(n), y], _EPS))
        nll_seat = -np.log(np.maximum(m_true, _EPS)).mean(axis=1)
        brier = ((M.reshape(n, 4, 4) ** 2).sum(axis=2) - 2.0 * m_true + 1.0).mean(axis=1)
        self.n += np.bincount(ridx, minlength=N_RIDX)
        self.nll24 += np.bincount(ridx, weights=nll24, minlength=N_RIDX)
        self.nll_seat += np.bincount(ridx, weights=nll_seat, minlength=N_RIDX)
        self.brier += np.bincount(ridx, weights=brier, minlength=N_RIDX)
        bins = np.minimum((M * N_BINS).astype(np.int64), N_BINS - 1)
        hit = np.zeros((n, 16))
        np.put_along_axis(hit, cols, 1.0, axis=1)
        idx = (ridx[:, None] * N_BINS + bins).ravel()
        size = N_RIDX * N_BINS
        self.rel_n += np.bincount(idx, minlength=size).reshape(N_RIDX, N_BINS)
        self.rel_pred += np.bincount(idx, weights=M.ravel(), minlength=size).reshape(N_RIDX, N_BINS)
        self.rel_hit += np.bincount(idx, weights=hit.ravel(), minlength=size).reshape(N_RIDX, N_BINS)
        return nll24, nll_seat, brier

    def summary(self, ridx_set=ALL_RIDX) -> dict:
        s = list(ridx_set)
        n = self.n[s].sum()
        if n == 0:
            return dict(n=0, nll24=np.nan, nll_seat=np.nan, brier=np.nan, ece=np.nan)
        return dict(n=int(n), nll24=self.nll24[s].sum() / n, nll_seat=self.nll_seat[s].sum() / n,
                    brier=self.brier[s].sum() / n, ece=self.ece(s))

    def reliability(self, ridx_set=ALL_RIDX) -> list:
        """十档表：[(档, 下界, 上界, 格子数, 平均预测概率, 实际命中频率), …]（格子数为 0 的档频率为 nan）。"""
        s = list(ridx_set)
        cnt = self.rel_n[s].sum(axis=0)
        pred = self.rel_pred[s].sum(axis=0)
        hit = self.rel_hit[s].sum(axis=0)
        rows = []
        for b in range(N_BINS):
            if cnt[b] > 0:
                rows.append((b, b / N_BINS, (b + 1) / N_BINS, int(cnt[b]), pred[b] / cnt[b], hit[b] / cnt[b]))
            else:
                rows.append((b, b / N_BINS, (b + 1) / N_BINS, 0, np.nan, np.nan))
        return rows

    def ece(self, ridx_set=ALL_RIDX) -> float:
        """期望校准误差：Σ_档 (格子数 / 总数) × |实际频率 − 平均预测概率|。"""
        s = list(ridx_set)
        cnt = self.rel_n[s].sum(axis=0)
        pred = self.rel_pred[s].sum(axis=0)
        hit = self.rel_hit[s].sum(axis=0)
        tot = cnt.sum()
        if tot == 0:
            return float("nan")
        ok = cnt > 0
        return float((np.abs(hit[ok] - pred[ok])).sum() / tot)

    def max_gap(self, ridx_set=ALL_RIDX, min_count: int = 1000) -> float:
        """格子数不少于 min_count 的档里，|实际频率 − 平均预测概率| 的最大值。"""
        rows = [r for r in self.reliability(ridx_set) if r[3] >= min_count]
        if not rows:
            return float("nan")
        return float(max(abs(r[5] - r[4]) for r in rows))


def utility_analysis(V, game, last, final_ranks, ridx) -> dict:
    """每局“效用” u = G(本局结束后的状态) − G(本局开始前的状态)，换算成各座位的平均顺位（1..4 的尺度）。

    V：(n, 4) 每个样本（一局的开头）里各座位的平均顺位；game：(n,) 非降的对局序号，同一对局的小局连续排列；
    last：(n,) 是否该对局的最后一局；final_ranks：(对局总数, 4) 各座位终局名次（0..3），按 game 序号索引；ridx：(n,) 局序。
    本局结束后的状态 = 下一局的开头；最后一局之后是终局，G 取真实排列的独热向量（平均顺位 = 真实名次 + 1）。
    """
    V = np.asarray(V, dtype=np.float64)
    game = np.asarray(game)
    last = np.asarray(last, dtype=bool)
    n = V.shape[0]
    if n == 0 or not last[-1]:
        raise ValueError("样本必须以整局对局结束")
    if not ((game[1:] == game[:-1]) == ~last[:-1]).all():
        raise ValueError("同一对局的小局必须连续排列，且 last 标在每个对局的最后一行")
    nxt = np.empty_like(V)
    nxt[:-1] = V[1:]
    nxt[last] = final_ranks[game[last]].astype(np.float64) + 1.0
    u = nxt - V
    starts = np.flatnonzero(np.r_[True, game[1:] != game[:-1]])
    ng = len(starts)
    s1 = np.add.reduceat(u, starts, axis=0)                          # 每个对局每个座位的 u 之和
    s2 = np.add.reduceat(u * u, starts, axis=0)                      # 每个对局每个座位的 u² 之和
    R = final_ranks[game[starts]].astype(np.float64) + 1.0
    V1 = V[starts]
    ridx = np.minimum(np.asarray(ridx, dtype=np.int64), N_RIDX - 1)
    cnt_r = np.bincount(ridx, minlength=N_RIDX).astype(np.float64)
    ss_r = np.bincount(ridx, weights=(u * u).sum(axis=1), minlength=N_RIDX)
    mean_cell = np.zeros((N_RIDX, 4))
    for s in range(4):
        mean_cell[:, s] = np.bincount(ridx, weights=u[:, s], minlength=N_RIDX) / np.maximum(cnt_r, 1)
    var_u = float((u * u).mean())
    var_sum = float(((s1 - s1.mean()) ** 2).mean())
    mean_sumsq = float(s2.mean())
    return dict(
        n_rows=n, n_games=ng, kbar=n / ng,
        var_u=var_u, mean_u_by_seat=u.mean(axis=0), var_u_by_ridx=ss_r / np.maximum(cnt_r * 4, 1), n_by_ridx=cnt_r,
        mean_u_cell=mean_cell,
        var_game_sum=var_sum, mean_game_sumsq=mean_sumsq, cross_term=var_sum - mean_sumsq,
        var_final_rank=float(R.var()), mean_game_sum=float(s1.mean()),
        telescoping_max_err=float(np.abs(s1 - (R - V1)).max()), row_sum_max_abs=float(np.abs(u.sum(axis=1)).max()),
        open_value_mean=V1.mean(axis=0))


def cluster_mean_se(x, game) -> tuple:
    """逐样本的量 x 的均值及其按对局聚类的标准误（比率估计的线性化公式；同一对局的小局连续排列）。"""
    x = np.asarray(x, dtype=np.float64)
    game = np.asarray(game)
    starts = np.flatnonzero(np.r_[True, game[1:] != game[:-1]])
    ng = len(starts)
    tot = np.add.reduceat(x, starts)
    cnt = np.diff(np.r_[starts, len(x)]).astype(np.float64)
    mean = tot.sum() / cnt.sum()
    resid = tot - mean * cnt
    se = float(np.sqrt((resid ** 2).sum() * ng / (ng - 1)) / cnt.sum())
    return float(mean), se


def paired_se(a: np.ndarray, b: np.ndarray) -> float:
    """两个模型在同一批样本上逐样本损失之差的均值的标准误。"""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(d.std(ddof=1) / np.sqrt(d.size))
