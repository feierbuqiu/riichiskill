import numpy as np

from riichiskill.value import metrics as M
from riichiskill.value import perms as P


def test_uniform_prediction_metrics():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 24, size=n)
    ridx = rng.integers(0, 12, size=n)
    acc = M.EvalAccumulator()
    acc.update(np.full((n, 24), 1 / 24), y, ridx)
    s = acc.summary()
    assert abs(s["nll24"] - np.log(24)) < 1e-12
    assert abs(s["nll_seat"] - np.log(4)) < 1e-12
    assert abs(s["brier"] - 0.75) < 1e-12
    rel = acc.reliability()
    assert [r[3] for r in rel][2] == 16 * n                      # 全部格子的预测都是 0.25，落在第 3 档
    assert abs(rel[2][4] - 0.25) < 1e-12 and abs(rel[2][5] - 0.25) < 1e-12
    assert acc.ece() < 1e-12


def test_perfect_prediction_metrics():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 24, size=500)
    p = np.zeros((500, 24))
    p[np.arange(500), y] = 1.0
    acc = M.EvalAccumulator()
    acc.update(np.clip(p, 1e-15, None) / np.clip(p, 1e-15, None).sum(axis=1, keepdims=True), y, np.zeros(500, int))
    s = acc.summary()
    assert s["nll24"] < 1e-10 and s["brier"] < 1e-10 and s["ece"] < 1e-10


def test_groups_and_summary_by_ridx():
    rng = np.random.default_rng(2)
    n = 3000
    y = rng.integers(0, 24, size=n)
    ridx = rng.integers(0, 12, size=n)
    p = rng.dirichlet(np.ones(24), size=n)
    acc = M.EvalAccumulator()
    acc.update(p[:1000], y[:1000], ridx[:1000])
    acc.update(p[1000:], y[1000:], ridx[1000:])                  # 分块累加与一次累加一致
    acc2 = M.EvalAccumulator()
    acc2.update(p, y, ridx)
    for g, rs in M.GROUP_DEFS:
        a, b = acc.summary(rs), acc2.summary(rs)
        assert a["n"] == b["n"] and abs(a["nll24"] - b["nll24"]) < 1e-9
    west = acc.summary(range(8, 16))
    assert west["n"] == int((ridx >= 8).sum())
    direct = -np.log(p[np.arange(n), y])[ridx >= 8].mean()
    assert abs(west["nll24"] - direct) < 1e-9


def test_seat_level_metrics_match_a_direct_calculation():
    rng = np.random.default_rng(3)
    n = 200
    y = rng.integers(0, 24, size=n)
    p = rng.dirichlet(np.ones(24) * 0.5, size=n)
    mm = P.seat_rank_probs(p)
    ranks = P.PERMS[y]
    nll, br = [], []
    for i in range(n):
        for s in range(4):
            nll.append(-np.log(mm[i, s, ranks[i, s]]))
            onehot = np.eye(4)[ranks[i, s]]
            br.append(((mm[i, s] - onehot) ** 2).sum())
    acc = M.EvalAccumulator()
    acc.update(p, y, np.zeros(n, int))
    s = acc.summary()
    assert abs(s["nll_seat"] - np.mean(nll)) < 1e-12 and abs(s["brier"] - np.mean(br)) < 1e-12
