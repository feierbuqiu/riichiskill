"""统计汇总的单元检验：块刀切的方差比与相关系数、格子 z 汇总，用合成数据核对。"""
import numpy as np
import torch

from riichiskill.luck import apply as AP
from riichiskill.luck import kernel as K
from riichiskill.luck import stats as S


def _blocks(n):
    return (np.arange(n) * S.NB // n).astype(np.int64)


def test_block_variance_ratio_and_se():
    rng = np.random.default_rng(0)
    n = 20000
    Z = rng.normal(size=(n, 4))
    acc = S.BlockAcc()
    blk = _blocks(n)
    acc.add(("a",), Z, blk)
    acc.add(("b",), 2.0 * Z, blk)
    r, se = acc.ratio(("b",), ("a",))
    assert abs(r - 4.0) < 1e-9 and se < 1e-9                  # 同一批数据乘 2：方差比恰为 4，刀切标准误为 0
    acc.add(("c",), rng.normal(size=(n, 4)), blk)
    r, se = acc.ratio(("c",), ("a",))
    assert abs(r - 1.0) < 5 * se and 0 < se < 0.05             # 独立同分布：比值在 1 附近，标准误是有限的正数


def test_corr_from_blocks_matches_numpy():
    rng = np.random.default_rng(1)
    n = 40000
    x = rng.normal(size=n)
    y = 0.3 * x + rng.normal(size=n)
    blk = _blocks(n)
    a = np.zeros((S.NB, 6))
    a[:, 0] = np.bincount(blk, minlength=S.NB)
    a[:, 1] = np.bincount(blk, weights=x, minlength=S.NB)
    a[:, 2] = np.bincount(blk, weights=y, minlength=S.NB)
    a[:, 3] = np.bincount(blk, weights=x * x, minlength=S.NB)
    a[:, 4] = np.bincount(blk, weights=y * y, minlength=S.NB)
    a[:, 5] = np.bincount(blk, weights=x * y, minlength=S.NB)
    r, se = S.corr_from_blocks(a)
    assert abs(r - np.corrcoef(x, y)[0, 1]) < 1e-9
    assert 0.001 < se < 0.02


def test_cell_summary_on_zero_mean_synthetic_cells():
    """零均值的合成修正项：每个格子的 z 近似标准正态；有偏的修正项会被报警。"""
    rng = np.random.default_rng(2)
    ncell = AP.N_CELL
    T = np.arange(ncell) // 225

    def make(bias):
        n = np.full(ncell, 4000.0)
        s1 = np.zeros((ncell, 4, 2))
        s2 = np.zeros((ncell, 4, 2))
        for c in range(ncell):
            x = rng.normal(size=(4000, 4, 2)) * 0.05 + bias
            s1[c] = x.sum(0)
            s2[c] = (x * x).sum(0)
        return dict(cells=dict(cell_n=n, cell_s1=s1, cell_s2=s2), ura_cell=np.zeros((ncell, 4, 2, 3)))

    rows = S.cell_summary(make(0.0))
    allrow = [r for r in rows if r[0] == "平均顺位尺度" and r[1] == "全部（不含里宝）"]
    assert all(abs(r[5]) < 0.3 and 0.85 < r[6] < 1.15 and r[7] < 0.02 for r in allrow)
    rows = S.cell_summary(make(0.01))
    allrow = [r for r in rows if r[0] == "平均顺位尺度" and r[1] == "全部（不含里宝）"]
    assert all(r[7] > 0.5 for r in allrow)                    # 偏差 0.01（标准差 0.05 的 20%）：大多数格子 |z| > 3


def test_deal_cell_uses_only_pre_deal_quantities():
    n = 12
    ctx = torch.zeros((n, K.NCTX), dtype=torch.int16)
    ctx[:, K.C_RIDX] = torch.arange(n)
    ctx[:, K.C_HONBA] = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int16)
    ctx[:, K.C_KYOTAKU] = torch.tensor([0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2], dtype=torch.int16)
    base = AP.deal_cell(ctx)
    ctx2 = ctx.clone()
    ctx2[:, K.C_SH:K.C_SH + 4] = 3                              # 向听数、有效牌等发牌结果改变，格子不变
    ctx2[:, K.C_EFF:K.C_EFF + 4] = 17
    assert torch.equal(AP.deal_cell(ctx2), base)
    assert int(base.min()) >= 5 * 225 and int(base.max()) < 6 * 225
