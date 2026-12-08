"""估值网络与特征构造：投影、相对座位换算、修正项按构造零均值（对任意网络，包括未训练的随机网络）。"""
import numpy as np
import pytest
import torch

from riichiskill.luck import feat as FT
from riichiskill.luck import kernel as K
from riichiskill.luck import nets as NT

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _fake_ctx(n, seed=0):
    rng = np.random.default_rng(seed)
    c = np.zeros((n, K.NCTX), np.int16)
    c[:, K.C_KIND] = rng.integers(0, 2, n)
    c[:, K.C_SEAT] = rng.integers(0, 4, n)
    c[:, K.C_RIDX] = rng.integers(0, 12, n)
    c[:, K.C_HONBA] = rng.integers(0, 4, n)
    c[:, K.C_KYOTAKU] = rng.integers(0, 3, n)
    c[:, K.C_OYA] = rng.integers(0, 4, n)
    c[:, K.C_PTS:K.C_PTS + 4] = rng.integers(0, 500, (n, 4))
    c[:, K.C_WALL] = rng.integers(0, 70, n)
    c[:, K.C_TURN] = rng.integers(1, 20, n)
    c[:, K.C_NKAN] = rng.integers(0, 3, n)
    c[:, K.C_TOTAL] = rng.integers(10, 84, n)
    c[:, K.C_REACH:K.C_REACH + 4] = rng.integers(0, 3, (n, 4))
    c[:, K.C_NMELD:K.C_NMELD + 4] = rng.integers(0, 3, (n, 4))
    c[:, K.C_NOPEN:K.C_NOPEN + 4] = rng.integers(0, 3, (n, 4))
    c[:, K.C_SH:K.C_SH + 4] = rng.integers(0, 6, (n, 4))
    c[:, K.C_EFF:K.C_EFF + 4] = rng.integers(0, 40, (n, 4))
    c[:, K.C_DORA:K.C_DORA + 4] = rng.integers(0, 5, (n, 4))
    c[:, K.C_FUR:K.C_FUR + 4] = rng.integers(0, 2, (n, 4))
    c[:, K.C_NDISC:K.C_NDISC + 4] = rng.integers(0, 15, (n, 4))
    return torch.from_numpy(c).to(DEV)


def test_dc_project_zero_rows_and_cols():
    x = torch.randn(7, 5, 16)
    y = NT.dc_project(x).reshape(7, 5, 4, 4)
    assert y.sum(-1).abs().max() < 1e-5 and y.sum(-2).abs().max() < 1e-5
    t = y.reshape(7, 5, 16)
    assert (NT.dc_project(t) - t).abs().max() < 1e-5            # 幂等


def test_rel_abs_roundtrip():
    a = torch.tensor([0, 1, 2, 3, 2], device=DEV)
    x = torch.randn(5, 4, 4, device=DEV)
    assert (FT.to_abs(FT.to_rel(x, a), a) - x).abs().max() == 0
    r = FT.to_rel(torch.arange(4, device=DEV).float().repeat(5, 1), a)
    assert (r[:, 0] == a.float()).all()                          # 相对座位 0 就是参照座位


def test_ctx_features_finite_and_shape():
    ctx = _fake_ctx(64)
    x = FT.ctx_features(ctx)
    assert x.shape == (64, FT.FC) and torch.isfinite(x).all()
    xd = FT.deal_ctx_features(ctx)
    assert xd.shape == (64, FT.FC) and torch.isfinite(xd).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_draw_L_is_zero_mean_for_random_network(seed):
    vf = NT.ValueFunction(NT.random_net("draw", seed, DEV), NT.random_net("ind", 5, DEV), NT.random_net("deal", 6, DEV), DEV)
    n = 40
    ctx = _fake_ctx(n, seed)
    rng = np.random.default_rng(seed)
    cnt = torch.from_numpy(rng.integers(0, 9, (n, K.N_CLS)).astype(np.int16)).to(DEV)
    cnt[:, 0] += 1
    tot = torch.zeros((n, 4, 4), dtype=torch.float64, device=DEV)
    p = cnt.double() / cnt.double().sum(1, keepdim=True)
    for c in range(K.N_CLS):
        L = vf.draw_L(ctx, cnt, torch.full((n,), c, dtype=torch.int8, device=DEV))
        tot += p[:, c, None, None] * L.double()
        assert L.reshape(n, 4, 4).sum(1).abs().max() < 1e-4 and L.sum(2).abs().max() < 1e-4
    assert tot.abs().max() < 1e-5


def test_ind_and_deal_L_zero_mean():
    vf = NT.ValueFunction(NT.random_net("draw", 0, DEV), NT.random_net("ind", 5, DEV), NT.random_net("deal", 6, DEV), DEV)
    n = 30
    rng = np.random.default_rng(3)
    ctx = _fake_ctx(n, 3)
    n37 = torch.from_numpy(rng.integers(0, 4, (n, 37)).astype(np.int16)).to(DEV)
    n37[:, 0] += 1
    inc = torch.from_numpy(rng.integers(0, 3, (n, 37, 4)).astype(np.int8)).to(DEV)
    p = n37.double() / n37.double().sum(1, keepdim=True)
    tot = torch.zeros((n, 4, 4), dtype=torch.float64, device=DEV)
    for c in range(37):
        L = vf.ind_L(ctx, n37, inc, torch.full((n,), c, dtype=torch.int8, device=DEV))
        tot += p[:, c, None, None] * L.double()
    assert tot.abs().max() < 1e-5
    kd = torch.from_numpy(rng.integers(0, 6, (n, K.DEAL_NCOL)).astype(np.int16)).to(DEV)
    L = vf.deal_L(ctx, kd)
    assert L.shape == (n, 4, 4) and L.sum(1).abs().max() < 1e-4
    # 24 种分配等概率：把四副手牌换位后，各分配下的 L 在 24 种分配上平均为零
    hf = FT.hand_features(kd)
    cands = FT.deal_cands(hf)
    out = vf.deal(FT.deal_ctx_features(ctx), cands)
    assert (out - out.mean(1, keepdim=True)).mean(1).abs().max() < 1e-5
    assert (cands[:, 0] - hf.reshape(n, 32)).abs().max() == 0          # 分配 0 是恒等
