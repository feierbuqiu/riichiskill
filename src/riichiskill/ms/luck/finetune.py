"""在雀魂对局上微调三个网络（交叉拟合的一折）：从 VAL-3a 的最终模型 L5 出发，在训练折（非验证对局）上继续训练，验证折（训练折里另留的 5%）上提前停止。

训练折 f 的网络只能用在另一折（1 − f）的对局上。网络文件里记录 train_fold，评价时由 10_apply.py 检查（nets.check_crossfit）。
训练循环复用 riichiskill.luck2.train3 的 fit / make_batch（摸牌网络 ClsNet3、配牌网络 DealNet3 与 VAL-3a 的训练完全同一做法），
指示牌网络是第 1 级的旧式 CandNet（输入 ctx 特征与实际指示牌的宝牌增量），这里另写一个同样做法的小循环。
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import kernel as K
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT
from riichiskill.luck2 import train3 as T3

from . import common as C
from . import pool as P

DEV = "cuda"
SKIP = ("y", "yp", "h16", "krow", "fold", "val")


def load_pool(kind: str, fold: int, split: str, rooms_years=None) -> dict:
    """某一折的样本（numpy）：split = train（该折且非验证）或 val（该折且验证）。"""
    parts = []
    for room, year in (rooms_years or C.ROOM_YEARS):
        z = np.load(P.pool_path(kind, room, year), allow_pickle=False)
        m = (z["fold"] == fold) & (z["val"] == (split == "val"))
        parts.append({k: z[k][m] for k in z.files if k not in ("fold", "val")})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def to_blk(d: dict, device: str = DEV) -> dict:
    out = {}
    for k, v in d.items():
        if k in ("h16", "krow"):
            continue
        out[k] = torch.from_numpy(np.ascontiguousarray(v)).to(device, non_blocking=True)
    return out


def split_blocks(d: dict, nblk: int, seed: int = 0) -> list[dict]:
    """把一折的训练样本随机分成 nblk 块（每块上显卡），块的内部与顺序每轮再洗。"""
    n = len(d["krow"])
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    out = []
    for j in range(nblk):
        sl = order[j * n // nblk:(j + 1) * n // nblk]
        out.append(to_blk({k: v[sl] for k, v in d.items()}))
    return out


class ListStream:
    """T3.fit 需要的训练流接口（epoch()），块已全部在显卡上。"""

    def __init__(self, blocks: list[dict], seed: int = 0):
        self.blocks = blocks
        self.rng = np.random.default_rng(seed)
        self.n = sum(len(b["y"]) for b in blocks)

    def count(self) -> int:
        return self.n

    def epoch(self):
        for i in self.rng.permutation(len(self.blocks)):
            yield self.blocks[int(i)]


def _meta(fold: int, n_train: int, n_val: int, extra: dict) -> dict:
    return dict(train_fold=int(fold), n_train=int(n_train), n_val=int(n_val), task="MS-4", **extra)


def finetune_draw(fold: int, log, lr: float = 3e-4, batch: int = 8192, max_epochs: int = 8, patience: int = 3, ema: float = 0.999,
                  select: str = "gain", nblk: int = 8, max_train: int | None = None, rooms_years=None, seed: int = 0):
    """摸牌网络（ClsNet3，状态向量 L2）。返回 (net, 信息)。"""
    t0 = time.time()
    dtr = load_pool("draw", fold, "train", rooms_years)
    dva = load_pool("draw", fold, "val", rooms_years)
    if max_train and len(dtr["krow"]) > max_train:
        sel = np.random.default_rng(seed).permutation(len(dtr["krow"]))[:max_train]
        dtr = {k: v[sel] for k, v in dtr.items()}
    log(f"draw 折{fold}: 训练样本 {len(dtr['krow'])}，验证样本 {len(dva['krow'])}，载入 {time.time() - t0:.0f} 秒")
    stream = ListStream(split_blocks(dtr, nblk, seed), seed)
    vblk = to_blk(dva)
    net = N3.load_net3(str(C.TENHOU_NETS / "L5" / "main" / "draw.pt"), DEV)
    net.train()
    info = {}
    warm = max(50, min(500, stream.n // batch // 2))
    mse, r2, curve = T3.fit(net, "draw", stream, vblk, "L2", log, lr=lr, batch=batch, max_epochs=max_epochs, patience=patience,
                            lr_patience=1, warmup=warm, select=select, ema=ema, eval0=True, info=info, tag=f"折{fold}/")
    meta = _meta(fold, stream.n, len(dva["krow"]), dict(kind="draw", init="L5/main/draw.pt", lr=lr, batch=batch, select=select, ema=ema,
                                                        val_mse=mse, val_r2=r2, epochs=len(curve), baseline=info.get("baseline"),
                                                        seconds=time.time() - t0))
    return net, meta, curve


def finetune_deal(fold: int, log, lr: float = 1e-4, batch: int = 4096, max_epochs: int = 10, patience: int = 4, ema: float = 0.999,
                  nblk: int = 4, rooms_years=None, seed: int = 0):
    """配牌网络（DealNet3，第 4 级配方 B 的 deal.pt 出发）。"""
    t0 = time.time()
    dtr = load_pool("deal", fold, "train", rooms_years)
    dva = load_pool("deal", fold, "val", rooms_years)
    log(f"deal 折{fold}: 训练样本 {len(dtr['krow'])}，验证样本 {len(dva['krow'])}")
    stream = ListStream(split_blocks(dtr, nblk, seed), seed)
    vblk = to_blk(dva)
    net = N3.load_net3(str(C.TENHOU_NETS / "L5" / "main" / "deal.pt"), DEV)
    net.train()
    info = {}
    warm = max(20, min(300, stream.n // batch // 2))
    mse, r2, curve = T3.fit(net, "deal", stream, vblk, "L3", log, lr=lr, batch=batch, max_epochs=max_epochs, patience=patience,
                            lr_patience=1, warmup=warm, select="mse", ema=ema, eval0=True, info=info, tag=f"折{fold}/")
    meta = _meta(fold, stream.n, len(dva["krow"]), dict(kind="deal", init="L5/main/deal.pt", lr=lr, batch=batch, ema=ema, val_mse=mse,
                                                        val_r2=r2, epochs=len(curve), baseline=info.get("baseline"), seconds=time.time() - t0))
    return net, meta, curve


# ---------------------------------------------------------------- 指示牌网络（旧式 CandNet）
def _ind_batch(blk: dict, idx: torch.Tensor):
    c = blk["ctx"][idx]
    a = c[:, K.C_SEAT].long().clamp(0, 3)
    x = FT.ctx_features(c)
    k = FT.ind_cands(blk["inc"][idx][:, None, :], a)
    yy = FT.to_rel(blk["y"][idx].float().reshape(-1, 4, 4), a).reshape(-1, 16)
    return x, k, yy


@torch.no_grad()
def _ind_eval(net, vblk: dict, bs: int = 16384):
    net.eval()
    n = len(vblk["y"])
    se = s0 = 0.0
    for a in range(0, n, bs):
        idx = torch.arange(a, min(a + bs, n), device=DEV)
        x, k, yy = _ind_batch(vblk, idx)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net(x, k)[:, 0]
        se += float(((out.float() - yy) ** 2).sum())
        s0 += float((yy ** 2).sum())
    return se / (n * 16), s0 / (n * 16)


def finetune_ind(fold: int, log, lr: float = 1e-4, batch: int = 4096, max_epochs: int = 12, patience: int = 3, ema: float = 0.999,
                 rooms_years=None, seed: int = 0):
    t0 = time.time()
    dtr = load_pool("ind", fold, "train", rooms_years)
    dva = load_pool("ind", fold, "val", rooms_years)
    log(f"ind 折{fold}: 训练样本 {len(dtr['krow'])}，验证样本 {len(dva['krow'])}")
    blk = to_blk(dtr)
    vblk = to_blk(dva)
    net = NT.load_net(str(C.TENHOU_NETS / "L5" / "main" / "ind.pt"), DEV)
    ema_net = copy.deepcopy(net).eval()
    for q in ema_net.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1, min_lr=lr * 0.05, threshold=1e-6,
                                                       threshold_mode="abs")
    scaler = torch.amp.GradScaler("cuda")
    mse0, z0 = _ind_eval(ema_net, vblk)
    best = (mse0, copy.deepcopy(ema_net.state_dict()))
    log(f"ind 折{fold}: 起点 val mse {mse0:.6f}（零预测 {z0:.6f}）")
    n = len(blk["y"])
    bad = 0
    step = 0
    curve = []
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        tot = torch.zeros((), device=DEV)
        nb = 0
        t1 = time.time()
        for a in range(0, n - batch + 1, batch):
            if step < 100:
                for g in opt.param_groups:
                    g["lr"] = lr * (step + 1) / 100
            idx = perm[a:a + batch]
            x, k, yy = _ind_batch(blk, idx)
            with torch.autocast("cuda", dtype=torch.float16):
                out = net(x, k)[:, 0]
            loss = ((out.float() - yy) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            T3._ema_update(ema_net, net, min(ema, (1.0 + step) / (10.0 + step)))
            tot += loss.detach()
            nb += 1
            step += 1
        mse, _ = _ind_eval(ema_net, vblk)
        curve.append(dict(epoch=ep + 1, train_loss=float(tot) / max(nb, 1), val_mse=mse, seconds=time.time() - t1))
        log(f"ind 折{fold} epoch {ep + 1}/{max_epochs}: train loss {float(tot) / max(nb, 1):.6f}, val mse {mse:.6f}")
        if mse < best[0] - 1e-6:
            best = (mse, copy.deepcopy(ema_net.state_dict()))
            bad = 0
        else:
            bad += 1
        sched.step(mse)
        if bad >= patience:
            break
    ema_net.load_state_dict(best[1])
    ema_net.eval()
    meta = _meta(fold, n, len(dva["krow"]), dict(kind="ind", init="L5/main/ind.pt", lr=lr, batch=batch, ema=ema, val_mse=best[0],
                                                 val_r2=1.0 - best[0] / z0, baseline=dict(val_mse=mse0), epochs=len(curve),
                                                 seconds=time.time() - t0))
    return ema_net, meta, curve
