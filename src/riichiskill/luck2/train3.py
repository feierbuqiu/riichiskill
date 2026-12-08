"""第 2 级起网络的训练：从样本池按桶流式读取、在 GPU 上构造特征、均方误差损失、学习率衰减与提前停止。"""
from __future__ import annotations

import json
import os
import threading
import time
from queue import Queue

import numpy as np
import torch

from . import common as C
from . import feat as FT
from . import feat3 as F3
from . import net3 as N3
from . import pool as PL

DEV = "cuda"
BASE_Q = 1311                 # 摸牌样本池的抽样阈值（2% × 65536）
if os.environ.get("RS_GPU_FRACTION") and torch.cuda.is_available():
    # 同一块显卡上有别的任务同时在跑时，给本进程设显存上限：超出时直接报错，而不是让两个任务一起把显存挤爆、互相拖慢
    torch.cuda.set_per_process_memory_fraction(float(os.environ["RS_GPU_FRACTION"]))


def _to_gpu(d: dict, gkey: str) -> dict:
    out = {}
    for k, v in d.items():
        if k in ("y3", "y2", "h16", "krow"):
            continue
        out[k] = torch.from_numpy(np.ascontiguousarray(v)).to(DEV, non_blocking=True)
    out["y"] = torch.from_numpy(np.ascontiguousarray(d[gkey])).to(DEV, non_blocking=True)
    return out


class Stream:
    """训练块：一个桶一个块（块里混合了所有年份），后台线程预取下一个块。
    数据量比例 frac ≤ 0.3 时，全部样本一次载入显卡并常驻（块仍按桶划分，每轮桶的顺序随机）。
    frac > 1（只用于摸牌样本）：再加上 pool_x/ 里的扩充样本（数据量加倍时 frac = 2），原样本池与扩充各自的每个桶是一个块。"""

    def __init__(self, kind: str, years: list[int], gname: str, frac: float = 1.0, buckets=None, seed: int = 0):
        self.kind, self.years, self.gkey = kind, years, "y3" if gname == "G3" else "y2"
        self.thr = None if (kind != "draw" or frac >= 1.0) else max(1, int(round(BASE_Q * frac)))
        self.frac = frac
        self.buckets = list(range(PL.NB)) if buckets is None else list(buckets)
        # 块 = (来自哪个池, 桶号)；扩充样本池只含摸牌样本
        self.units = [("pool", b) for b in self.buckets]
        if frac > 1.0:
            assert kind == "draw" and abs(frac - 2.0) < 1e-9, "数据量比例大于 1 时只支持 2（原样本池 + 全部扩充）"
            self.units += [("pool_x", b) for b in self.buckets]
        self.rng = np.random.default_rng(seed)
        self.resident = frac <= 0.3 and kind == "draw"
        self._cache = None
        self.n = None

    def _load(self, u) -> dict:
        root, b = u
        return PL.load_block(self.kind, [b], self.years, self.thr, root=root)

    def set_offsets(self, fn):
        """冻结的类别分支的输出（偏移量）：fn(GPU 上的块) → (n,16)，每个块只算一次。常驻的块直接挂在块上（键 cbo），
        其余的块先把偏移量存在内存里（一个样本 32 字节），产出块时再挂上。"""
        self.off_fn = fn
        if self.resident:
            self._fill_cache()
            for c in self._cache:
                c["cbo"] = fn(c)
        else:
            self._off = {}
            for u in self.units:
                d = _to_gpu(self._load(u), self.gkey)
                self._off[u] = fn(d).cpu()
                del d
            torch.cuda.empty_cache()

    def _fill_cache(self):
        if self._cache is None:
            self._cache = [_to_gpu(self._load(u), self.gkey) for u in self.units]
            self.n = sum(len(c["y"]) for c in self._cache)

    def count(self) -> int:
        if self.n is None:
            if self.resident:
                self._fill_cache()
            else:
                self.n = sum(len(self._load(u)["krow"]) for u in self.units)
        return self.n

    def epoch(self):
        """依次产出 GPU 上的块（块的顺序每轮随机）。"""
        if self.resident:
            self._fill_cache()
            for i in self.rng.permutation(len(self._cache)):
                yield self._cache[int(i)]
            return
        order = [self.units[int(i)] for i in self.rng.permutation(len(self.units))]
        q: Queue = Queue(maxsize=2)

        def worker():
            for u in order:
                q.put((u, self._load(u)))
            q.put(None)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        while True:
            it = q.get()
            if it is None:
                break
            u, d = it
            blk = _to_gpu(d, self.gkey)
            if getattr(self, "off_fn", None) is not None:
                blk["cbo"] = self._off[u].to(DEV, non_blocking=True)
            yield blk
        th.join()


def load_val(kind: str, years: list[int], gname: str) -> dict:
    d = PL.load_block(kind, [], years, None, val=True)
    return _to_gpu(d, "y3" if gname == "G3" else "y2")


# ------------------------------------------------------------------ 单批的输入、目标
def make_batch(kind: str, blk: dict, idx: torch.Tensor, level: str, leak: bool = False):
    """返回 (net 的输入元组, 目标 (N,16))，目标换成相对座位的顺序。"""
    b = {k: v[idx] for k, v in blk.items() if k != "y"}
    y = blk["y"][idx].float()
    if kind == "draw":
        n37 = F3.unpack_n37(b["n37p"])
        D = F3.prep_state(b, n37)
        s = F3.state_vec(D, level)
        if leak:
            s = torch.cat([s, N3._leak_feats(b["leak"])], dim=1)
        cidx = b["tile"].long()[:, None]
        f = F3.cand_feats(D, cidx, "L2" if level == "L2" else "L3")
        yy = FT.to_rel(y.reshape(-1, 4, 4), D["a"]).reshape(-1, 16)
        return (s, f, cidx), yy
    if kind == "ind":
        n37 = b["n"].float()
        D = F3.prep_state(b, n37)
        s = F3.state_vec(D, level)
        cidx = b["tile"].long()[:, None]
        f = F3.ind_cand_feats(D, b["inc"][:, None, :], cidx)
        yy = FT.to_rel(y.reshape(-1, 4, 4), D["a"]).reshape(-1, 16)
        return (s, f, cidx), yy
    x = FT.deal_ctx_features(b["ctx"])
    hf = F3.deal_hand_feats(b["hand"], b["mask"], b["kdeal"])
    perms = torch.arange(4, device=x.device)[None, :]
    return (x, hf, perms), y


def forward(net, inp):
    out = net(*inp)
    return out[:, 0]


@torch.no_grad()
def cb_offsets(net, blk: dict, level: str, leak: bool = False, bs: int = 8192) -> torch.Tensor:
    """冻结的类别分支在块里每个样本的实际候选上的输出 (n,16) float16（相对座位，与目标 yy 同一顺序）。
    训练时 候选头输出 + 这个偏移量 = 整个网络的输出，所以冻结的类别分支每个训练步都不必再前向。半精度算法与推断时一致。"""
    n = len(blk["y"])
    out = torch.empty(n, 16, dtype=torch.float16, device=DEV)
    was = net.training
    net.eval()
    for a in range(0, n, bs):
        idx = torch.arange(a, min(a + bs, n), device=DEV)
        (s, f, cidx), _ = make_batch("draw", blk, idx, level, leak)
        with torch.autocast("cuda", dtype=torch.float16):
            o = net.cb_out(s, f)
        out[a:a + len(idx)] = o[:, 0].to(torch.float16)
    net.train(was)
    return out


# ------------------------------------------------------------------ 摸牌项的完整修正项（37 个候选全算）
WRANK = (1.0, 2.0, 3.0, 4.0)       # 平均顺位的名次权重（同 common.METRICS["平均顺位"]）


def make_batch_full(blk: dict, idx: torch.Tensor, level: str, leak: bool = False):
    """摸牌节点：37 个候选全部给网络。返回 (网络输入, 概率 (N,37), 实际牌 (N,), 目标 (N,16) 相对座位)。"""
    b = {k: v[idx] for k, v in blk.items() if k != "y"}
    y = blk["y"][idx].float()
    n37 = F3.unpack_n37(b["n37p"])
    D = F3.prep_state(b, n37)
    s = F3.state_vec(D, level)
    if leak:
        s = torch.cat([s, N3._leak_feats(b["leak"])], dim=1)
    N = s.shape[0]
    cidx = torch.arange(37, device=s.device)[None, :].expand(N, 37)
    f = F3.cand_feats(D, cidx, "L2" if level == "L2" else "L3")
    p = n37 / n37.sum(1, keepdim=True)
    yy = FT.to_rel(y.reshape(-1, 4, 4), D["a"]).reshape(-1, 16)
    return (s, f, cidx), p, b["tile"].long(), yy


def make_batch_sampled(blk: dict, idx: torch.Tensor, level: str, nsamp: int, leak: bool = False):
    """摸牌节点：实际候选 + 按未见枚数抽出的 nsamp 个候选（有放回）。返回 (网络输入 (s, f, cidx)，cidx 为 (N,1+nsamp))、目标 (N,16) 相对座位。
    用于抽样版的直接损失：修正项 ≈ g(实际) − 平均 g(抽出的候选)，抽样带来的方差只让损失多一项 Var_p(g)/nsamp（使 g 的候选间差异缩小到 1/(1+1/nsamp)，之后 β 拟合会校准）。"""
    b = {k: v[idx] for k, v in blk.items() if k not in ("y", "cbo")}
    y = blk["y"][idx].float()
    n37 = F3.unpack_n37(b["n37p"])
    D = F3.prep_state(b, n37)
    s = F3.state_vec(D, level)
    if leak:
        s = torch.cat([s, N3._leak_feats(b["leak"])], dim=1)
    p = n37 / n37.sum(1, keepdim=True)
    cs = torch.multinomial(p, nsamp, replacement=True)
    cidx = torch.cat([b["tile"].long()[:, None], cs], dim=1)
    f = F3.cand_feats(D, cidx, "L2" if level == "L2" else "L3")
    yy = FT.to_rel(y.reshape(-1, 4, 4), D["a"]).reshape(-1, 16)
    return (s, f, cidx), yy


@torch.no_grad()
def cb_corrections(net, blk: dict, level: str, leak: bool = False, bs: int = 4096) -> torch.Tensor:
    """冻结的类别分支在块里每个样本上的修正项（即第 1 级的摸牌项）(n,16) float16：g_cb(实际类别) − Σ 概率 × g_cb(各类别)，相对座位。"""
    n = len(blk["y"])
    out = torch.empty(n, 16, dtype=torch.float16, device=DEV)
    was = net.training
    net.eval()
    for a in range(0, n, bs):
        idx = torch.arange(a, min(a + bs, n), device=DEV)
        (s, f, cidx), p, tile, _ = make_batch_full(blk, idx, level, leak)
        with torch.autocast("cuda", dtype=torch.float16):
            base = net.cb_table(s, f, tile)                                       # (N,12,16)
        cls = f[..., net.d_cand].long().clamp(0, 11)
        o = base.float().gather(1, cls[..., None].expand(-1, -1, 16))               # (N,37,16)
        bar = (p[:, :, None] * o).sum(1)
        out[a:a + len(idx)] = (o[torch.arange(len(idx), device=DEV), tile] - bar).to(torch.float16)
    net.train(was)
    return out


def forward_L(net, inp, p: torch.Tensor, tile: torch.Tensor) -> torch.Tensor:
    """修正项 L = g(实际) − Σ 概率 × g(各候选)，(N,16) 相对座位；网络半精度，概率加权求和单精度。"""
    with torch.autocast("cuda", dtype=torch.float16):
        out = net(*inp, need=tile)
    out = out.float()
    bar = (p[:, :, None] * out).sum(1)
    return out[torch.arange(out.shape[0], device=out.device), tile] - bar


def evaluate_gain(net, vblk: dict, level: str, leak: bool = False, bs: int = 2048, nmax: int | None = None) -> dict:
    """验证样本上摸牌项的方差缩减代理量（平均顺位尺度，每个 节点×座位）：
    gain = 2·E[u·L] − E[L²]（β = 1 时每个节点使小局效用方差下降的量，节点间的修正项互不相关，所以对节点求和即得整局的下降量）、
    gain_opt = E[u·L]² / E[L²]（β 取最优时的上界）、beta_opt = E[u·L] / E[L²]。
    proxy_ratio = 1 − 每局摸牌节点数(493) × gain / 1.25：对应整局平均顺位方差比的粗略估计（只用来比较不同的网络与选模型，正式数字来自评价期）。"""
    net.eval()
    n = len(vblk["y"]) if nmax is None else min(nmax, len(vblk["y"]))
    w = torch.tensor(WRANK, device=DEV)
    s_ul = s_ll = 0.0
    cnt = 0
    with torch.no_grad():
        for a in range(0, n, bs):
            idx = torch.arange(a, min(a + bs, n), device=DEV)
            inp, p, tile, yy = make_batch_full(vblk, idx, level, leak)
            L = forward_L(net, inp, p, tile)
            u = (yy.reshape(-1, 4, 4) * w).sum(-1)
            lw = (L.reshape(-1, 4, 4) * w).sum(-1)
            s_ul += float((u * lw).sum())
            s_ll += float((lw * lw).sum())
            cnt += u.numel()
    e_ul, e_ll = s_ul / cnt, s_ll / cnt
    gain = 2 * e_ul - e_ll
    return dict(gain=gain, gain_opt=e_ul * e_ul / e_ll if e_ll > 0 else 0.0, beta_opt=e_ul / e_ll if e_ll > 0 else 0.0,
                proxy_ratio=1.0 - 493.0 * gain / 1.25, rms_L=e_ll ** 0.5)


def evaluate(net, kind: str, vblk: dict, level: str, leak: bool = False, bs: int = 16384) -> tuple[float, float]:
    net.eval()
    n = len(vblk["y"])
    se = s0 = 0.0
    with torch.no_grad():
        for a in range(0, n, bs):
            idx = torch.arange(a, min(a + bs, n), device=DEV)
            inp, yy = make_batch(kind, vblk, idx, level, leak)
            with torch.autocast("cuda", dtype=torch.float16):
                out = forward(net, inp)
            se += float(((out.float() - yy) ** 2).sum())
            s0 += float((yy ** 2).sum())
    return se / (n * 16), s0 / (n * 16)


@torch.no_grad()
def _ema_update(ema_net, net, d: float) -> None:
    ep = list(ema_net.parameters())
    torch._foreach_mul_(ep, d)
    torch._foreach_add_(ep, [p.detach() for p in net.parameters()], alpha=1.0 - d)


def fit(net, kind: str, stream: Stream, vblk: dict, level: str, log, lr: float = 1e-3, batch: int = 8192,
        max_epochs: int = 30, patience: int = 3, lr_patience: int = 1, lr_factor: float = 0.5, min_lr_frac: float = 0.01,
        warmup: int = 1000, leak: bool = False, clip: float = 1.0, max_seconds: float | None = None, tag: str = "",
        loss_mode: str = "mse", select: str = "mse", weight_decay: float = 1e-5, ema: float = 0.0,
        eval0: bool = False, info: dict | None = None, use_offsets: bool = False, nsamp: int = 8) -> tuple:
    """返回 (最佳验证指标对应的 mse, R2, 每轮记录)。
    loss_mode：mse = 只算实际候选、对 G 值差做均方误差（总体最优解与 direct 相同）；direct = 37 个候选全算，损失是 (u − L)² 的均值（L 为修正项），
               网络只需要拟合候选之间的差异，不用再去拟合只与节点状态有关的均值部分（只对摸牌网络）。
    select：mse = 以验证 mse 做提前停止与学习率衰减；gain = 以验证样本上摸牌项的方差缩减量（β = 1）做（只对摸牌网络）。
    eval0：训练前先在验证样本上评价一次起点（类别分支用第 1 级的网络初始化、候选头输出层为 0 时，起点就是第 1 级的摸牌项），
           起点也算最佳模型的候选（之后没有任何一轮超过起点就保存起点）；起点的指标写进 info["baseline"]。
    use_offsets：类别分支冻结、其输出已由 Stream.set_offsets 预先算好（块里的键 cbo）：训练时只算候选头，损失里加上偏移量；验证仍是完整的网络。
    loss_mode = sampled（需要 use_offsets，块里的 cbo 是 cb_corrections 算出的第 1 级修正项）：损失 = (u − 第 1 级修正项 − (头(实际) − 平均 头(抽出的 nsamp 个候选)))² 的均值，
               头的状态项在差里抵消，梯度只针对候选之间的差异；选模型看验证的 gain_opt（最优 β 下的 gain）。
    ema：> 0 时另存一份参数的指数滑动平均（衰减系数 ema，开头用 (1+步)/(10+步) 预热），验证、选模型与最终保存的都是滑动平均后的参数。"""
    use_gain = kind == "draw" and (select == "gain" or loss_mode in ("direct", "sampled"))
    skip_mse = loss_mode in ("direct", "sampled")
    gkey = "val_gain_opt" if loss_mode == "sampled" else "val_gain"
    thr = 3e-6 if use_gain else 1e-6      # 改善的最小幅度（绝对值）：gain 约 1e-3 量级（0.3%），mse 约 1.5e-2
    ema_net = None
    if ema > 0:
        import copy
        ema_net = copy.deepcopy(net).eval()
        for q in ema_net.parameters():
            q.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=lr_factor, patience=lr_patience,
                                                           min_lr=lr * min_lr_frac, threshold=thr, threshold_mode="abs")
    scaler = torch.amp.GradScaler("cuda")
    best = (1e9, None, 0.0, 0.0)
    if eval0:
        ev0 = ema_net if ema_net is not None else net
        mse0_, mse00_ = evaluate(ev0, kind, vblk, level, leak)
        g0 = evaluate_gain(ev0, vblk, level, leak) if use_gain else None
        if info is not None:
            info["baseline"] = dict(val_mse=mse0_, val_r2=1.0 - mse0_ / mse00_, **(g0 or {}))
        log(f"{tag}{kind} 起点（训练前）: val mse {mse0_:.6f}, val R2 {1.0 - mse0_ / mse00_:.5f}"
            + (f", val gain {g0['gain']:.3e}，方差比代理值 {g0['proxy_ratio']:.4f}" if g0 else ""))
        best = (-(g0["gain_opt"] if loss_mode == "sampled" else g0["gain"]) if use_gain else mse0_,
                {k_: v.detach().clone() for k_, v in ev0.state_dict().items()}, 1.0 - mse0_ / mse00_, mse0_)
    bad = 0
    curve = []
    step = 0
    t_start = time.time()
    for ep in range(max_epochs):
        net.train()
        t0 = time.time()
        tot = torch.zeros((), device=DEV)
        nb = 0
        ns = 0
        for blk in stream.epoch():
            n = len(blk["y"])
            perm = torch.randperm(n, device=DEV)
            for a in range(0, n - batch + 1, batch):
                if step < warmup:
                    for g in opt.param_groups:
                        g["lr"] = lr * (step + 1) / warmup
                idx = perm[a:a + batch]
                if loss_mode == "direct":
                    inp, p, tile, yy = make_batch_full(blk, idx, level, leak)
                    L = forward_L(net, inp, p, tile)
                    loss = ((yy - L) ** 2).mean()
                elif loss_mode == "sampled":
                    inp, yy = make_batch_sampled(blk, idx, level, nsamp, leak)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = net.forward_head(*inp)
                    out = out.float()
                    Lh = out[:, 0] - out[:, 1:].mean(1)
                    loss = ((yy - blk["cbo"][idx].float() - Lh) ** 2).mean()
                else:
                    inp, yy = make_batch(kind, blk, idx, level, leak)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = net.forward_head(*inp)[:, 0] if use_offsets else forward(net, inp)
                    pred = out.float() + blk["cbo"][idx].float() if use_offsets else out.float()
                    loss = ((pred - yy) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                scaler.step(opt)
                scaler.update()
                if ema_net is not None:
                    _ema_update(ema_net, net, min(ema, (1.0 + step) / (10.0 + step)))
                tot += loss.detach()
                nb += 1
                step += 1
            ns += n
            del blk
        ev = ema_net if ema_net is not None else net
        mse, mse0 = evaluate(ev, kind, vblk, level, leak) if not skip_mse else (float("nan"), float("nan"))
        r2 = 1.0 - mse / mse0
        cur_lr = opt.param_groups[0]["lr"]
        rec = dict(epoch=ep + 1, train_loss=float(tot) / max(1, nb), val_mse=mse, val_mse_zero=mse0, val_r2=r2, lr=cur_lr, samples=ns)
        rec["train_mse"] = rec["train_loss"]
        if use_gain:
            gi = evaluate_gain(ev, vblk, level, leak)
            rec.update(val_gain=gi["gain"], val_gain_opt=gi["gain_opt"], val_beta_opt=gi["beta_opt"], val_proxy_ratio=gi["proxy_ratio"],
                       val_rms_L=gi["rms_L"])
        rec["seconds"] = time.time() - t0
        curve.append(rec)
        extra = ""
        if use_gain:
            extra = (f", val gain {rec['val_gain']:.3e}（上界 {rec['val_gain_opt']:.3e}，最优 β {rec['val_beta_opt']:.3f}），"
                     f"方差比代理值 {rec['val_proxy_ratio']:.4f}")
        log(f"{tag}{kind} epoch {ep + 1}/{max_epochs}: train loss {rec['train_loss']:.6f}, val mse {mse:.6f}, "
            f"val mse of zero prediction {mse0:.6f}, val R2 {r2:.5f}{extra}, lr {cur_lr:.2e}, {rec['seconds']:.0f} s")
        if use_gain:
            metric = -rec[gkey]
        else:
            metric = mse
        if metric < best[0]:
            improved = metric < best[0] - thr
            best = (metric, {k_: v.detach().clone() for k_, v in ev.state_dict().items()}, r2, mse)
            bad = 0 if improved else bad + 1
        else:
            bad += 1
        if eval0 and ep + 1 <= 2:
            bad = 0                       # 热启动：候选头从 0 开始，头两轮的指标可以低于起点（头里的噪声还没学掉），不计入提前停止的等待
        if step >= warmup:
            scheduler.step(metric)
        if bad >= patience:
            log(f"{tag}{kind}: 验证指标连续 {bad} 轮没有改善，提前停止")
            break
        if max_seconds is not None and time.time() - t_start > max_seconds:
            log(f"{tag}{kind}: 用时超过 {max_seconds:.0f} 秒的预算，停止")
            break
    net.load_state_dict(best[1])
    net.eval()
    return best[3], best[2], curve


# ------------------------------------------------------------------ 网络规格
SIZES = {
    # 摸牌网络的三档规模（躯干宽度、残差块数、候选头宽度、候选头残差块数）
    "small": dict(width=384, nblk=2, hc=128, hblk=1),
    "medium": dict(width=768, nblk=3, hc=256, hblk=2),
    "large": dict(width=1536, nblk=3, hc=384, hblk=2),
}


CLS_OF_SIZE = {"small": (256, 3), "medium": (512, 4), "large": (1024, 4)}      # 各档规模的类别分支（宽度，层数）


def build_net(kind: str, level: str, size: str = "medium", leak: bool = False, spec: dict | None = None, drop: float = 0.0,
              cls_width: int = 0, cls_depth: int = 4, cls_only: bool = False):
    """cls_width：0 = 不用类别分支；< 0 = 按规模档取默认值（CLS_OF_SIZE）；> 0 = 指定宽度（层数 cls_depth）。cls_only：只有类别分支的网络（学习曲线用）。"""
    if cls_only:
        assert kind == "draw" and cls_width > 0
        return N3.ClsNet3(cls_width, cls_depth, leak=leak)
    if kind == "deal":
        return N3.DealNet3(**(spec or dict(emb=128, width=512, nblk=3)), drop=drop)
    sp = dict(SIZES[size]) if spec is None else dict(spec)
    sp["drop"] = drop
    if kind == "draw":
        if cls_width < 0:
            cls_width, cls_depth = CLS_OF_SIZE[size]
        d_state = (F3.F_STATE_L2 if level == "L2" else F3.F_STATE_L3) + (5 if leak else 0)
        return N3.CandNet3(d_state, F3.F_CAND_CONT, cls_width=cls_width, cls_depth=cls_depth, **sp)
    return N3.CandNet3(F3.F_STATE_L3, F3.F_IND, **sp)


def curve_json(path, kind, net, stream_n, nv, gname, train_s, curve, extra: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dict(kind=kind, params=N3.count_params(net), n_train=stream_n, n_val=nv, G=gname, train_seconds=train_s,
                       curve=curve, **extra), f, ensure_ascii=False, indent=1)
