"""G 的训练：小型多层感知机，显卡上 FP16 自动混合精度，softmax 与损失用 FP32。

训练数据整个放在显卡上（X: (N, 8) float32，y: (N,) int8）；每一步随机取一个批量，在显卡上现算特征（features.build_features），
前向用 FP16 autocast，logits 转 float32 后做交叉熵；AdamW，线性预热加余弦退火。验证用 FP32 前向，与 numpy 推理路径同一精度。
"""
from __future__ import annotations

import math
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .features import FEATURE_GROUPS, FeatureSpec, build_features
from .grp import GRP
from .perms import N_PERM


@dataclass
class TrainConfig:
    width: int = 256
    depth: int = 3                 # 隐层个数；另有一个输出层（24 维）
    groups: tuple = FEATURE_GROUPS
    round_clip: int = 11
    epochs: int = 8
    batch: int = 16384
    lr: float = 3e-3
    weight_decay: float = 0.0
    warmup_steps: int = 200
    lr_final_frac: float = 0.01
    seed: int = 0
    amp: bool = True
    ema: float = 0.0               # >0 时对权重做指数滑动平均（衰减系数），验证与保存用平均后的权重

    def spec(self) -> FeatureSpec:
        return FeatureSpec(tuple(self.groups), self.round_clip)

    def to_json(self) -> dict:
        d = asdict(self)
        d["groups"] = list(self.groups)
        return d


@dataclass
class FitResult:
    layers: list
    history: list = field(default_factory=list)
    val_nll: float = float("nan")
    val_losses: np.ndarray | None = None
    seconds: float = 0.0
    samples_per_second: float = 0.0
    gpu: dict = field(default_factory=dict)
    peak_mem_gb: float = 0.0


class GpuMonitor:
    """后台线程每 interval 秒用 nvidia-smi 读一次显卡占用与显存（只在训练期间用，开销很小）。"""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.util: list = []
        self.mem: list = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                u, m = out.stdout.strip().split("\n")[0].split(",")
                self.util.append(float(u))
                self.mem.append(float(m))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=5)

    def summary(self) -> dict:
        if not self.util:
            return {}
        u = np.array(self.util)
        return dict(util_mean=float(u.mean()), util_median=float(np.median(u)), util_max=float(u.max()),
                    mem_used_max_mib=float(max(self.mem)), samples=len(u))


def build_mlp(in_dim: int, width: int, depth: int):
    import torch

    mods = []
    d = in_dim
    for _ in range(depth):
        mods += [torch.nn.Linear(d, width), torch.nn.SiLU()]
        d = width
    mods.append(torch.nn.Linear(d, N_PERM))
    return torch.nn.Sequential(*mods)


def export_layers(model) -> list:
    import torch

    layers = []
    for m in model:
        if isinstance(m, torch.nn.Linear):
            layers.append((m.weight.detach().float().cpu().numpy().copy(), m.bias.detach().float().cpu().numpy().copy()))
    return layers


def eval_losses(model, spec: FeatureSpec, X, y, chunk: int = 1 << 18):
    """FP32 前向，返回逐样本的负对数似然（float32 numpy）。X、y 可以是显卡张量。"""
    import torch

    out = []
    model.eval()
    with torch.no_grad():
        for a in range(0, X.shape[0], chunk):
            f = build_features(X[a:a + chunk], spec)
            lg = model(f).float()
            lp = torch.log_softmax(lg, dim=-1)
            out.append((-lp.gather(1, y[a:a + chunk].long()[:, None])[:, 0]).float())
    model.train()
    return torch.cat(out)


def fit(cfg: TrainConfig, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, device: str = "cuda",
        log=print, monitor: bool = True) -> FitResult:
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    spec = cfg.spec()
    Xg = torch.from_numpy(Xtr).to(dev)
    yg = torch.from_numpy(ytr).to(dev)
    Xv = torch.from_numpy(Xva).to(dev)
    yv = torch.from_numpy(yva).to(dev)
    model = build_mlp(spec.dim, cfg.width, cfg.depth).to(dev)
    use_amp = cfg.amp and dev.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(dev.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema_model = None
    if cfg.ema > 0:
        import copy
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
    n = Xg.shape[0]
    B = cfg.batch
    spe = n // B
    total = spe * cfg.epochs

    def lr_at(step: int) -> float:
        if step < cfg.warmup_steps:
            return cfg.lr * (step + 1) / cfg.warmup_steps
        t = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
        return cfg.lr * (cfg.lr_final_frac + (1 - cfg.lr_final_frac) * 0.5 * (1 + math.cos(math.pi * t)))

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    hist = []
    step = 0
    mon = GpuMonitor() if (monitor and dev.type == "cuda") else None
    t_start = time.time()
    if mon:
        mon.__enter__()
    try:
        for ep in range(cfg.epochs):
            t_ep = time.time()
            perm = torch.randperm(n, device=dev)
            acc = torch.zeros((), device=dev, dtype=torch.float64)
            for it in range(spe):
                idx = perm[it * B:(it + 1) * B]
                x = Xg[idx]
                t = yg[idx].long()
                feats = build_features(x, spec)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(feats)
                loss = F.cross_entropy(logits.float(), t)
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if ema_model is not None:
                    with torch.no_grad():
                        d = min(cfg.ema, (1 + step) / (10 + step))
                        torch._foreach_mul_(list(ema_model.parameters()), d)
                        torch._foreach_add_(list(ema_model.parameters()), list(model.parameters()), alpha=1 - d)
                acc += loss.detach().double()
                step += 1
            ev_model = ema_model if ema_model is not None else model
            vl = eval_losses(ev_model, spec, Xv, yv)
            vnll = float(vl.double().mean())
            tr = float(acc / spe)
            sec = time.time() - t_ep
            hist.append(dict(epoch=ep + 1, train_loss=tr, val_nll=vnll, seconds=sec, lr=lr_at(step - 1)))
            log(f"  第 {ep + 1}/{cfg.epochs} 轮：训练损失 {tr:.5f}，验证 {vnll:.5f}，{sec:.1f} 秒"
                f"（{spe * B / sec / 1e6:.2f} 百万样本/秒）")
    finally:
        if mon:
            mon.__exit__()
    total_sec = time.time() - t_start
    ev_model = ema_model if ema_model is not None else model
    vl = eval_losses(ev_model, spec, Xv, yv)
    peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else 0.0
    res = FitResult(layers=export_layers(ev_model), history=hist, val_nll=float(vl.double().mean()),
                    val_losses=vl.cpu().numpy(), seconds=total_sec,
                    samples_per_second=spe * B * cfg.epochs / total_sec, gpu=(mon.summary() if mon else {}),
                    peak_mem_gb=peak)
    del Xg, yg, Xv, yv, model, opt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def to_grp(name: str, cfg: TrainConfig, res: FitResult, meta: dict | None = None) -> GRP:
    m = dict(meta or {})
    m.update(train_config=cfg.to_json(), val_nll=res.val_nll, train_seconds=res.seconds,
             train_samples_per_second=res.samples_per_second, history=res.history)
    return GRP(name, res.layers, cfg.spec(), m)
