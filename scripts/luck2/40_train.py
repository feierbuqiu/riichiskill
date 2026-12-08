"""VAL-3a 第 0、1 级（VAL-2 的特征）：训练三个估值网络（摸牌 draw、指示牌 ind、配牌 deal）。

用法：run.sh 40_train.py --level L0|L1 --set main|rep --net draw|ind|deal|all [--epochs 4] [--batch 8192] [--lr 2e-3]
                         [--variant base|leak] [--max-samples N]
                         [--cfg draw=1024x6,ind=512x4,deal=512x4] [--sched onecycle|plateau] [--max-epochs 30] [--patience 3]
  第 0 级：onecycle 学习率、固定 4 轮（原样重跑 VAL-2）。
  第 1 级：--sched plateau：线性预热，之后验证损失连续 --lr-patience 轮不降就把学习率减半，连续 --patience 轮不降就提前停止，
           取验证损失最低的那一轮的参数；每轮的训练损失、验证损失、学习率、用时写进 nets/<级>/<集合>/<网络>_curve.json。
训练样本：samples/train_<年>.npz（训练期、非验证集对局）；验证：samples/val_<年>.npz（同样年份、验证集对局）。
目标：小局结束时的 G 值减去小局开局时的 G 值（G 值表按集合取 G3 或 G2），换成相对参照座位的顺序。
输出：runs/luck_big/nets/<级>/<集合>/<网络>[_leak].pt 和日志里的验证 R²。
variant=leak：摸牌网络额外看到“下一次摸牌的牌是否在下一位摸牌者的有效进张里、下一位摸牌者的相对座位”（植入错误的对照用，正常结果里不用）。
variant=leaknow：摸牌网络额外看到“这一次要摸的牌的类别”（12 类的独热；植入错误的另一种读法：把“下一张牌”直接当特征）。
"""
import argparse
import json
import time

import numpy as np
import torch

from riichiskill.luck2 import common as C
from riichiskill.luck2 import feat as FT
from riichiskill.luck2 import gtab as GT
from riichiskill.luck2 import kernel as K
from riichiskill.luck2 import nets as NT

DEV = "cuda"


def load_year(path, which):
    z = np.load(path)
    return {k: z[k] for k in z.files if k.startswith(which)}


def targets(year, gname, krow):
    g = GT.g_tables(year, gname)
    return (g["m_end"][krow].astype(np.float32) - g["m_start"][krow].astype(np.float32))


def leak_feats(leak: torch.Tensor) -> torch.Tensor:
    """(N,2) int8 → (N,5)：标记、下一位摸牌者的相对座位 one-hot（相对于当前摸牌者）。"""
    l = leak.long()
    oh = torch.nn.functional.one_hot(l[:, 1].clamp(0, 3), 4).float()
    return torch.cat([l[:, :1].float(), oh], dim=1)


def build(kind, years, gname, tag, variant, max_samples=None):
    ctxs, extra, tgt = [], [], []
    for y in years:
        z = np.load(C.run_dir("samples") / f"{tag}_{y}.npz")
        if kind == "draw":
            ctx, krow = z["d_ctx"], z["d_krow"]
            ex = [z["d_act"], z["d_leak"]]
        elif kind == "ind":
            ctx, krow = z["i_ctx"], z["i_krow"]
            ex = [z["i_inc"]]
        else:
            ctx, krow = z["l_ctx"], z["l_krow"]
            ex = [z["l_kdeal"]]
        u = targets(y, gname, krow)
        ctxs.append(ctx)
        extra.append(ex)
        tgt.append(u.reshape(len(u), 16).astype(np.float16))
    n = sum(len(c) for c in ctxs)
    if max_samples is not None and n > max_samples:
        frac = max_samples / n
        rng = np.random.default_rng(5)
        keep = [rng.random(len(c)) < frac for c in ctxs]
        ctxs = [c[k] for c, k in zip(ctxs, keep)]
        extra = [[e[k] for e in ex] for ex, k in zip(extra, keep)]
        tgt = [t[k] for t, k in zip(tgt, keep)]
    ctx = torch.cat([torch.from_numpy(c) for c in ctxs]).to(DEV)
    ex = [torch.cat([torch.from_numpy(e[i]) for e in extra]).to(DEV) for i in range(len(extra[0]))]
    y = torch.cat([torch.from_numpy(t) for t in tgt]).to(DEV)
    return ctx, ex, y


def make_getbatch(kind, ctx, ex, y, variant):
    ktab = torch.as_tensor(FT.CLS_TABLE, device=DEV)

    def get(idx):
        c = ctx[idx]
        if kind == "draw":
            x = FT.ctx_features(c)
            if variant == "leak":
                x = torch.cat([x, leak_feats(ex[1][idx])], dim=1)
            elif variant == "leaknow":
                x = torch.cat([x, torch.nn.functional.one_hot(ex[0][idx].long(), K.N_CLS).float()], dim=1)
            k = ktab[ex[0][idx].long()][:, None, :]
            a = c[:, K.C_SEAT].long().clamp(0, 3)
        elif kind == "ind":
            x = FT.ctx_features(c)
            a = c[:, K.C_SEAT].long().clamp(0, 3)
            k = FT.ind_cands(ex[0][idx][:, None, :], a)
        else:
            x = FT.deal_ctx_features(c)
            hf = FT.hand_features(ex[0][idx])
            k = hf.reshape(-1, 1, FT.FK_DEAL)
            a = torch.zeros(len(idx), dtype=torch.long, device=DEV)
        yy = FT.to_rel(y[idx].float().reshape(-1, 4, 4), a).reshape(-1, 16)
        return x, k, yy
    return get


def fit(kind, net, get, n, getv, nv, epochs, batch, lr, log, sched="onecycle", patience=3, lr_patience=1,
        lr_factor=0.5, min_lr_frac=0.01, warmup=1000):
    """返回 (最佳验证 mse, 最佳验证 R2, 每轮记录列表)。sched = onecycle：固定 epochs 轮；plateau：最多 epochs 轮，带学习率减半与提前停止。"""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    spe = n // batch
    if sched == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * spe, pct_start=0.1)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=lr_factor, patience=lr_patience,
                                                               min_lr=lr * min_lr_frac)
    scaler = torch.amp.GradScaler("cuda")
    best = (1e9, None, 0.0)
    bad = 0
    curve = []
    step = 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        t0 = time.time()
        tot = torch.zeros((), device=DEV)
        for b in range(spe):
            if sched == "plateau" and step < warmup:
                for g in opt.param_groups:
                    g["lr"] = lr * (step + 1) / warmup
            idx = perm[b * batch:(b + 1) * batch]
            x, k, yy = get(idx)
            with torch.autocast("cuda", dtype=torch.float16):
                out = net(x, k)[:, 0]
            loss = ((out.float() - yy) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched == "onecycle":
                scheduler.step()
            tot += loss.detach()
            step += 1
        net.eval()
        with torch.no_grad():
            se, s0 = 0.0, 0.0
            for b in range(0, nv, 65536):
                idx = torch.arange(b, min(b + 65536, nv), device=DEV)
                x, k, yy = getv(idx)
                out = net(x, k)[:, 0].float()
                se += float(((out - yy) ** 2).sum())
                s0 += float((yy ** 2).sum())
        mse, mse0 = se / (nv * 16), s0 / (nv * 16)
        r2 = 1.0 - mse / mse0
        cur_lr = opt.param_groups[0]["lr"]
        rec = dict(epoch=ep + 1, train_mse=float(tot) / max(1, spe), val_mse=mse, val_mse_zero=mse0, val_r2=r2, lr=cur_lr,
                   seconds=time.time() - t0)
        curve.append(rec)
        log(f"{kind} epoch {ep + 1}/{epochs}: train mse {rec['train_mse']:.6f}, val mse {mse:.6f}, "
            f"val mse of zero prediction {mse0:.6f}, val R2 {r2:.5f}, lr {cur_lr:.2e}, {rec['seconds']:.0f} s")
        if mse < best[0] - 1e-9:
            best = (mse, {k_: v.detach().clone() for k_, v in net.state_dict().items()}, r2)
            bad = 0
        else:
            bad += 1
        if sched == "plateau":
            if step >= warmup:
                scheduler.step(mse)
            if bad >= patience:
                log(f"{kind}: 验证损失连续 {bad} 轮没有下降，提前停止")
                break
    net.load_state_dict(best[1])
    net.eval()
    return best[0], best[2], curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L0")
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--net", default="all")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--cfg", default=None, help="逐网络的宽×深，例如 draw=1024x6,ind=512x4,deal=512x4（覆盖 --width/--depth）")
    ap.add_argument("--sched", default="onecycle", choices=["onecycle", "plateau"])
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr-patience", type=int, default=1)
    ap.add_argument("--variant", default="base", choices=["base", "leak", "leaknow"])
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    years, gname = list(cfg["train"]), cfg["G"]
    kinds = ["draw", "ind", "deal"] if a.net == "all" else [a.net]
    torch.manual_seed(a.seed)
    log = lambda m: C.note(m, progress=False)
    for kind in kinds:
        t0 = time.time()
        ctx, ex, y = build(kind, years, gname, "train", a.variant, a.max_samples)
        vctx, vex, vy = build(kind, years, gname, "val", a.variant, None)
        n, nv = len(ctx), len(vctx)
        log(f"{a.set}/{kind}: 训练样本 {n}，验证样本 {nv}，G 模型 {gname}，载入用时 {time.time() - t0:.0f} 秒")
        get = make_getbatch(kind, ctx, ex, y, a.variant)
        getv = make_getbatch(kind, vctx, vex, vy, a.variant)
        fk = dict(draw=FT.FK_DRAW, ind=FT.FK_IND, deal=FT.FK_DEAL)[kind]
        fc = FT.FC + (5 if (kind == "draw" and a.variant == "leak") else 12 if (kind == "draw" and a.variant == "leaknow") else 0)
        width, depth = a.width, a.depth
        if a.cfg:
            d = dict(item.split("=") for item in a.cfg.split(","))
            if kind in d:
                width, depth = (int(v) for v in d[kind].split("x"))
        net = NT.CandNet(fc, fk, width, depth).to(DEV)
        n_par = sum(p.numel() for p in net.parameters())
        log(f"{a.set}/{kind}: 网络 宽 {width} 深 {depth}，参数 {n_par}，学习率调度 {a.sched}")
        t1 = time.time()
        epochs = a.epochs if a.sched == "onecycle" else a.max_epochs
        mse, r2, curve = fit(kind, net, get, n, getv, nv, epochs, a.batch, a.lr, log, sched=a.sched, patience=a.patience,
                             lr_patience=a.lr_patience)
        train_s = time.time() - t1
        name = f"{kind}{'' if a.variant == 'base' else '_' + a.variant}.pt"
        NT.save_net(net, str(C.run_dir("nets", a.level, a.set) / name),
                    extra=dict(set=a.set, G=gname, years=years, val_mse=mse, val_r2=r2, n_train=n, epochs=len(curve),
                               params=n_par, train_seconds=train_s, sched=a.sched, lr=a.lr, batch=a.batch, curve=curve))
        with open(C.run_dir("nets", a.level, a.set) / f"{name[:-3]}_curve.json", "w", encoding="utf-8") as f:
            json.dump(dict(kind=kind, set=a.set, width=width, depth=depth, params=n_par, n_train=n, n_val=nv, G=gname,
                           train_seconds=train_s, sched=a.sched, lr=a.lr, batch=a.batch, curve=curve), f, ensure_ascii=False, indent=1)
        C.note(f"{a.level} {a.set}/{kind}: 保存 {name}，最佳验证 mse {mse:.6f}，R2 {r2:.5f}，训练 {len(curve)} 轮，训练用时 {train_s:.0f} 秒，总用时 {time.time() - t0:.0f} 秒")
        del ctx, ex, y, vctx, vex, vy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
