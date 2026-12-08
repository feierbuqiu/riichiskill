"""VAL-3a 第 2 级起：训练摸牌、指示牌、配牌网络（候选头 + 桌面状态躯干）。样本来自 31_pool.py 的样本池。

用法：run.sh 41_train3.py --level L2|L3|L4 --set main|rep --net draw|ind|deal|all [--size small|medium|large] [--frac 1.0]
                          [--out-level 名字] [--lr 1e-3] [--batch 8192] [--max-epochs 30] [--patience 3] [--seed 0] [--leak]
                          [--max-seconds 秒]
  --level 决定节点状态向量：L2 只用 ctx 特征 80 个，L3、L4 用全部桌面信息；
  --out-level 给定时网络存到 nets/<out-level>/<集合>/（学习曲线、集成成员用），默认与 --level 相同；
  --frac 摸牌样本的数据量比例（取池里 h16 < 阈值的嵌套子集，1.0 = 全部 18.6M 个，main）。
  --leak 摸牌网络额外看到“下一次摸牌”的信息（植入错误对照用，存成 draw_leak.pt）。
  --cls-init L1/main/draw.pt --cls-width 1024 --cls-depth 6 --cls-freeze：类别分支用第 1 级的摸牌网络初始化并冻结（热启动，见 progress/VAL-3a.txt）；
  --cls-only：只训练类别分支（学习曲线的数据量系列用）。
输出：nets/<级>/<集合>/<网络>.pt 与 <网络>_curve.json（每轮训练损失、验证损失、学习率、用时）。
"""
import argparse
import time

import torch

from riichiskill.luck2 import common as C
from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import train3 as T3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="L3", choices=["L2", "L3", "L4"])
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--net", default="draw")
    ap.add_argument("--size", default="medium", choices=list(T3.SIZES))
    ap.add_argument("--ind-size", default="small", choices=list(T3.SIZES))
    ap.add_argument("--deal-spec", default=None, help="配牌网络规格 嵌入x宽度x块数，例如 192x768x4（默认 128x512x3）")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--out-level", default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr-patience", type=int, default=1)
    ap.add_argument("--loss", default="mse", choices=["mse", "direct", "sampled"],
                    help="mse：只算实际候选的均方误差；direct：37 个候选全算，损失为 (u − 修正项)² 的均值（仅摸牌网络）；"
                         "sampled：实际候选 + 抽出的 --nsamp 个候选，损失为 (u − 第 1 级修正项 − 头的修正项)² 的均值（需要 --cls-init 与 --cls-freeze）")
    ap.add_argument("--nsamp", type=int, default=8, help="--loss sampled 时每个节点抽出的候选个数")
    ap.add_argument("--select", default="mse", choices=["mse", "gain"],
                    help="提前停止与学习率衰减看验证 mse，还是看验证样本上摸牌项的方差缩减量（仅摸牌网络；direct 时恒为后者）")
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--drop", type=float, default=0.0, help="残差块里的 dropout 比例")
    ap.add_argument("--cls-width", type=int, default=0,
                    help="摸牌网络的类别分支宽度：0 = 不用；-1 = 按规模档的默认值（small 256×3、medium 512×4、large 1024×4）；"
                         "正数 = 指定宽度（层数见 --cls-depth）。类别分支是 VAL-2 式的 12 类小网络，输出与候选头相加")
    ap.add_argument("--cls-depth", type=int, default=4, help="类别分支的层数（--cls-width 为正数时有效）")
    ap.add_argument("--cls-init", default=None,
                    help="用已训练好的第 1 级摸牌网络（VAL-2 式 CandNet，宽度与层数须与类别分支相同）初始化类别分支：给 nets 下的相对路径，"
                         "如 L1/main/draw.pt；候选头输出层初值为 0，所以训练一开始的摸牌项就等于第 1 级的摸牌项")
    ap.add_argument("--cls-freeze", action="store_true",
                    help="冻结类别分支的参数（只训练候选头）；与 --cls-init 同用时，类别分支在每个训练样本上的输出只算一次（偏移量），训练只算候选头")
    ap.add_argument("--cls-only", action="store_true",
                    help="只训练类别分支（VAL-2 式 12 类网络，--cls-width/--cls-depth 给规格；不带候选头）：学习曲线里用它在不同数据量上训练类别分支，"
                         "存成 nets/<级>/<集合>/cb.pt（VAL-2 格式，可作 --cls-init）")
    ap.add_argument("--ema", type=float, default=0.0, help="参数滑动平均的衰减系数（0 = 不用），验证与保存的是滑动平均后的参数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--leak", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    years, gname = list(cfg["train"]), cfg["G"]
    out_level = a.out_level or a.level
    kinds = ["draw", "ind", "deal"] if a.net == "all" else a.net.split(",")
    deal_spec = None
    if a.deal_spec:
        e, w, nb = (int(x) for x in a.deal_spec.split("x"))
        deal_spec = dict(emb=e, width=w, nblk=nb)
    log = lambda m: C.note(m, progress=False)
    for kind in kinds:
        torch.manual_seed(a.seed)
        t0 = time.time()
        stream = T3.Stream(kind, years, gname, frac=a.frac, seed=a.seed)
        vblk = T3.load_val(kind, years, gname)
        n = stream.count()
        nv = len(vblk["y"])
        log(f"{out_level} {a.set}/{kind}: 训练样本 {n}（数据量比例 {a.frac}），验证样本 {nv}，G 模型 {gname}，载入用时 {time.time() - t0:.0f} 秒")
        size = a.size if kind == "draw" else a.ind_size
        level_for_state = a.level
        net = T3.build_net(kind, level_for_state, size, leak=a.leak and kind == "draw",
                           spec=deal_spec if kind == "deal" else None, drop=a.drop,
                           cls_width=a.cls_width, cls_depth=a.cls_depth, cls_only=a.cls_only and kind == "draw").to(T3.DEV)
        if a.cls_init and kind == "draw":
            from riichiskill.luck2 import nets as NT
            old = NT.load_net(str(C.run_dir("nets") / a.cls_init), "cpu")
            assert net.cb is not None and (old.fc, old.fk, old.width, old.depth) == (net.cb.fc, net.cb.fk, net.cb.width, net.cb.depth),                 f"类别分支规格 {net.cb.spec() if net.cb is not None else None} 与 {a.cls_init} 的 {old.spec()} 不一致"
            net.cb.load_state_dict(old.state_dict())
            net.to(T3.DEV)
            log(f"{out_level} {a.set}/{kind}: 类别分支用 {a.cls_init} 初始化" + ("，并冻结" if a.cls_freeze else ""))
        if a.cls_freeze and kind == "draw":
            for q in net.cb.parameters():
                q.requires_grad_(False)
        use_off = bool(a.cls_init) and a.cls_freeze and kind == "draw"
        if a.loss == "sampled":
            assert use_off and kind == "draw", "--loss sampled 需要 --cls-init 与 --cls-freeze"
        if use_off:
            t_off = time.time()
            if a.loss == "sampled":
                stream.set_offsets(lambda blk: T3.cb_corrections(net, blk, level_for_state, a.leak))
            else:
                stream.set_offsets(lambda blk: T3.cb_offsets(net, blk, level_for_state, a.leak))
            log(f"{out_level} {a.set}/{kind}: 冻结的类别分支的{'修正项' if a.loss == 'sampled' else '输出'}已对全部训练样本算好（偏移量），用时 {time.time() - t_off:.0f} 秒")
        n_par = N3.count_params(net)
        n_train_par = sum(q.numel() for q in net.parameters() if q.requires_grad)
        log(f"{out_level} {a.set}/{kind}: 网络规格 {net.spec()}，参数 {n_par}（可训练 {n_train_par}）")
        t1 = time.time()
        warm = min(1000, max(50, n // a.batch // 2))          # 预热步数：不超过半个轮次，样本少时不会让整个训练都在预热里
        info = {}
        mse, r2, curve = T3.fit(net, kind, stream, vblk, level_for_state, log, lr=a.lr, batch=a.batch, max_epochs=a.max_epochs,
                                patience=a.patience, lr_patience=a.lr_patience, warmup=warm, leak=a.leak and kind == "draw",
                                max_seconds=a.max_seconds, tag=f"{out_level} {a.set}/",
                                loss_mode=a.loss if kind == "draw" else "mse", select=a.select if kind == "draw" else "mse",
                                weight_decay=a.wd, ema=a.ema, eval0=bool(a.cls_init) and kind == "draw", info=info, use_offsets=use_off, nsamp=a.nsamp)
        train_s = time.time() - t1
        name = f"{kind}{'_leak' if (a.leak and kind == 'draw') else ''}"
        d = C.run_dir("nets", out_level, a.set)
        N3.save_net3(net, str(d / f"{name}.pt"),
                     extra=dict(set=a.set, G=gname, years=years, val_mse=mse, val_r2=r2, n_train=n, epochs=len(curve), params=n_par,
                                train_seconds=train_s, level=a.level, frac=a.frac, size=size, lr=a.lr, batch=a.batch, seed=a.seed,
                                loss=a.loss, select=a.select, wd=a.wd, drop=a.drop, ema=a.ema, cls_width=a.cls_width))
        if a.cls_only and kind == "draw":
            from riichiskill.luck2 import nets as NT
            NT.save_net(net.cb, str(d / "cb.pt"), extra=dict(set=a.set, G=gname, years=years, val_mse=mse, val_r2=r2, n_train=n, frac=a.frac))
        T3.curve_json(d / f"{name}_curve.json", kind, net, n, nv, gname, train_s, curve,
                      dict(set=a.set, level=a.level, frac=a.frac, size=size, lr=a.lr, batch=a.batch, seed=a.seed, spec=net.spec(),
                           loss=a.loss, select=a.select, wd=a.wd, drop=a.drop, ema=a.ema, lr_patience=a.lr_patience,
                           patience=a.patience, cls_width=a.cls_width, cls_init=a.cls_init, cls_freeze=a.cls_freeze,
                           baseline=info.get("baseline"), params_trainable=n_train_par))
        C.note(f"{out_level} {a.set}/{kind}: 保存 {name}.pt，最佳验证 mse {mse:.6f}，R2 {r2:.5f}，训练 {len(curve)} 轮，"
            f"训练用时 {train_s:.0f} 秒，总用时 {time.time() - t0:.0f} 秒")
        del stream, vblk
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
