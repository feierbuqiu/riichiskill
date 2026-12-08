"""估值函数的装载：VAL-3a 的最终模型（第 5 级，L5）原样取用，或换上微调过的网络。

最终模型 L5（~/riichiskill/runs/luck_big/nets/L5/main/）：摸牌 = 类别分支网络 ClsNet3（1024×6，节点状态向量 L2，draw.pt），
指示牌 = 第 1 级的旧式 CandNet（ind.pt），配牌 = 第 4 级配方 B 的 DealNet3（deal.pt）。读取只用显式路径，不经过 luck2.common.run_dir
（那个函数会在 ~/riichiskill/runs/luck_big/ 下建目录，本任务对那里只读）。
"""
from __future__ import annotations

from pathlib import Path

import torch

from riichiskill.luck2 import net3 as N3
from riichiskill.luck2 import nets as NT

from . import common as C

L5_DIR = C.TENHOU_NETS / "L5" / "main"


def _load_any(path: str, device: str):
    d = torch.load(path, map_location="cpu", weights_only=False)
    if "cls" in d:
        return N3.load_net3(path, device), True
    return NT.load_net(path, device), False


def load_vf(draw_path: str | Path | None = None, ind_path: str | Path | None = None, deal_path: str | Path | None = None,
            draw_state: str = "L2", leak: bool = False, device: str = "cuda") -> N3.ValueFunction3:
    """路径缺省取 L5 的三个网络。leak=True（植入错误“看到下一次摸牌”）时摸牌网络取 L5 目录里的 draw_leak.pt。"""
    if draw_path is None:
        draw_path = L5_DIR / ("draw_leak.pt" if leak else "draw.pt")
    ind_path = ind_path or (L5_DIR / "ind.pt")
    deal_path = deal_path or (L5_DIR / "deal.pt")
    draw = N3.load_net3(str(draw_path), device)
    ind, ind_new = _load_any(str(ind_path), device)
    deal, deal_new = _load_any(str(deal_path), device)
    old = NT.ValueFunction(None, ind if not ind_new else None, deal if not deal_new else None, device, half=True)
    return N3.ValueFunction3(draw, ind, deal, level=draw_state, ind_new=ind_new, deal_new=deal_new, leak=leak, device=device, old=old)


# ---------------------------------------------------------------- 交叉拟合检查
def net_train_fold(path: str | Path) -> int | None:
    """网络文件里记录的训练折（微调网络有，天凤的网络没有）。"""
    d = torch.load(str(path), map_location="cpu", weights_only=False)
    return (d.get("extra") or {}).get("train_fold")


def check_crossfit(paths: list, eval_folds: set[int]) -> dict:
    """任何一个对局的修正项都不许用训练过它的网络来算：
      * 天凤的网络（路径在 TENHOU_NETS 之下）从没见过雀魂的对局，可以用在任何折；
      * 其他网络必须记录 train_fold，并且 train_fold 不在被评价的对局的折里。
    返回 {路径: train_fold}；违反时抛出 RuntimeError。"""
    out = {}
    for p in paths:
        p = Path(p)
        try:
            is_tenhou = C.TENHOU_NETS in p.resolve().parents
        except OSError:
            is_tenhou = False
        f = None if is_tenhou else net_train_fold(p)
        out[str(p)] = f
        if is_tenhou:
            continue
        if f is None:
            raise RuntimeError(f"{p} 不是天凤的网络，也没有记录 train_fold：不能用来评价雀魂对局")
        if int(f) in eval_folds:
            raise RuntimeError(f"{p} 是在折 {f} 上训练的网络，不能用在折 {sorted(eval_folds)} 的对局上（交叉拟合）")
    return out
