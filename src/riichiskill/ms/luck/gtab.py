"""雀魂 A 通道每个（房间，年份）的 G 值表与素点变动表（微调网络的训练目标）。

G 值表：每个小局行 m_start = G3(小局开头状态)（座位 × 名次概率，G3 是天凤上训练的对局结果模型，原样取用），
        m_end = 下一局开头的 G3；每个对局的最后一个小局取真实终局名次的独热。小局效用 u = m_end − m_start（行和列和为 0）。
素点变动表 dpts：每个小局行、每个座位在这一局里的点数变动（千点）= 下一局开头的点数 − 这一局开头的点数；最后一局取（终局点数 − 这一局开头点数）。
        一个对局里 dpts 的合计 = (终局点数 − 25000)/1000，所以素点部分也是各局之和；素点头学习的目标就是各局的 dpts（相对座位的顺序）。
"""
from __future__ import annotations

import numpy as np

from riichiskill.luck2 import gtab as GT
from riichiskill.value.features import make_states

from . import common as C
from . import data as D


def _states(yc) -> tuple[np.ndarray, np.ndarray]:
    ks = D.kyoku_state_arrays(yc)
    pts = np.stack([ks[f"score{i}"] for i in range(4)], axis=1)
    X = make_states(ks["bakaze"], ks["kyoku"], ks["honba"], ks["kyotaku"], ks["oya"], pts)
    return X, pts


def g_tables(room: str, year: int, force: bool = False, device: str = "cuda") -> dict:
    p = C.run_dir("gtab") / f"G3_{C.ry_name(room, year)}.npz"
    if p.exists() and not force:
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}
    yc = D.room_cache(room, year)
    gt = D.game_table(room, year)
    X, pts = _states(yc)
    m_start = GT.g_of_states("G3", X, device=device)
    n = len(X)
    m_end = np.empty_like(m_start)
    m_end[:-1] = m_start[1:]
    klo, khi = gt["klo"].astype(np.int64), gt["khi"].astype(np.int64)
    has = khi > klo
    last = (khi - 1)[has]
    m_end[last] = GT.terminal_matrix(gt["ranks"][has].astype(np.int64))
    dpts = np.zeros((n, 4), np.float32)
    dpts[:-1] = (pts[1:] - pts[:-1]) / 1000.0
    fin = gt["pts"][has].astype(np.float64)
    dpts[last] = ((fin - pts[last]) / 1000.0).astype(np.float32)
    out = dict(m_start=m_start, m_end=m_end, dpts=dpts)
    tmp = p.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(p)
    return out
