"""IND-1c：留出块检验（不挪位置）。替换第二版的奇偶拆半检验。

第二版的奇偶拆半：只给模型“奇数位置的半庄”，把它们当成前一半位置的连续记录——位置和时间尺度都被挪动（人群平均路径取在前一半位置，相关长度折半），
检验结果里 z 的均值随 N 增大到 +0.25 以上。
这里改成不挪位置：
  账号前 N 个半庄切成块（前 100 个半庄每 25 个一块，之后每 100 个一块），留出一半的块（隔一块留一块），其余块留在它们真实的位置上给模型；
  对象 = 留出块期间的平均真实水平（按块长加权，用 ('w', 权重) 目标），结果 = 留出块里半庄的实际平均修正后成绩；
  预测方差 = 后验方差 + (1 + f) s²(水平) ÷ 留出块的半庄数。
变体 0 留出的块序号（从 0 起）：1、3（两个 25 个半庄的块），4、6、8、…（隔一个的 100 个半庄的块）；变体 1 留出其余的块（互补）。
两个变体合起来每个块都被留出过一次。
"""
from __future__ import annotations

import numpy as np

from . import struct_eval as SE

Z80 = 1.2815515655446004
Z95 = 1.959963984540054


def held_mask(J: int, variant: int) -> np.ndarray:
    """J 个块（前 4 个是 25 个半庄的块）里留出哪些。"""
    held = np.zeros(J, bool)
    for j in range(J):
        if j < 4:
            held[j] = (j % 2 == 1)
        else:
            held[j] = ((j - 4) % 2 == 0)
    return held if variant == 0 else ~held


def run(G, cum, getset, N: int, variant: int, min_future: int = 0, need: float = 0.9, tech: bool = True) -> dict:
    """返回每个账号一行的数组：m2、d2、sd2（预测标准差）、o（留出块实际平均）、m3 等（做法 3b）。账号 = 至少 N + min_future 个半庄的全部账号。"""
    idx_all = np.flatnonzero(G.G >= N + min_future)
    out = {k: [] for k in ("a", "fold", "m2", "d2", "sd2", "m3", "d3", "sd3", "has3", "o", "nH")}
    for f in (0, 1):
        idx = idx_all[G.fold[idx_all] == f]
        if len(idx) == 0:
            continue
        st = getset(f)
        par = st["par"]
        s, n, cnt, mean = SE.blocks_for(cum, idx, N)
        J = len(s)
        held = held_mask(J, variant)
        obs = ~held
        if held.sum() == 0 or obs.sum() == 0:
            continue
        okacc = (cnt[:, held].sum(1) >= need * n[held].sum()) & (cnt[:, obs].sum(1) >= need * n[obs].sum())
        if not okacc.any():
            continue
        idx, cnt, mean = idx[okacc], cnt[okacc], mean[okacc]
        tcnt, tmean = SE.tech_blocks_for(cum, idx, N)
        cnt_o = np.where(obs[None, :], cnt, 0.0)                      # 留出的块 = 没有观测
        tcnt_o = np.where(obs[None, :], tcnt, 0.0)
        nH = cnt[:, held].sum(1)
        o = (np.where(held[None, :], cnt * np.nan_to_num(mean), 0.0).sum(1)) / nH
        w = np.where(held, n, 0.0).astype(np.float64)
        w /= w.sum()
        tg = dict(H=("w", w), rec=("rec",))
        s2v = np.full(len(idx), float(st["s2"]))
        o2 = SE.posterior_batch(par, s, n, mean, cnt_o, s2v, tg)
        s2a = SE.s2_of(st["sl"], o2["rec"]["m"])
        o2 = SE.posterior_batch(par, s, n, mean, cnt_o, s2a, tg)
        s2H = SE.s2_of(st["sl"], o2["H"]["m"])
        m3 = np.full(len(idx), np.nan); d3 = np.full(len(idx), np.nan); sd3 = np.full(len(idx), np.nan)
        has3 = (G.grp_acc[idx] >= 0) & (tcnt_o >= 0.9 * n[None, :]).any(1) & tech
        if has3.any():
            j = np.flatnonzero(has3)
            o3 = SE.posterior_batch_t(par, st["tp"], s, n, mean[j], cnt_o[j], tmean[j], tcnt_o[j], G.grp_acc[idx[j]], s2a[j], tg)
            s2H3 = SE.s2_of(st["sl"], o3["H"]["m"])
            m3[j], d3[j] = o3["H"]["m"], o3["H"]["d"]
            sd3[j] = np.sqrt(o3["H"]["d"] ** 2 + (1.0 + par.f) * s2H3 / nH[j])
        out["a"].append(idx); out["fold"].append(np.full(len(idx), f))
        out["m2"].append(o2["H"]["m"]); out["d2"].append(o2["H"]["d"]); out["sd2"].append(np.sqrt(o2["H"]["d"] ** 2 + (1.0 + par.f) * s2H / nH))
        out["m3"].append(m3); out["d3"].append(d3); out["sd3"].append(sd3); out["has3"].append(has3.astype(np.int8)); out["o"].append(o); out["nH"].append(nH)
    return {k: (np.concatenate(v) if v else np.array([])) for k, v in out.items()}


def stats(o: np.ndarray, m: np.ndarray, sd: np.ndarray) -> dict:
    z = (o - m) / sd
    mt, ot = m - m.mean(), o - o.mean()
    return dict(n_acc=int(len(o)), cov80=float((np.abs(z) <= Z80).mean()), cov95=float((np.abs(z) <= Z95).mean()), z_mean=float(z.mean()), z_mean_se=float(z.std(ddof=1) / np.sqrt(len(z))), z_sd=float(z.std(ddof=1)),
                slope=float((mt @ ot) / (mt @ mt)))
