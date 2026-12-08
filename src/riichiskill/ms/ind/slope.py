"""IND-1c：向前看斜率检验（批量版）。每次改模型都要报的一张表。

做法与总控的 scripts/checks/ind1b_slope.py 相同（读它写成，不改它）：
  每个账号在一串截断点 N 上各评价一次（只用前 N 个半庄），评价对象 = 紧接着 100 个半庄的平均真实水平（“现在的水平”）；
  结果 = 其后紧接着 K 个半庄（K = 25 或 100）的修正后平均成绩（不限其后还打多少）；
  斜率 = 结果对后验均值的回归斜率，每个截断点内先去均值（人群平均随位置变），再把同一档的几个截断点合并；
  后验均值对的话斜率是 1；小于 1 = 后验均值铺得太开（收缩不够）。区间 = 按账号重抽样（1,000 次）。
与总控脚本的不同：总控脚本对每个（账号，截断点）调一次 evaluate（每档抽至多 1,500 个账号）；这里用批量后验（struct_eval），
同一批账号共用块划分，每档用全部合格账号，参数用该账号所在折对面那一折估的（账号自己的数据不在参数里）。
另外同时给出：名义 80%、95% 区间的实际覆盖（预测区间 = 后验均值 ± z √(d² + (1+f) s²(水平)/K)）、预测均方误差、对数得分，
以及“同一批行上两个模型的均方误差配对差”（按账号重抽样），供候选形式并排比较。个别账号的数只在内存里。
"""
from __future__ import annotations

import numpy as np

from . import struct_eval as SE

GRIDS = {"jade": [(100, 200, 50), (250, 400, 50), (450, 650, 50), (200, 300, 25)],      # 第四档 200–300 是 IND-1d 加的（过渡区；截断点 200、250、300 与前两档重叠）
         "throne": [(200, 800, 200), (1000, 1800, 200), (2000, 2600, 200), (2800, 3600, 200)]}
KS = (25, 100)
HORIZON = 100
NEED_WIN = 0.90          # 前 N 个半庄里有修正项的不少于 0.9 N
NEED_OUT = 0.95          # 结果窗口里有修正项的不少于 0.95 K
Z80 = 1.2815515655446004
Z95 = 1.959963984540054
FIELDS = ("bin", "a", "N", "fold", "f", "m2", "d2", "s2T2", "m3", "d3", "s2T3", "has3", "rem") + tuple(f"o{K}" for K in KS)


def collect(G, cum, getset, grids, Ks=KS, tech: bool = True, getset_n: bool = False) -> dict:
    """返回 dict of 数组（每个（账号，截断点）一行）。getset(f) → dict(par, s2, sl, tp)：折 f 的账号用的参数集；getset_n=True 时调用 getset(f, N)（参数集随截断点变，IND-1d 的人群平均路径按档取用）。
    tech=False：不算做法 3b（候选的成绩形式还没有配技术分参数时用）。"""
    out = {k: [] for k in FIELDS}
    Kmin = min(Ks)
    for bi, (lo, hi, step) in enumerate(grids):
        for N in range(lo, hi + 1, step):
            idx_all = np.flatnonzero(G.G >= N + Kmin)
            for f in (0, 1):
                idx = idx_all[G.fold[idx_all] == f]
                if len(idx) == 0:
                    continue
                st = getset(f, N) if getset_n else getset(f)
                par = st["par"]
                s, n, cnt, mean = SE.blocks_for(cum, idx, N)
                okw = cnt.sum(1) >= NEED_WIN * N
                if not okw.any():
                    continue
                idx, cnt, mean = idx[okw], cnt[okw], mean[okw]
                tcnt, tmean = SE.tech_blocks_for(cum, idx, N)
                tg = dict(now=(N, HORIZON), rec=("rec",))
                s2v = np.full(len(idx), float(st["s2"]))
                o2 = SE.posterior_batch(par, s, n, mean, cnt, s2v, tg)
                s2a = SE.s2_of(st["sl"], o2["rec"]["m"])
                o2 = SE.posterior_batch(par, s, n, mean, cnt, s2a, tg)
                m3 = np.full(len(idx), np.nan)
                d3 = np.full(len(idx), np.nan)
                s2T3 = np.full(len(idx), np.nan)
                has3 = (G.grp_acc[idx] >= 0) & (tcnt >= 0.9 * n[None, :]).any(1) & tech
                if has3.any():
                    j = np.flatnonzero(has3)
                    o3 = SE.posterior_batch_t(par, st["tp"], s, n, mean[j], cnt[j], tmean[j], tcnt[j], G.grp_acc[idx[j]], s2a[j], tg)
                    m3[j] = o3["now"]["m"]
                    d3[j] = o3["now"]["d"]
                    s2T3[j] = SE.s2_of(st["sl"], o3["now"]["m"])
                rows = dict(bin=np.full(len(idx), bi), a=idx, N=np.full(len(idx), N), fold=np.full(len(idx), f), f=np.full(len(idx), par.f),
                            m2=o2["now"]["m"], d2=o2["now"]["d"], s2T2=SE.s2_of(st["sl"], o2["now"]["m"]), m3=m3, d3=d3, s2T3=s2T3, has3=has3.astype(np.int8),
                            rem=(G.G[idx] - N))
                for K in Ks:
                    cT, oT = cum.block(idx, N, K)
                    good = (G.G[idx] >= N + K) & (cT >= NEED_OUT * K)
                    rows[f"o{K}"] = np.where(good, oT, np.nan)
                for k in FIELDS:
                    out[k].append(rows[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def method_arrays(co: dict, method: str, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """某个做法在某个 K 下的 (行掩码, 后验均值, 后验标准差, 预测标准差, 结果)。
    方法 '2' = 全部账号；'3b' = 有技术分的账号；'2t' = 做法 2 在有技术分的同一批账号上。"""
    o = co[f"o{K}"]
    if method == "2":
        m, d, s2T, msk = co["m2"], co["d2"], co["s2T2"], np.ones(len(o), bool)
    elif method == "2t":
        m, d, s2T, msk = co["m2"], co["d2"], co["s2T2"], co["has3"] == 1
    elif method == "3b":
        m, d, s2T, msk = co["m3"], co["d3"], co["s2T3"], co["has3"] == 1
    else:
        raise ValueError(method)
    sd = np.sqrt(d ** 2 + (1.0 + co["f"]) * s2T / K)
    return msk & ~np.isnan(o) & ~np.isnan(m), m, d, sd, o


def slope_stats(a: np.ndarray, N: np.ndarray, m: np.ndarray, o: np.ndarray, nboot: int = 1000, seed: int = 20261205) -> dict:
    """每个截断点内去均值，合并后回归斜率；按账号重抽样的 95% 区间。"""
    mt, ot = m.copy(), o.copy()
    for v in np.unique(N):
        k = N == v
        mt[k] -= mt[k].mean()
        ot[k] -= ot[k].mean()
    ua, ia = np.unique(a, return_inverse=True)
    sxy = np.bincount(ia, mt * ot, len(ua))
    sxx = np.bincount(ia, mt * mt, len(ua))
    sl = float(sxy.sum() / sxx.sum())
    rng = np.random.default_rng(seed)
    bs = np.empty(nboot)
    for b in range(nboot):
        j = rng.integers(0, len(ua), len(ua))
        bs[b] = sxy[j].sum() / sxx[j].sum()
    return dict(slope=sl, lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)), n_acc=int(len(ua)), n_pairs=int(len(a)), sd_m=float(np.sqrt(np.mean(mt ** 2))))


def cover_stats(o: np.ndarray, m: np.ndarray, sd: np.ndarray) -> dict:
    z = (o - m) / sd
    return dict(cov80=float((np.abs(z) <= Z80).mean()), cov95=float((np.abs(z) <= Z95).mean()), z_mean=float(z.mean()), z_sd=float(z.std(ddof=1)),
                mse=float(np.mean((o - m) ** 2)), logscore=float(np.mean(-0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * z ** 2)))


def summarize(co: dict, grids: list, methods=("2", "2t", "3b"), Ks=KS, nboot: int = 1000, split_remain: int | None = None) -> list[dict]:
    """每个（档，做法，K）一行。split_remain：另给“其后至少还有 split_remain 个半庄”的子集上的斜率（K = 25 时看留存挑人）。"""
    rows = []
    for bi, (lo, hi, step) in enumerate(grids):
        for meth in methods:
            for K in Ks:
                ok, m, d, sd, o = method_arrays(co, meth, K)
                k = ok & (co["bin"] == bi)
                if k.sum() < 40:
                    continue
                r = dict(bin=f"{lo}-{hi}", lo=lo, hi=hi, method=meth, K=K)
                r.update(slope_stats(co["a"][k], co["N"][k], m[k], o[k], nboot))
                r.update(cover_stats(o[k], m[k], sd[k]))
                r["d_mean"] = float(d[k].mean())
                if split_remain is not None:
                    for tag, kk in (("long", k & (co["rem"] >= split_remain)), ("short", k & (co["rem"] < split_remain))):
                        if kk.sum() >= 40:
                            sr = slope_stats(co["a"][kk], co["N"][kk], m[kk], o[kk], nboot // 2)
                            r[f"slope_{tag}"], r[f"lo_{tag}"], r[f"hi_{tag}"], r[f"n_{tag}"] = sr["slope"], sr["lo"], sr["hi"], sr["n_acc"]
                rows.append(r)
    return rows


def paired_diff(co_a: dict, co_b: dict, method: str, K: int, binmask_fn=None, nboot: int = 1000, seed: int = 20261206) -> dict:
    """同一批行上，模型 a 的平方预测误差减模型 b 的（负 = a 更准），均值与按账号重抽样的 95% 区间，以及对数得分差（正 = a 更好）。要求两边的行完全对应。"""
    ok_a, m_a, d_a, sd_a, o = method_arrays(co_a, method, K)
    ok_b, m_b, d_b, sd_b, _ = method_arrays(co_b, method, K)
    if not (np.array_equal(co_a["a"], co_b["a"]) and np.array_equal(co_a["N"], co_b["N"])):
        raise ValueError("两个模型的行不对应")
    k = ok_a & ok_b
    if binmask_fn is not None:
        k &= binmask_fn(co_a)
    e = (o[k] - m_a[k]) ** 2 - (o[k] - m_b[k]) ** 2
    ls = (-0.5 * np.log(sd_a[k] ** 2) - 0.5 * ((o[k] - m_a[k]) / sd_a[k]) ** 2) - (-0.5 * np.log(sd_b[k] ** 2) - 0.5 * ((o[k] - m_b[k]) / sd_b[k]) ** 2)
    ua, ia = np.unique(co_a["a"][k], return_inverse=True)
    se_ = np.bincount(ia, e, len(ua))
    sl_ = np.bincount(ia, ls, len(ua))
    nn = np.bincount(ia, minlength=len(ua)).astype(float)
    rng = np.random.default_rng(seed)
    bs, bl = np.empty(nboot), np.empty(nboot)
    for b in range(nboot):
        j = rng.integers(0, len(ua), len(ua))
        bs[b] = se_[j].sum() / nn[j].sum()
        bl[b] = sl_[j].sum() / nn[j].sum()
    return dict(n_acc=int(len(ua)), n_pairs=int(k.sum()), mse_diff=float(e.mean()), mse_lo=float(np.quantile(bs, 0.025)), mse_hi=float(np.quantile(bs, 0.975)),
                ls_diff=float(ls.mean()), ls_lo=float(np.quantile(bl, 0.025)), ls_hi=float(np.quantile(bl, 0.975)))


def fmt_table(rows: list[dict], with_remain: bool = False) -> list[str]:
    """文字表：每行一个（档，做法，K）。"""
    L = ["    | 截断点档 | 做法 | 其后 K | 账号 | 对数 | 斜率 [95% 区间] | 后验均值的标准差 | 80% 覆盖 | 95% 覆盖 | 预测均方误差 | 后验 sd 平均 |" + (" 其后还有≥200 个半庄的斜率 | 其后不足 200 的斜率 |" if with_remain else ""),
         "    |---|---|---|---|---|---|---|---|---|---|---|" + ("---|---|" if with_remain else "")]
    for r in rows:
        extra = ""
        if with_remain:
            extra = (f" {r['slope_long']:.2f} [{r['lo_long']:.2f}, {r['hi_long']:.2f}]（{r['n_long']:,}） |" if "slope_long" in r else " — |") + (f" {r['slope_short']:.2f} [{r['lo_short']:.2f}, {r['hi_short']:.2f}]（{r['n_short']:,}） |" if "slope_short" in r else " — |")
        L.append(f"    | {r['bin']} | {r['method']} | {r['K']} | {r['n_acc']:,} | {r['n_pairs']:,} | {r['slope']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}] | {r['sd_m']:.2f} | {100 * r['cov80']:.1f}% | {100 * r['cov95']:.1f}% | {r['mse']:.1f} | {r['d_mean']:.2f} |" + extra)
    return L


def subset(co: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in co.items()}
