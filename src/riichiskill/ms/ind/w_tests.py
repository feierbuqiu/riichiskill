"""IND-3 第三步：检验的汇总工具（名义覆盖、斜率、两人比较的校准；账号泊松重抽样）。

一批检验行 = 一组 (账号, 后验均值 m, 预测标准差 psd, 结果 y) 的行。
  覆盖 = |y − m| ≤ z·psd 的比例（z = 1.2816 对名义 80%，1.96 对名义 95%）；斜率 = y 对 m 的最小二乘斜率，按格内去均值后合并各格；偏差 = 平均 (y − m)。
  区间 = 账号泊松重抽样（权重矩阵的各列；第 0 列全 1 = 点估计）的 2.5%–97.5% 分位数；同一账号在不同格、不同方向的行共用同一个权重。
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import norm

from . import w_paths as WP
from . import w_pop as PP
from .w_post import Z80, Z95

EDGES = [0.5, 0.55, 0.6, 0.7, 0.8, 1.0001]       # IND-1 的两人比较校准档
HIGH_GAP = 0.7


def s2_params(room: str) -> dict:
    """账号内方差（修正口径）：全部 / 折 0 / 折 1。
    王座之间：IND-1 参数（params_v4.json，完整修正后的真实终局成绩）。
    玉之间：IND-FINAL 起取终局成绩口径、在新表上重估的值（runs/ind1/s2_jade_final.json 的 old；估计量与 params_v4.json 原来的做法相同，折 f 用折 1−f 的账号估）；
    不再读 params_v4.json 里玉之间的截断口径的 s²。"""
    if room == "jade":
        o = WP.load_s2_jade()["old"]
        return {"all": float(o["all"]), "0": float(o["0"]), "1": float(o["1"])}
    d = json.loads((WP.RUN1 / "params_v4.json").read_text(encoding="utf-8"))
    st = d["rooms"][room]["sets"]
    return {"all": st["all"]["s2"], "0": st["fold0"]["s2"], "1": st["fold1"]["s2"]}


def load_pop(room: str, ps: str = "") -> PP.Pop:
    return PP.Pop(json.loads((WP.RUN / "pop" / f"pop_{room}_{ps or 'all'}.json").read_text(encoding="utf-8")))


def prior(pop: PP.Pop, lab: str, N: int, kind: str, fo: int):
    """(μ, V)：fo = 用哪一折估的数（0 或 1）；kind = 'smooth'（平滑）或 'raw'（该档逐格值，V 不足 0.1 取 0.1）。"""
    if kind == "smooth":
        return pop.lookup(lab, N, "mu", fo), pop.lookup(lab, N, "V_day", fo)
    key = "f0" if fo == 0 else "f1"
    return pop.raw(lab, N, "mu", key), max(pop.raw(lab, N, "V_day", key), 0.1)


class Suff:
    """一批行的充分统计量：点估计（第 0 列）+ B 个重抽样（其后的列）。"""
    cell_keys = ("sw", "sm", "sy", "smm", "smy", "sdiff", "c80", "c95", "sps")
    pool_keys = ("sw", "sdiff", "c80", "c95", "Sxy", "Sxx", "sps")

    def __init__(self, B: int):
        self.B = B
        self.v = {k: np.zeros(B + 1) for k in self.cell_keys}
        self.pool = {k: np.zeros(B + 1) for k in self.pool_keys}

    def add(self, m, y, psd, Wc):
        """向当前格加一个方向的行。Wc = (行数, B+1) 的权重矩阵（第 0 列 = 1）。"""
        z = np.abs(y - m) / psd
        v = self.v
        v["sw"] += Wc.sum(0)
        v["sm"] += m @ Wc
        v["sy"] += y @ Wc
        v["smm"] += (m * m) @ Wc
        v["smy"] += (m * y) @ Wc
        v["sdiff"] += (y - m) @ Wc
        v["c80"] += (z <= Z80).astype(float) @ Wc
        v["c95"] += (z <= Z95).astype(float) @ Wc
        v["sps"] += psd @ Wc

    def end_cell(self) -> dict:
        """结束一格：返回这一格的结果，并把它并进合并统计量。"""
        v = self.v
        res = self.summary(v, cell=True)
        for k in ("sw", "sdiff", "c80", "c95", "sps"):
            self.pool[k] += v[k]
        with np.errstate(invalid="ignore", divide="ignore"):
            self.pool["Sxy"] += v["smy"] - v["sm"] * v["sy"] / v["sw"]
            self.pool["Sxx"] += v["smm"] - v["sm"] ** 2 / v["sw"]
        self.v = {k: np.zeros(self.B + 1) for k in self.cell_keys}
        return res

    @staticmethod
    def summary(v, cell: bool = False) -> dict:
        with np.errstate(invalid="ignore", divide="ignore"):
            if cell:
                slope = (v["smy"] - v["sm"] * v["sy"] / v["sw"]) / (v["smm"] - v["sm"] ** 2 / v["sw"])
            else:
                slope = v["Sxy"] / v["Sxx"]
            out = dict(n=float(v["sw"][0]), cov80=v["c80"] / v["sw"], cov95=v["c95"] / v["sw"], slope=slope, bias=v["sdiff"] / v["sw"], psd=v["sps"] / v["sw"])
        res = {"n": out["n"]}
        for k in ("cov80", "cov95", "slope", "bias", "psd"):
            a = out[k]
            res[k] = float(a[0])
            bt = a[1:][np.isfinite(a[1:])]
            res[k + "_lo"], res[k + "_hi"] = (float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))) if len(bt) > 10 else (np.nan, np.nan)
            res[k + "_se"] = float(bt.std(ddof=1)) if len(bt) > 10 else np.nan
        return res

    def pooled(self) -> dict:
        return self.summary(self.pool, cell=False)


def passes(res: dict) -> dict:
    """事先写定的通过标准：名义 80%、95% 覆盖与名义相差不超过 3 个百分点，斜率的 95% 区间含 1。"""
    d80 = res["cov80"] - 0.80
    d95 = res["cov95"] - 0.95
    ok80, ok95 = abs(d80) <= 0.03, abs(d95) <= 0.03
    oks = bool(res["slope_lo"] <= 1.0 <= res["slope_hi"])
    return dict(d80=d80, d95=d95, ok80=ok80, ok95=ok95, ok_slope=oks, ok=bool(ok80 and ok95 and oks))


# -------------------------------------------------------------------------------------------------------
# 两人比较的校准
# -------------------------------------------------------------------------------------------------------
def sample_pairs(groups: list[dict], n_pairs: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """groups：每组（一格的一个方向）一个 dict(aidx, m, psd, y)，组内每个账号一行。每组按行数的比例随机配对（不同账号），
    只取 m_i > m_j 的方向。返回 (账号序号 i, 账号序号 j, 预测把握 p, 实际 hit)；预测 = Φ((m_i − m_j) ÷ √(psd_i² + psd_j²))，实际 = y_i > y_j。"""
    groups = [g for g in groups if len(g["m"]) >= 20]
    I, J, P, H = [], [], [], []
    for g in groups:
        n = len(g["m"])
        k = max(int(n_pairs / len(groups)), 1)                 # 每组配对数相同（长记录的格里账号少，但预测把握高的配对只在那里）
        a = rng.integers(0, n, k)
        b = rng.integers(0, n, k)
        keep = g["aidx"][a] != g["aidx"][b]
        a, b = a[keep], b[keep]
        sw = g["m"][a] < g["m"][b]
        a, b = np.where(sw, b, a), np.where(sw, a, b)
        I.append(g["aidx"][a])
        J.append(g["aidx"][b])
        P.append(norm.cdf((g["m"][a] - g["m"][b]) / np.sqrt(g["psd"][a] ** 2 + g["psd"][b] ** 2)))
        H.append((g["y"][a] > g["y"][b]).astype(float))
    return np.concatenate(I), np.concatenate(J), np.concatenate(P), np.concatenate(H)


def calibration_table(I, J, P, H, Wb: np.ndarray, edges=EDGES, chunk: int = 40000) -> list[dict]:
    """按预测档汇总：对数、平均预测、平均实际、差（实际 − 预测）与账号重抽样标准误；再加一行 预测 ≥ 0.7 合并。Wb = (账号总数, B) 重抽样权重（float32 即可）。"""
    B = Wb.shape[1]
    bins = [(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])] + [(HIGH_GAP, 1.0001)]
    den = np.zeros((len(bins), B + 1))
    nump = np.zeros((len(bins), B + 1))
    numh = np.zeros((len(bins), B + 1))
    for s in range(0, len(P), chunk):
        sl = slice(s, s + chunk)
        w = np.concatenate([np.ones((len(P[sl]), 1)), (Wb[I[sl]] * Wb[J[sl]]).astype(np.float64)], axis=1)
        for bi, (lo, hi) in enumerate(bins):
            k = (P[sl] >= lo) & (P[sl] < hi)
            if not k.any():
                continue
            wk = w[k]
            den[bi] += wk.sum(0)
            nump[bi] += P[sl][k] @ wk
            numh[bi] += H[sl][k] @ wk
    out = []
    for bi, (lo, hi) in enumerate(bins):
        with np.errstate(invalid="ignore", divide="ignore"):
            pm, hm = nump[bi] / den[bi], numh[bi] / den[bi]
        gap = hm - pm
        bt = gap[1:][np.isfinite(gap[1:])]
        se = float(bt.std(ddof=1)) if len(bt) > 10 else float("nan")
        out.append(dict(lo=lo, hi=min(hi, 1.0), n_pairs=int(round(den[bi][0])), pred=float(pm[0]), actual=float(hm[0]), gap=float(gap[0]), gap_se=se,
                        within2se=bool(np.isfinite(se) and abs(gap[0]) <= 2 * se), high_gap=bool(bi == len(bins) - 1)))
    return out
