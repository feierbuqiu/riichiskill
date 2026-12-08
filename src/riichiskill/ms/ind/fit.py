"""IND-1：每个房间、每个 N 的两折交叉拟合：估参数、给出另一折账号的后验、做检验用的数组。

输入是 window.Games 与某个 N 的窗口统计 W（Games.window）。折 f 的账号用折 1 − f 的账号估出的参数；被评价账号自己的数据不参与它用的任何参数。
"""
from __future__ import annotations

import numpy as np

from . import model as M
from .window import Games, fold_of

METHODS = ("r", "c", "3a", "3b")
METHOD_LABEL = {"r": "只用原始记录", "c": "只用修正后记录", "3a": "修正后记录加技术分（误差独立）", "3b": "修正后记录加技术分（带误差相关）"}
OMEGA_SALT = 20261206


def fit_fold(G: Games, W: dict, sel: np.ndarray, with_tech: bool = True) -> dict:
    """在 W 的账号里取 sel（布尔）这一批账号估参数。返回 dict：账号内方差、做法 1、2、3 的参数。"""
    N = W["N"]
    idx_acc = W["idx"][sel]
    pw = G.pooled_within(idx_acc)
    fr = M.fit_single(W["xr"][sel], W["o"][sel], W["n2"][sel], N, pw["sr2"])
    fc = M.fit_single(W["xc"][sel], W["o"][sel], W["n2"][sel], N, pw["sc2"])
    out = dict(pw=pw, fr=fr, fc=fc, mu_o=fc["mu_o"], n=int(sel.sum()))
    if with_tech:
        out["ft"] = M.fit_tech(W["t"][sel], W["grp"][sel], W["xc"][sel], W["o"][sel], W["n2"][sel], N, pw["sc2"], pw["stc"], fc)
    return out


def acc_arrays(W: dict, sel: np.ndarray) -> dict:
    return {k: W[k][sel] for k in ("xr", "xc", "t", "grp", "n1", "n2", "o", "G", "acc", "nt")}


def predict_fold(par: dict, arr: dict, method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用参数 par（另一折估出的）给一批账号 arr 算后验：返回 (θ̂, d, pred)。"""
    if method == "r":
        return M.posterior("r", par["fr"], None, arr, par["mu_o"])
    if method == "c":
        return M.posterior("c", par["fc"], None, arr, par["mu_o"])
    return M.posterior(method, par["fc"], par["ft"], arr, par["mu_o"])


def omega2_inner(G: Games, W: dict, sel: np.ndarray, method: str) -> float:
    """补救办法的额外方差 ω²：在 sel 这批账号内部再分两半（另一个散列盐），一半估参数、另一半检验，两个方向合并；矩方法。"""
    idx = np.flatnonzero(sel)
    h = fold_of(W["acc"][idx], 2, salt=OMEGA_SALT)
    num, den = 0.0, 0.0
    for a in (0, 1):
        tr = np.zeros(len(sel), bool)
        te = np.zeros(len(sel), bool)
        tr[idx[h == a]] = True
        te[idx[h != a]] = True
        par = fit_fold(G, W, tr, with_tech=(method in ("3a", "3b")))
        arr = acc_arrays(W, te)
        th, d, pred = predict_fold(par, arr, method)
        s2 = par["pw"]["sc2"]
        w = 1.0 / (2.0 * par["fc"]["tau2"] + s2 / arr["n2"])
        r = (arr["o"] - pred) ** 2 - d ** 2 - s2 / arr["n2"]
        num += float((w * r).sum())
        den += float(w.sum())
    return float(max(0.0, num / den))


def crossfit(G: Games, W: dict, with_tech: bool = True, fixed: bool = False) -> dict:
    """两折交叉拟合。返回 dict：params[f]（折 f 的账号用的参数 = 折 1 − f 估出的）、各方法的 θ̂、d、pred、sc2（该账号用的账号内方差）、omega2。"""
    fold = W["fold"]
    n = len(fold)
    res = dict(n=n, params={}, th={}, d={}, pred={}, sc2=np.zeros(n), omega2={})
    for f in (0, 1):
        est = fold == (1 - f)
        res["params"][f] = fit_fold(G, W, est, with_tech)
    methods = [m for m in METHODS if with_tech or m in ("r", "c")]
    for m in methods:
        res["th"][m] = np.zeros(n)
        res["d"][m] = np.zeros(n)
        res["pred"][m] = np.zeros(n)
        res["omega2"][m] = {}
    for f in (0, 1):
        app = fold == f
        par = res["params"][f]
        arr = acc_arrays(W, app)
        res["sc2"][app] = par["pw"]["sc2"]
        for m in methods:
            th, d, pred = predict_fold(par, arr, m)
            res["th"][m][app], res["d"][m][app], res["pred"][m][app] = th, d, pred
            res["omega2"][m][f] = omega2_inner(G, W, fold == (1 - f), m) if fixed else 0.0
    return res


def sd_out(res: dict, W: dict, method: str, fixed: bool) -> np.ndarray:
    """检验用的预测标准差：√(d² + ω² + s²/n2)。"""
    om = np.zeros(res["n"])
    if fixed:
        for f in (0, 1):
            om[W["fold"] == f] = res["omega2"][method][f]
    return np.sqrt(res["d"][method] ** 2 + om + res["sc2"] / W["n2"])
