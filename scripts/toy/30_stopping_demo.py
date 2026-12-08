"""玩具牌局：「累计得分低于下限就停手」的蒙特卡洛演示（种子固定）。

每个玩家反复打牌（每局按穷举出的叶子分布抽样），最多 g_max 局；累计原始得分一旦低于下限就停手。
比较：每个玩家的样本均值（再对玩家平均）、合并均值（总分/总局数）、修正后每个玩家的均值，与真实期望 μ 的偏差；
并验证 E[Σ修正项] = 0 与 E[(Σ修正项)² − Σ(修正项²)] = 0。
输出：results/toy/stopping_demo.txt
用法：python scripts/toy/30_stopping_demo.py [玩家数，默认 1000000]
"""
import sys
import time
from pathlib import Path

import numpy as np

from riichiskill.toy import estimator as ES
from riichiskill.toy.engine import enumerate_game
from riichiskill.toy.policies import leaf_weights, random_profile
from riichiskill.toy.stopping import stopping_demo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "toy"
OUT.mkdir(parents=True, exist_ok=True)
P = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
G_MAX = 30
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def fmt(t, mu=None):
    m, se = t
    if mu is None:
        return f"{m:+.4f}±{se:.4f}"
    return f"{m - mu:+.4f}±{se:.4f}"


t0 = time.time()
say("玩具牌局：看到结果就停手的蒙特卡洛演示")
say(f"每个玩家最多打 {G_MAX} 局；累计原始得分低于下限（单局得分标准差 SD 的倍数）就停手；玩家数 {P:,}；座位 0；种子固定")
say("偏差 = 估计值 − 真实期望 μ（精确穷举得到），±号后是蒙特卡洛标准误")
say()
for sname, n in (("2人", 2), ("3人", 3)):
    en = enumerate_game(n, False)
    ns = ES.random_nodes(en)
    prof = random_profile(n, 1005)
    w = leaf_weights(en, prof)
    Ri = en.R[:, 0]
    mu, sd = ES.wsum(w, Ri), float(np.sqrt(ES.wvar(w, Ri)))
    say(f"[{sname}] 策略组合 {prof.name}；真实期望 μ = {mu:+.4f}，单局得分 SD = {sd:.4f}")
    say("下限 | V | 停手玩家占比 | 平均局数 | 每玩家样本均值 偏差 | 合并均值 偏差 | 修正后每玩家均值 偏差 | 修正后合并均值 偏差 | E[Σ修正项] | E[(Σ修正项)²−Σ修正项²]")
    for k in (None, 2.0, 3.0):
        floor = None if k is None else -k * sd
        for fam in ("exact", "exact+noise", "random"):
            T = ES.corrections(ns, ES.v_family(fam, ns, w, Ri, 0, seed=77))
            r = stopping_demo(w, Ri, T, floor, G_MAX, P, seed=20261203 + n)
            say(f"{'不停手(对照)' if k is None else f'-{k:g}×SD={floor:.2f}'} | {fam} | {r['stop_share']:.3f} | {r['mean_games']:.2f} | "
                f"{fmt(r['per_player_mean'], mu)} | {fmt(r['pooled_mean'], mu)} | {fmt(r['corr_per_player_mean'], mu)} | "
                f"{fmt(r['corr_pooled_mean'], mu)} | {fmt(r['sum_corrections'])} | {fmt(r['cross_term'])}")
    say()
say(f"用时 {time.time() - t0:.0f} 秒")
(OUT / "stopping_demo.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
