"""玩具牌局：修正估计量的精确（非抽样）核对 (a)–(f)。

对 2 人、3 人（以及各加一枚指示牌的变体），每种设定：
  20 个随机策略组合（种子固定）+ 9 个确定性/刻意怪的策略组合；
  每个组合 × 4 种价值函数 V（zero / random / exact / exact+noise）× 每个座位的得分，
  在全部 34,650 种洗牌 × 全部动作路径上精确求和（没有任何抽样）。

输出：results/toy/exact_checks_summary.txt、results/toy/exact_checks_per_profile.csv
用法：python scripts/toy/10_exact_checks.py [随机策略组合个数，默认 20]
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

from riichiskill.toy import estimator as ES
from riichiskill.toy.engine import enumerate_game
from riichiskill.toy.policies import leaf_weights, named_profiles, random_profile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "toy"
OUT.mkdir(parents=True, exist_ok=True)
N_RANDOM = int(sys.argv[1]) if len(sys.argv) > 1 else 20
SETTINGS = [("2人", 2, False), ("3人", 3, False), ("2人+指示牌", 2, True), ("3人+指示牌", 3, True)]
FAMS = ES.V_FAMILIES

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


rows = []
t0 = time.time()
say("玩具牌局：修正估计量的精确核对（对全部 34,650 种洗牌 × 全部动作路径精确求和，无抽样）")
say(f"每种设定 {N_RANDOM} 个随机策略组合 + 9 个确定性/刻意怪的策略组合；4 种价值函数 V；每个座位的得分各算一遍")
say()
setting_info = {}
for sname, n, dora in SETTINGS:
    en = enumerate_game(n, dora)
    ns = ES.random_nodes(en)
    setting_info[sname] = (en, ns)
    say(f"[{sname}] 摸牌次数 K={en.K}，叶子（洗牌×动作路径）{en.L:,}，决策前状态 {en.NS:,}，随机节点前状态 {ns.npre:,}，"
        f"随机节点槽位：{'、'.join(ns.names)}")
    profs = [(f"随机#{i + 1}", random_profile(n, 1000 + i)) for i in range(N_RANDOM)]
    profs += [(f"确定/怪#{j + 1}", p) for j, p in enumerate(named_profiles(n))]
    for pi, (pname, prof) in enumerate(profs):
        w = leaf_weights(en, prof)
        for seat in range(n):
            Ri = en.R[:, seat]
            Vs = ES.v_exact(ns, w, Ri)
            Ts = ES.corrections(ns, Vs)
            for fam in FAMS:
                if fam == "exact":
                    T = Ts
                else:
                    T = ES.corrections(ns, ES.v_family(fam, ns, w, Ri, seat, seed=7000 + pi))
                r = ES.checks(en, ns, w, T, Ri, Ts)
                rows.append(dict(setting=sname, group="随机" if pname.startswith("随机") else "确定/怪", profile=pname,
                                 policies=prof.name, V=fam, seat=seat, E_actual=r["E_actual"], var_actual=r["var_actual"],
                                 a_bias=r["a_bias"], b_max=r["b_max"], b_where=r["b_where"], c_max=r["c_max"],
                                 var_corrected=r["var_corrected"], d_ratio=r["d_ratio"], e_diff=r["e_diff"],
                                 f_diff=r["f_diff"], b_cols=r["b_cols"]))
    say(f"   已完成，累计 {time.time() - t0:.0f} 秒")

# --- CSV（逐策略组合、逐 V、逐座位）
with open(OUT / "exact_checks_per_profile.csv", "w", newline="", encoding="utf-8") as f:
    keys = [k for k in rows[0] if k != "b_cols"]
    wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
    wr.writeheader()
    for r in rows:
        wr.writerow(r)

# --- 汇总表
say()
for group in ("随机", "确定/怪"):
    say(f"表：{group}策略组合；各列为该设定下全部（策略组合 × 座位）的最大值，方差比给出最小/平均/最大")
    say("设定 | V | 组合数 | (a) |E[修正]−E[原始]| 最大 | (b) 条件均值最大 | (c) 节点间协方差最大 | (e) 方差恒等式误差最大 | (f) 定理3误差最大 | (d) 方差比 最小 | 平均 | 最大")
    for sname, n, dora in SETTINGS:
        for fam in FAMS:
            sel = [r for r in rows if r["setting"] == sname and r["group"] == group and r["V"] == fam]
            ncomb = len({r["profile"] for r in sel})
            d = np.array([r["d_ratio"] for r in sel])
            say(f"{sname} | {fam} | {ncomb} | {max(r['a_bias'] for r in sel):.1e} | {max(r['b_max'] for r in sel):.1e} | "
                f"{max(r['c_max'] for r in sel):.1e} | {max(r['e_diff'] for r in sel):.1e} | {max(r['f_diff'] for r in sel):.1e} | "
                f"{d.min():.4f} | {d.mean():.4f} | {d.max():.4f}")
    say()

# --- (b) 逐节点
say("表：(b) 逐随机节点的条件均值（给定该节点的前状态）最大绝对值；各设定、各 V 下全部策略组合与座位里的最大值")
for sname, n, dora in SETTINGS:
    ns = setting_info[sname][1]
    say(f"[{sname}] 节点 | " + " | ".join(ns.names))
    for fam in FAMS:
        sel = [r for r in rows if r["setting"] == sname and r["V"] == fam]
        cols = np.max([r["b_cols"] for r in sel], axis=0)
        say(f"   V={fam} | " + " | ".join(f"{c:.1e}" for c in cols))
say()

# --- (d) 排序性
say("表：(d) 方差比的排序（逐「设定 × 策略组合 × 座位」比较）")
for sname, n, dora in SETTINGS:
    keyf = lambda r: (r["profile"], r["seat"])
    byfam = {fam: {keyf(r): r["d_ratio"] for r in rows if r["setting"] == sname and r["V"] == fam} for fam in FAMS}
    keys_ = list(byfam["zero"])
    n_all = len(keys_)
    zero_one = sum(abs(byfam["zero"][k] - 1.0) < 1e-12 for k in keys_)
    exact_low = sum(byfam["exact"][k] <= min(byfam[f][k] for f in FAMS) + 1e-12 for k in keys_)
    exact_lt1 = sum(byfam["exact"][k] <= 1.0 + 1e-12 for k in keys_)
    rand_gt1 = sum(byfam["random"][k] > 1.0 for k in keys_)
    say(f"{sname}：共 {n_all} 个（组合×座位）；zero 方差比恰为 1：{zero_one} 个；exact 在 4 种 V 中最低：{exact_low} 个；"
        f"exact ≤ 1：{exact_lt1} 个；random 的方差比 > 1：{rand_gt1} 个；exact 方差比 最小/最大 = "
        f"{min(byfam['exact'].values()):.4f} / {max(byfam['exact'].values()):.4f}")
say()

# --- 得分的期望（便于对照）
say("表：原始得分的精确期望与方差（座位 0，各设定下全部策略组合的最小/最大）")
for sname, n, dora in SETTINGS:
    sel = [r for r in rows if r["setting"] == sname and r["V"] == "zero" and r["seat"] == 0]
    e = np.array([r["E_actual"] for r in sel])
    v = np.array([r["var_actual"] for r in sel])
    say(f"{sname}：E[得分] {e.min():+.4f} … {e.max():+.4f}；Var[得分] {v.min():.3f} … {v.max():.3f}")
say(f"\n总用时 {time.time() - t0:.0f} 秒")
(OUT / "exact_checks_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
