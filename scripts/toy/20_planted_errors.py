"""玩具牌局：植入错误的精确量化（全部 34,650 种洗牌 × 全部动作路径精确求和）。

第一部分（2 人、3 人，座位 0 的得分）：
  V 偷看下一枚牌山牌；未见枚数算错（牌种 0 少数一枚 / 把对手手牌当未见）；符号翻转；
  对别人的决策节点按「另一个策略」修正（有偏）与按「真实策略」修正（对照，无偏）。
第二部分（2 人 + 指示牌）：指示牌节点放在时间线的不同位置
  （提前到配牌前 / 实际位置 / 推后到第 d+1 次摸牌之前），玩家决策时是否看过指示牌（看过 / 没看过）。

每种错误给：|E[修正]−E[原始]|、(b) 条件均值最大值、(c) 节点间协方差最大值、方差比，并标出哪些核对能抓到。
输出：results/toy/planted_errors.csv（逐行结果）、results/toy/planted_errors.txt（汇总表）。
用法：python scripts/toy/20_planted_errors.py [随机策略组合个数，默认 20] [tables：只由已有 csv 重排汇总表，不重算]
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

from riichiskill.toy import estimator as ES
from riichiskill.toy import planted as PL
from riichiskill.toy.engine import enumerate_game
from riichiskill.toy.policies import (ConstPolicy, Profile, Weird, leaf_weights, random_profile)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "toy"
OUT.mkdir(parents=True, exist_ok=True)
N_PROF = int(sys.argv[1]) if len(sys.argv) > 1 else 20
TABLES_ONLY = len(sys.argv) > 2 and sys.argv[2] == "tables"
FAMS = ES.V_FAMILIES
TOL = 1e-9
CSV_PATH = OUT / "planted_errors.csv"
FIELDS = ["part", "setting", "variant", "V", "profile", "bias", "b_max", "c_max", "var_ratio"]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


VARIANTS = [
    ("正确估计量（对照）", lambda en, w, Ri, fam, seed, prof, other: PL.correct(en, w, Ri, fam, 0, seed)),
    ("V 偷看下一枚牌山牌（A=2）", lambda en, w, Ri, fam, seed, prof, other: PL.peek_next_wall_tile(en, w, Ri, fam, 0, seed, 2.0)),
    ("未见枚数：牌种0少数一枚", lambda en, w, Ri, fam, seed, prof, other: PL.wrong_unseen(en, w, Ri, fam, 0, seed, "omit_kind0")),
    ("未见枚数：把对手手牌当未见", lambda en, w, Ri, fam, seed, prof, other: PL.wrong_unseen(en, w, Ri, fam, 0, seed, "opp_unseen")),
    ("符号翻转", lambda en, w, Ri, fam, seed, prof, other: PL.sign_flipped(en, w, Ri, fam, 0, seed)),
    ("别人的决策节点按另一个策略修正", lambda en, w, Ri, fam, seed, prof, other: PL.correct_opponent_decisions(en, w, Ri, fam, 0, seed, other)),
    ("别人的决策节点按真实策略修正（对照）", lambda en, w, Ri, fam, seed, prof, other: PL.correct_opponent_decisions(en, w, Ri, fam, 0, seed, prof)),
]
PLACEMENTS = [("提前到配牌前", "early"), ("实际位置", "true"), ("推后到摸牌1前(=实际位置)", ("late", 0)),
              ("推后到摸牌2前", ("late", 1)), ("推后到摸牌3前", ("late", 2)), ("推后到摸牌4前", ("late", 3)),
              ("推后到摸牌5前", ("late", 4))]
T2_FAMS = ("exact", "random", "exact+noise")


def compute():
    rows = []
    t0 = time.time()
    for sname, n in (("2人", 2), ("3人", 3)):
        en = enumerate_game(n, False)
        for pi in range(N_PROF):
            prof, other = random_profile(n, 2000 + pi), random_profile(n, 3000 + pi)
            w = leaf_weights(en, prof)
            Ri = en.R[:, 0]
            for fam in FAMS:
                for vname, fn in VARIANTS:
                    corr, parts = fn(en, w, Ri, fam, 5000 + pi, prof, other)
                    s = PL.summarize(w, Ri, corr, parts)
                    rows.append(dict(part=1, setting=sname, variant=vname, V=fam, profile=pi, **s))
        print(f"[{sname}] 第一部分完成，累计 {time.time() - t0:.0f} 秒", flush=True)
    en = enumerate_game(2, True)
    aware = [("追宝牌×追宝牌", Profile([Weird("dora_chaser"), Weird("dora_chaser")])),
             ("恨宝牌×追宝牌", Profile([Weird("dora_hater"), Weird("dora_chaser")]))]
    aware += [(f"随机#{i + 1}", random_profile(2, 4000 + i)) for i in range(10)]
    blind = [("逆反×逆反", Profile([Weird("contrarian"), Weird("contrarian")])),
             ("常数(留对子必荣×拆对子不荣)", Profile([ConstPolicy(0.0, 1.0), ConstPolicy(1.0, 0.0)])),
             ("跟打×跟打", Profile([Weird("copycat"), Weird("copycat")])),
             ("逆反×常数", Profile([Weird("contrarian"), ConstPolicy(1.0, 0.0)]))]
    for cls, plist in (("看过指示牌", aware), ("没看过指示牌", blind)):
        for pi, (pname, prof) in enumerate(plist):
            w = leaf_weights(en, prof)
            Ri = en.R[:, 0]
            for fam in T2_FAMS:
                for plname, pl in PLACEMENTS:
                    corr, parts = PL.timeline_estimator(en, w, Ri, fam, 0, 6000 + pi, pl)
                    s = PL.summarize(w, Ri, corr, parts)
                    rows.append(dict(part=2, setting="2人+指示牌", variant=f"{cls}/{plname}", V=fam, profile=pname, **s))
    print(f"第二部分完成，累计 {time.time() - t0:.0f} 秒", flush=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    return rows


def load():
    rows = []
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("bias", "b_max", "c_max", "var_ratio"):
                r[k] = float(r[k])
            r["part"] = int(r["part"])
            rows.append(r)
    return rows


def flags(sel, fam):
    """哪些核对能抓到：(a) 期望不变；(b) 前状态上的条件均值为零；(c) 节点间互不相关；
    (d) 方差比 ≤ 1（只对应当降方差的 V：exact、exact+noise）。"""
    out = []
    if max(r["bias"] for r in sel) > TOL:
        out.append("(a)")
    if max(r["b_max"] for r in sel) > TOL:
        out.append("(b)")
    if max(r["c_max"] for r in sel) > TOL:
        out.append("(c)")
    if fam in ("exact", "exact+noise") and max(r["var_ratio"] for r in sel) > 1 + TOL:
        out.append("(d)")
    return "".join(out) if out else "无"


if not TABLES_ONLY:
    compute()
rows_all = load()
rows = [r for r in rows_all if r["part"] == 1]
rows2 = [r for r in rows_all if r["part"] == 2]

say("玩具牌局：植入错误的精确量化（无抽样）")
say(f"每个设定 {N_PROF} 个随机策略组合（种子固定）；座位 0 的得分；V 用 4 个族（zero/random/exact/exact+noise）")
say("「能抓到的核对」：(a) |E[修正]−E[原始]| > 1e-9；(b) 某个前状态上修正项的条件均值 > 1e-9；"
    "(c) 节点间协方差 > 1e-9；(d) exact / exact+noise 的方差比 > 1（正确的修正不会让这两类 V 的方差高于原始成绩）")
say()
say("表1：植入错误（座位 0；各列对 20 个随机策略组合取值）")
say("设定 | 错误 | V | 偏差 平均 | 偏差 最大 | 偏差>1e-9 的组合数 | (b) 最大 | (c) 最大 | 方差比 平均 | 正确估计量的方差比 平均 | 能抓到的核对")
for sname in ("2人", "3人"):
    for vname, _ in VARIANTS:
        for fam in FAMS:
            sel = [r for r in rows if r["setting"] == sname and r["variant"] == vname and r["V"] == fam]
            base = [r for r in rows if r["setting"] == sname and r["variant"] == VARIANTS[0][0] and r["V"] == fam]
            nb = sum(r["bias"] > TOL for r in sel)
            say(f"{sname} | {vname} | {fam} | {np.mean([r['bias'] for r in sel]):.3e} | {max(r['bias'] for r in sel):.3e} | "
                f"{nb}/{len(sel)} | {max(r['b_max'] for r in sel):.3e} | {max(r['c_max'] for r in sel):.3e} | "
                f"{np.mean([r['var_ratio'] for r in sel]):.4f} | {np.mean([r['var_ratio'] for r in base]):.4f} | "
                f"{flags(sel, fam)}")
say()
say("表2：指示牌节点在时间线上的位置（2 人 + 指示牌，座位 0）；玩家决策时「看过 / 没看过」指示牌")
say("玩家 | 位置 | V | 组合数 | 偏差 平均 | 偏差 最大 | 偏差>1e-9 的组合数 | (b) 最大 | (c) 最大 | 方差比 平均 | 能抓到的核对")
for cls in ("看过指示牌", "没看过指示牌"):
    for fam in T2_FAMS:
        for plname, _ in PLACEMENTS:
            sel = [r for r in rows2 if r["variant"] == f"{cls}/{plname}" and r["V"] == fam]
            nb = sum(r["bias"] > TOL for r in sel)
            say(f"{cls} | {plname} | {fam} | {len(sel)} | {np.mean([r['bias'] for r in sel]):.3e} | "
                f"{max(r['bias'] for r in sel):.3e} | {nb}/{len(sel)} | {max(r['b_max'] for r in sel):.3e} | "
                f"{max(r['c_max'] for r in sel):.3e} | {np.mean([r['var_ratio'] for r in sel]):.4f} | {flags(sel, fam)}")
(OUT / "planted_errors.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
