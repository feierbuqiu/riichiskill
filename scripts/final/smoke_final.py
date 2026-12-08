# -*- coding: utf-8 -*-
"""MS-FINAL 冒烟测试：在新格式对局的一小段上跑 x、b 两种模式，与真实点数变动、终局点数、名次对照。只打印计数与座位级数字，不打印对局编号。"""
import sys
import time

import numpy as np

from riichiskill.ms.final import reconstruct as R
from riichiskill.ms.luck import b5data as BD
from riichiskill.replay import consts as RC

room = sys.argv[1] if len(sys.argv) > 1 else "throne"
year = int(sys.argv[2]) if len(sys.argv) > 2 else 2024
gi0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
gi1 = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
w = R.W_THRONE if room == "throne" else R.W_JADE

yd = BD.A5Year(room, year, need_feats=True)
tri = R.triple_rows(yd.yc)
games = np.arange(gi0, gi1)
t0 = time.time()
o = R.reconstruct_chunk(yd, gi0, gi1, games, modes=("x", "b"), w=w, triples=tri)
print(f"{room} {year} games {gi0}-{gi1}: {time.time() - t0:.1f}s")

keep = yd.gt["keep"][games]
tp = yd.gt["pts"][games].astype(np.int64)
tr = yd.gt["ranks"][games].astype(np.int64) + 1
k_lo = int(yd.g["kyoku_lo"][gi0])
kh = yd.yc.kyoku_headers(k_lo, int(yd.g["kyoku_hi"][gi1 - 1])).astype(np.int64)
last = yd.g["kyoku_hi"][games].astype(np.int64) - 1 - k_lo
dsum = kh[last, RC.KH_DSUM0:RC.KH_DSUM0 + 4]

print("x status:", {R.STATUS_NAMES[s]: int(((o["x_status"] == s) & keep).sum()) for s in range(7)})
print("b status:", {R.STATUS_NAMES[s]: int(((o["b_status"] == s) & keep).sum()) for s in range(7)})
ok = keep & (o["x_status"] == R.OK_EXACT)
dm = (o["x_delta"] == dsum).all(1)
pm = (o["x_pts"] == tp).all(1)
rm = (o["x_ranks"] == tr).all(1)
for code in (RC.RES_RON, RC.RES_TSUMO, RC.RES_DOUBLE_RON, RC.RES_EXHAUSTIVE):
    m = ok & (o["code"] == code)
    print(f"  code {RC.RES_NAMES[code]:<11} n={int(m.sum()):5d} delta match {dm[m].mean():.4f} pts match {pm[m].mean():.4f} ranks match {rm[m].mean():.4f}")
bad = np.flatnonzero(ok & ~dm)
print("delta mismatches:", len(bad))
for i in bad[:25]:
    print(f"  code={RC.RES_NAMES[int(o['code'][i])]} nwin={o['n_win'][i]} riichi_win={o['n_riichi_win'][i]} m_kan={o['m_kan'][i]} "
          f"nd_rec={o['nd_rec'][i]} nura={o['nura_rec'][i]} mine={o['x_delta'][i].tolist()} true={dsum[i].tolist()}")
# 杠宝牌个数的规则与记录
mk = ok & (o["m_kan"] >= 0)
print("kan count: rule == recorded-1:", int((o["m_kan"][mk] == o["nd_rec"][mk] - 1).sum()), "of", int(mk.sum()),
      "; with a kan:", int(((o["nd_rec"] > 1) | (o["m_kan"] > 0))[mk].sum()))
# 里宝个数
rw = ok & (o["n_riichi_win"] > 0)
print("ura count == nd_rec among riichi wins:", int((o["nura_rec"][rw] == o["nd_rec"][rw]).sum()), "of", int(rw.sum()))

# b 模式误差
yt = np.array([R.score_y(tp[i], tr[i], w) for i in range(len(games))])
bm = keep & (o["b_status"] <= R.OK_ENUM)
err = (o["b_ey"] - yt)[bm]
pre_rank = yd.pre_rank[games].astype(np.int64)
pre_pts = yd.pre_pts[games].astype(np.int64)
ytr = np.array([[R.ceil_k(pre_pts[i, s] - 25000) + w[pre_rank[i, s] - 1] for s in range(4)] for i in range(len(games))])
et = (ytr - yt)[bm]
print(f"b mode games {int(bm.sum())}: mean err {err.mean():+.3f} sd {err.std():.3f} rmse {np.sqrt((err ** 2).mean()):.3f} "
      f"corr {np.corrcoef(o['b_ey'][bm].ravel(), yt[bm].ravel())[0, 1]:.5f}")
print(f"truncated         : mean err {et.mean():+.3f} sd {et.std():.3f} rmse {np.sqrt((et ** 2).mean()):.3f} "
      f"corr {np.corrcoef(ytr[bm].ravel(), yt[bm].ravel())[0, 1]:.5f}")
print("x outcome ends the game by the rules:", int((o["x_endok"][ok] == 1).sum()), "of", int(ok.sum()))
a = ok & (o["x_add0"] >= 0) & (o["b_add0"] >= 0)


def cmp(label, m):
    act = o["x_add0"][m].astype(float)
    pc, pu = o["b_add0"][m], o["b_add0_uncond"][m]
    se = np.std(act - pc) / np.sqrt(max(1, m.sum()))
    print(f"  {label:<34} n={int(m.sum()):6d} actual {act.mean():.4f} | conditional on game end {pc.mean():.4f} (diff {act.mean() - pc.mean():+.4f}, se {se:.4f})"
          f" | unconditional {pu.mean():.4f}")


print("added han (kan dora + ura) of the first winner:")
cmp("all wins", a)
cmp("riichi win, no kan", a & (o["w0_riichi"] == 1) & (o["m_kan"] == 0))
cmp("riichi win, after a kan", a & (o["w0_riichi"] == 1) & (o["m_kan"] > 0))
cmp("no riichi, after a kan", a & (o["w0_riichi"] == 0) & (o["m_kan"] > 0))
pe = o["b_pend"][keep & (o["b_status"] <= R.OK_ENUM) & (o["b_nout"] > 1)]
print(f"enumerated last hands: P(game ends) under uniform draws: mean {pe.mean():.4f}, share < 1: {(pe < 1).mean():.4f}")
