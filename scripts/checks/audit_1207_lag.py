# -*- coding: utf-8 -*-
"""总控（2026-12-07）：玉之间“其后的成绩高于估计 2 到 3.5 分”是哪一种原因。
(甲) 账号的成绩随记录往后在升：前半段 < 后半段 < 其后。
(乙) 检验的做法造成的：把一份长记录截到前 N 个，成品按“记录长度 N 的人群”取先验，
     而这些账号实际的记录更长，记录更长的人群平均更高，先验均值取低了。
对每个截断点：前 N 个里前一半的平均、后一半的平均、前 N 个的平均、其后 K 个的平均、成品第一部分的估计。
另把账号按“总记录长度”分成两半（刚好够长 与 远多于 N + K），看差是不是集中在总记录长的那一半。
王座之间并排。只输出汇总数。"""
import sys
import numpy as np
from riichiskill.ms.ind import p_eval as PE
from riichiskill.ms.ind import p_syn as SY

prm = PE.load_params()
MAXA = 2500


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def run(room, cuts, K):
    rec = SY.PRec(room, tech_source="ext")
    shown = False
    for N in cuts:
        ids = rec.ids_ge(N + K)
        ids = ids[(~rec.bad_acc[ids]) & (rec.cnt_tech[ids] >= N)]
        if len(ids) > MAXA:
            ids = np.random.default_rng(N).choice(ids, MAXA, replace=False)
        rows = []
        for a in ids:
            st = int(rec.start[a])
            a_in = slice(st, st + N)
            r = PE.evaluate_record(room=room, dates=rec.date[a_in], scores=rec.c[a_in], complete=(room == "throne"), p="main", level="old", account_fold=int(rec.fold[a]), params=prm)
            p1 = r["part1_results"]
            if not p1.get("ok"):
                continue
            if not shown:
                print(room, "第一部分的字段：", {k: (round(float(v), 3) if isinstance(v, (int, float, np.floating)) else type(v).__name__) for k, v in p1.items()})
                shown = True
            c = rec.c[st:st + N + K]
            tot = int(rec.start[a + 1] - st) if a + 1 < len(rec.start) else len(rec.c) - st
            rows.append((c[:N // 2].mean(), c[N // 2:N].mean(), c[:N].mean(), c[N:].mean(), p1["post_mean"], tot, (rec.date[st + N + K - 1] - rec.date[st]).astype("timedelta64[D]").astype(int)))
        A = np.array(rows, dtype=float)
        print(f"\n===== {room}，前 {N} 个 → 其后 {K} 个，账号 {len(A):,}；从第一个到最后一个半庄平均隔 {A[:, 6].mean():.0f} 天 =====")
        print(f"  前一半平均 {A[:, 0].mean():+.2f}，后一半平均 {A[:, 1].mean():+.2f}（后减前 {np.mean(A[:, 1] - A[:, 0]):+.2f}，标准误 {se(A[:, 1] - A[:, 0]):.2f}）")
        print(f"  前 N 个平均 {A[:, 2].mean():+.2f}，其后 K 个平均 {A[:, 3].mean():+.2f}（其后减前 N {np.mean(A[:, 3] - A[:, 2]):+.2f}，标准误 {se(A[:, 3] - A[:, 2]):.2f}）")
        print(f"  成品第一部分的估计平均 {A[:, 4].mean():+.2f}（估计减前 N 个的平均 {np.mean(A[:, 4] - A[:, 2]):+.2f}；其后减估计 {np.mean(A[:, 3] - A[:, 4]):+.2f}，标准误 {se(A[:, 3] - A[:, 4]):.2f}）")
        med = np.median(A[:, 5])
        for nm, g in (("总记录较短的一半", A[:, 5] <= med), ("总记录较长的一半", A[:, 5] > med)):
            B = A[g]
            print(f"  {nm}（总记录中位 {np.median(B[:, 5]):.0f} 个）：前 N 个平均 {B[:, 2].mean():+.2f}，其后 {B[:, 3].mean():+.2f}，估计 {B[:, 4].mean():+.2f}，其后减估计 {np.mean(B[:, 3] - B[:, 4]):+.2f}（标准误 {se(B[:, 3] - B[:, 4]):.2f}）")
        sys.stdout.flush()


W = sys.argv[1] if len(sys.argv) > 1 else "both"
if W in ("jade", "both"):
    run("jade", [100, 195, 390], 25)
if W in ("throne", "both"):
    run("throne", [200, 1000], 100)
