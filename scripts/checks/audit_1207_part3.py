# -*- coding: utf-8 -*-
"""总控（2026-12-07）：成品第三部分（预计接下来的水平）在哪些记录长度不出数，原因字段是什么。只输出汇总数。"""
import collections
import numpy as np
from riichiskill.ms.ind import p_eval as PE
from riichiskill.ms.ind import p_syn as SY

prm = PE.load_params()
for room, cuts in (("jade", [65, 100, 130, 195, 260, 390]), ("throne", [200, 500, 1000, 2000])):
    rec = SY.PRec(room, tech_source="ext")
    for N in cuts:
        ids = rec.ids_ge(N)
        ids = ids[~rec.bad_acc[ids]][:200]
        cnt = collections.Counter()
        keys = None
        for a in ids:
            st = int(rec.start[a])
            a_in = slice(st, st + N)
            r = PE.evaluate_record(room=room, dates=rec.date[a_in], scores=rec.c[a_in], complete=(room == "throne"), p="main", level="old", account_fold=int(rec.fold[a]), params=prm)
            p3 = r["part3_next"]
            if p3.get("ok"):
                hz = p3.get("horizons", {})
                keys = sorted(hz.keys(), key=lambda z: float(z))
                cnt["出数，区间档 " + ",".join(keys)] += 1
            else:
                cnt["不出数：" + str({k: v for k, v in p3.items() if k != "ok"})[:160]] += 1
        print(f"{room} N = {N}：", dict(cnt))
