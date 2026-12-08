# -*- coding: utf-8 -*-
"""IND-FINAL 第 3 步（接在 v6_20 之后）：重建 ~/riichiskill/ms/runs/ind1/v3/co_e4_jade.npz。

这个文件是 IND-4 向前看检验（v7_33、v7_40）与成品参数（v7_60）的“账号 × 截断点”行表：
  a = 账号序号（Rec 里的次序，新表换了账号集合所以必须重建）、N = 截断点（前 N 个半庄是已知记录）、bin/fold/rem/has3 = 行的属性、
  o25、o100 = 其后紧接着 25、100 个（抽到的）半庄的修正后平均（结果量，终局成绩口径：ŷ − L_final 的平均）、
  m2/d2/s2T2、m3/d3/s2T3 = “IND-1 做法 2、3b”对照预测者的后验均值、后验标准差与噪声方差。
干净版重建（prepare_jade_clean.py）里 m2/m3 是占位：常数 V_ref = 15.0 的经验贝叶斯、μ 取全表均值；o25、o100 是截断口径。
这里的重建（全部在终局成绩口径、由新表与新人群表算出，不换算）：
  o25、o100 = 新表 rec.cs（ŷ − L_final 的前缀和）上的平均（同 prepare_jade_clean.py 的取法）；
  m2、d2 = 经验贝叶斯：先验 = 新人群表（pop_jade_main.json）整段窗口的平滑 μ(N)、V_day(N)，折 f 的账号用折 1−f 估的值（交叉，与评价函数一致），
           噪声方差 = s²(旧格式修正，新表上重估，折取法同 IND-3：折 0 的账号取 s2f["1"]、折 1 的账号取 s2f["0"]) ÷ N；
  m3、d3 = m2、d2（和干净版重建一样，3b 与 2 同一预测者；IND-1 原来的“带技术分”做法不再有，见报告）；
  s2T2 = s2T3 = 上面的 s²，f = 0（噪声项 (1+f)·s²/K 里的 f）。
  只有 a、N、bin、fold、rem、o25、o100、has3 进入 IND-4 的向前看回归；m2/d2/m3/d3/s2T* 只供“IND-1 做法 2、3b”两行对照。
has3 = 前 N 个半庄都有扩展技术分（ind4/ext/jade_tech_ext.npy 的有限值个数 ≥ N）。
用法：v6_run.sh final_11_build_co.py（先跑 v6_20_population.py jade --force）
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_tests as TT
from riichiskill.ms.ind.w_rec import Rec

CUTOFFS_N = (100, 150, 200, 225, 250, 275, 300, 350, 400, 450, 500, 550, 600, 650)       # 同 prepare_jade_clean.py（抽到的半庄数）
RUNS = Path.home() / "riichiskill" / "ms" / "runs"
PROJ = Path(__file__).resolve().parents[3]


def main() -> None:
    t0 = time.time()
    rec = Rec("jade", drop_nan=True, with_tech=False)
    te = np.load(RUNS / "ind4" / "ext" / "jade_tech_ext.npy")
    assert len(te) == rec.n_row, (len(te), rec.n_row)
    assert rec.n_dropped == 0
    cs_ht = np.r_[0, np.cumsum(np.isfinite(te))]
    cnt_tech = cs_ht[rec.start + rec.G] - cs_ht[rec.start]
    pop = TT.load_pop("jade", "main")
    s2f = TT.s2_params("jade")
    print(f"账号 {rec.n_acc:,}，半庄 {rec.n_row:,}；s²（旧格式修正）all {s2f['all']:.2f} 折0 {s2f['0']:.2f} 折1 {s2f['1']:.2f}；人群表整段 N 范围 {pop.range('whole')}", flush=True)

    cols = {k: [] for k in ("bin", "a", "N", "fold", "m2", "d2", "s2T2", "m3", "d3", "s2T3", "has3", "rem", "o25", "o100")}
    info = []
    for bi, N in enumerate(CUTOFFS_N):
        ids = np.flatnonzero(rec.G >= N + 100)
        if len(ids) < 20:
            continue
        s_a = rec.start[ids]
        x_in = (rec.cs[s_a + N] - rec.cs[s_a]) / float(N)
        o25 = (rec.cs[s_a + N + 25] - rec.cs[s_a + N]) / 25.0
        o100 = (rec.cs[s_a + N + 100] - rec.cs[s_a + N]) / 100.0
        fold = rec.fold[ids].astype(np.int64)
        mu = np.where(fold == 0, pop.lookup("whole", N, "mu", 1), pop.lookup("whole", N, "mu", 0))
        V = np.where(fold == 0, pop.lookup("whole", N, "V_day", 1), pop.lookup("whole", N, "V_day", 0))
        s2 = np.where(fold == 0, s2f["1"], s2f["0"])
        nv = s2 / float(N)
        w = V / (V + nv)
        m_eb = mu + w * (x_in - mu)
        d_eb = np.sqrt(V * nv / (V + nv))
        cols["bin"].append(np.full(len(ids), bi, np.int64))
        cols["a"].append(ids.astype(np.int64))
        cols["N"].append(np.full(len(ids), N, np.int64))
        cols["fold"].append(fold)
        cols["m2"].append(m_eb)
        cols["d2"].append(d_eb)
        cols["s2T2"].append(s2.astype(np.float64))
        cols["m3"].append(m_eb)
        cols["d3"].append(d_eb)
        cols["s2T3"].append(s2.astype(np.float64))
        cols["has3"].append((cnt_tech[ids] >= N).astype(np.int8))
        cols["rem"].append((rec.G[ids] - N).astype(np.int64))
        cols["o25"].append(o25)
        cols["o100"].append(o100)
        info.append(dict(N=int(N), rows=int(len(ids)), mu_f0=float(pop.lookup("whole", N, "mu", 0)), mu_f1=float(pop.lookup("whole", N, "mu", 1)),
                         V_f0=float(pop.lookup("whole", N, "V_day", 0)), V_f1=float(pop.lookup("whole", N, "V_day", 1)), shrink_w=float(w.mean()),
                         o25_mean=float(o25.mean()), o100_mean=float(o100.mean()), has3_share=float((cnt_tech[ids] >= N).mean())))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["f"] = np.zeros(len(out["a"]), np.float64)
    path = RUNS / "ind1" / "v3" / "co_e4_jade.npz"
    tmp = path.with_name("co_e4_jade_final_tmp.npz")
    np.savez(tmp, **{k: out[k] for k in ("bin", "a", "N", "fold", "f", "m2", "d2", "s2T2", "m3", "d3", "s2T3", "has3", "rem", "o25", "o100")})
    os.replace(tmp, path)
    for r in info:
        print(f"  N={r['N']:>3}  行 {r['rows']:>6,}  μ(折0/折1) {r['mu_f0']:+.3f}/{r['mu_f1']:+.3f}  V(折0/折1) {r['V_f0']:.2f}/{r['V_f1']:.2f}  收缩权重 {r['shrink_w']:.3f}  "
              f"o25 均值 {r['o25_mean']:+.3f}  o100 均值 {r['o100_mean']:+.3f}  has3 {r['has3_share']:.1%}", flush=True)
    meta = dict(version="IND-FINAL co_e4_jade", created=time.strftime("%Y-%m-%d %H:%M:%S"), rows=int(len(out["a"])), cutoffs=list(CUTOFFS_N), by_cutoff=info,
                s2_old=s2f, note="终局成绩口径，由新表与新人群表（pop_jade_main.json）重建；m3 = m2（3b 与 2 同一预测者）")
    (PROJ / "results" / "ind_final").mkdir(parents=True, exist_ok=True)
    (PROJ / "results" / "ind_final" / "co_e4_jade_final_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出 {path}：{len(out['a']):,} 行，{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    sys.exit(main())
