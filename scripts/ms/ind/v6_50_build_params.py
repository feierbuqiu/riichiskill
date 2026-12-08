"""IND-3 第四步：生成 evaluate_windows 用的参数文件 ~/riichiskill/ms/runs/ind3/params_windows.json。
内容：四个人群表家族（王座之间；玉之间 p = 主值、低值、高值）的平滑拟合与逐格表、两个房间的技术分版家族、每个修正口径的账号内方差、技术分的评分网络组偏移。
IND-FINAL（2026-12-07）：玉之间的结果量是重建的终局成绩，三档 s² 取终局成绩口径（w_paths.S2_JADE / w_tests.s2_params 读 runs/ind1/s2_jade_final.json），不再有终局↔截断换算 α、β。
只放人群层面的数；个别账号的数不进文件。用法：v6_run.sh v6_50_build_params.py
"""
import json
import time

import numpy as np

from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_tests as TT
from riichiskill.ms.ind.w_rec import Rec


def load(name):
    return json.loads((WP.RUN / "pop" / name).read_text(encoding="utf-8"))


def main():
    t0 = time.time()
    fams = {"throne": load("pop_throne_all.json"), "jade:main": load("pop_jade_main.json"), "jade:low": load("pop_jade_low.json"), "jade:high": load("pop_jade_high.json")}
    tech = {"throne": load("tech_throne.json"), "jade": load("tech_jade.json")}
    # 账号内方差（每个修正口径一个数；折 0、折 1 的值用于交叉评价）
    s_t = TT.s2_params("throne")
    ws = [c for c in fams["throne"]["cells"] if c["w"] == c["N"] and "s2" in c]
    num = sum(c["n_acc"] * c["s2_raw"]["all"] for c in ws)
    den = sum(c["n_acc"] * c["s2"]["all"] for c in ws)
    ratio = num / den                                  # 同一批格里未修正与修正后的账号内方差之比（IND-1 口径的 s² 乘上它 = 未修正的 s²）
    raw_t = s_t["all"] * ratio
    s_j = TT.s2_params("jade")
    s2 = {"throne": {"corrected": s_t, "raw": {"all": raw_t, "0": s_t["0"] * ratio, "1": s_t["1"] * ratio}},
          "jade": {"old": s_j, "raw": WP.S2_JADE["raw"], "full": WP.S2_JADE["full"]}}
    gm = {}
    for room in ("throne", "jade"):
        rec = Rec(room, with_tech=True)
        ht = ~np.isnan(rec.tech_row)
        g = rec.grp_acc[rec.aidx]
        gm[room] = {str(k): float(rec.tech_row[ht & (g == k)].mean()) for k in (0, 1) if (ht & (g == k)).any()}
        del rec
    out = dict(version="IND-3 窗口评价 v1", created=time.strftime("%Y-%m-%d %H:%M:%S"), families=fams, tech=tech, s2=s2, tech_group_mean=gm,
               p_sets=WP.P_SETS,
               note="每个修正口径一个 s²（玉之间：终局成绩口径，三档在新表上重估；王座之间未修正 = IND-1 口径的 s² × 同批格里的方差比）；技术分偏移 = 评分网络组的逐半庄技术分平均；只含人群层面的数。")
    path = WP.RUN / "params_windows.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"写出 {path}（{path.stat().st_size / 1e6:.2f} MB）；s²：王座之间 修正后 {s_t['all']:.1f}，未修正 {raw_t:.1f}（方差比 {ratio:.4f}）；玉之间 旧格式 {s_j['all']:.1f}、未修正 {WP.S2_JADE['raw']:.0f}、完整信息 {WP.S2_JADE['full']:.0f}；"
          f"技术分组偏移 {gm}；{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
