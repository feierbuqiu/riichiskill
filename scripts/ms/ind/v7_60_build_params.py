"""IND-4 第四步：生成成品参数文件 ~/riichiskill/ms/runs/ind4/params_product.json。

内容（全部为人群层面的数，不含任何个别账号编号或逐账号数据）：
  - IND-3 的四个人群表家族（王座之间；玉之间 p = 主值、低值、高值）
  - 扩展覆盖后的技术分人群表（syn_ext/tech_<房间>.json，未就绪则回退到 IND-3）
  - 扩展覆盖后的合成分 S、S₀ 人群表与系数（syn_ext/ 或 syn/）
  - 26 项打法特征的人群常数（consts_<房间>.npz）
  - 各修正口径的账号内方差 s² 与评分网络组技术分偏移
  - 第一步取舍（step1/decision_ext.json 或 decision.json）
  - 第二步向前看回归参数（各折 0、1 原样取自 step2/next_fits_<房间>_ext.json，并补算全部账号的 "all" 拟合供外部记录使用）
  - 第三步全人群合并 V_D 表与短窗口先验方差模式决策

用法：v7_run.sh v7_60_build_params.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from riichiskill.ms.ind import p_data as PD
from riichiskill.ms.ind import p_fwd as FW
from riichiskill.ms.ind import p_next as PN
from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_tests as PT
from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_tests as TT

# 复用 v7_40_next_level 的 build_rows 与 VARS，保证 "all" 拟合与交叉拟合 100% 同一口径
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v7_40_next_level as V40  # noqa: E402


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _add_all_next_fits(room: str, next_d: dict) -> dict:
    """给 next_fits_{room}{_ext}.json 的每个 K、每个变体补上全部账号的 'all' 拟合（外部记录用；折 0、1 保持原样）。"""
    P = PT.load_context(room)
    rec = P["rec"]
    co = FW.clean_co(room, np.load(P4.RUN / "co_throne_v4_tech.npz") if room == "throne" else FW.load_co(room), rec.bad_acc)
    co = {k: np.asarray(v) for k, v in co.items()}
    s2_all = float(P["s2f"]["all"])
    out = {}
    for ks, info in next_d.items():
        K = int(ks)
        R = V40.build_rows(room, K, rec, P, co)
        lo, hi = float(info["lo"]), float(info["hi"])
        fits_new = {}
        for nm, fdict in info["fits"].items():
            cols = fdict["cols"]
            byf = dict(fdict["by_fold"])
            if nm in V40.VARS:
                X = np.column_stack([R[c] for c in cols])
                ok = np.isfinite(X).all(1) & np.isfinite(R["o"])
                if int(ok.sum()) >= 40:
                    byf["all"] = PN.fit_vc(R["N"][ok], X[ok], R["o"][ok], s2_all / K, lo, hi)
            fits_new[nm] = dict(cols=cols, by_fold=byf)
        out[ks] = dict(lo=lo, hi=hi, use_S_next=bool(info.get("use_S_next", True)), s2K=info["s2K"], fits=fits_new)
        del R
    del P
    return out


def main():
    t0 = time.time()
    # 1. IND-3 基础人群表与账号内方差
    p3 = _load_json(WP.RUN / "params_windows.json")
    fams = p3["families"]
    s2 = p3["s2"]

    # 2. 技术分人群表、合成分人群表、系数、打法常数、组偏移
    tech = {}
    syn = {}
    coefs = {}
    consts = {}
    tech_gm = {}
    tech_ext_ready = {}
    tech_max = {}
    step1_use_S = {}
    step1_detail = {}
    step2_next = {}

    dec1_orig = _load_json(P4.RUN / "step1" / "decision.json") if (P4.RUN / "step1" / "decision.json").exists() else {}
    dec1_ext = _load_json(P4.RUN / "step1" / "decision_ext.json") if (P4.RUN / "step1" / "decision_ext.json").exists() else {}

    for room in ("throne", "jade"):
        ext_on = P4.tech_ext_active(room)
        tech_ext_ready[room] = ext_on
        tech_max[room] = P4.tech_max(room)
        sdir = P4.syn_dir(room)

        # 技术分人群表
        tp_path = sdir / f"tech_{room}.json"
        tech[room] = _load_json(tp_path) if tp_path.exists() else p3["tech"][room]

        # 系数与组偏移
        cS = _load_json(sdir / f"coefs_{room}_S.json")
        cS0 = _load_json(sdir / f"coefs_{room}_S0.json")
        coefs[room] = dict(S=cS, S0=cS0)
        tech_gm[room] = {str(k): float(v) for k, v in cS["group_offsets"].items()}

        # 打法常数（键名来自 style_{room}_meta.json，与 consts_{room}.npz 26 列一一对应）
        c = PD.load_consts(room)
        smeta = _load_json(P4.RUN / f"style_{room}_meta.json")
        consts[room] = dict(
            keys=[str(k) for k in smeta["keys"]],
            mu=[float(x) for x in c.mu],
            tau=[float(x) for x in c.tau],
            k=[float(x) for x in c.k],
        )

        # 合成分人群表
        if room == "throne":
            syn["throne"] = dict(
                S=_load_json(sdir / "syn_throne_all_S.json"),
                S0=_load_json(sdir / "syn_throne_all_S0.json"),
            )
        else:
            for ps in ("main", "low", "high"):
                syn[f"jade:{ps}"] = dict(
                    S=_load_json(sdir / f"syn_jade_{ps}_S.json"),
                    S0=_load_json(sdir / f"syn_jade_{ps}_S0.json"),
                )

        # 第一步取舍
        step1_use_S[room] = P4.use_S(room)
        step1_detail[room] = dec1_ext.get(room) if (ext_on and room in dec1_ext) else dec1_orig.get(room)

        # 第二步向前看回归（补 "all" 拟合）
        nf_path = P4.RUN / "step2" / f"next_fits_{room}{P4.ext_tag(room)}.json"
        nf_raw = _load_json(nf_path)
        step2_next[room] = _add_all_next_fits(room, nf_raw)
        P4.note(f"[v7_60] {room} 参数装入完成（ext={ext_on}，use_S={step1_use_S[room]}，K={list(step2_next[room])}）{P4.rss_mb()}", progress=False)

    # 3. 第三步 V_D 表与短窗口模式
    step3_vd = _load_json(P4.RUN / "step3" / "vd_table.json")
    step3_vmode = _load_json(P4.RUN / "step3" / "decision.json")

    out = dict(
        version="IND-4 成品评价 v1",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        p_sets=dict(P4.P_SETS),
        scale_note="玉之间的结果量是重建的终局成绩（IND-FINAL，2026-12-07）：参数、人群表、先验与三档 s² 都在终局成绩上重估，没有终局↔截断换算（不再有 alpha、beta）。",
        s2=s2,
        families=fams,
        tech=tech,
        syn=syn,
        coefs=coefs,
        style_consts=consts,
        tech_group_mean=tech_gm,
        tech_ext_ready=tech_ext_ready,
        tech_max=tech_max,
        step1_use_S=step1_use_S,
        step1_detail=step1_detail,
        step2_next=step2_next,
        step3_vd=step3_vd,
        step3_vmode=step3_vmode,
        step3_vd_eps=0.05,
        note="只含人群层面的汇总参数、拟合系数与常数，不含任何账号编号或个别账号数据。",
    )
    P4.PARAMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    P4.PARAMS_FILE.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    P4.note(f"第四步 参数文件已写出：{P4.PARAMS_FILE}（{P4.PARAMS_FILE.stat().st_size / 1e6:.2f} MB；ext={tech_ext_ready}；step1_use_S={step1_use_S}；{time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
