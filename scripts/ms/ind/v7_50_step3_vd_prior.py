"""IND-4 第三步（一）（二）：
（一）两段之差的人群方差 V_D：一律用全部账号的合并值（沿记录长度合并成一个常数，IND-3 的做法），带账号重抽样的 95% 区间；点估计为 0 的写明。
      王座之间“最近 1000 个”只有 N = 2000、3000 两格（IND-3 的表要求至少三格，没有拟合），这里用同样的办法按这两格合并。
（二）短窗口（最近 500 个、最近 1,000 个）的先验方差两种算法并排：
      (a) V_窗 = V_整段(N) + ½ V_D（窗口不短于记录时就是 V_整段(N)）；(b) 逐档平滑值（IND-3 的 V_day 平滑表）。
      检验：S₀ 的“全部账号”拆半检验（预测者 = 只用成绩记录、S₀；平滑表先验，prod），长记录档（王座之间 N ≥ 1500，玉之间抽到 ≥ 260 个）；
      事先写定的取舍规则：主要分半方式下（王座之间序号单双、玉之间打牌日单双），
      窗口 {最近 1000、最近 500} × 预测者 {只用成绩记录、S₀} 四个合并行的 |斜率 − 1| 之和较小的算法入选；两者之和相差不到 0.02 算持平，持平取 (a)（只有两个常数，不依赖逐档平滑）。
用法：v7_run.sh v7_50_step3_vd_prior.py [throne] [jade]
"""
import json
import sys
import time

import numpy as np

from riichiskill.ms.ind import p_paths as P4
from riichiskill.ms.ind import p_tests as PT
from riichiskill.ms.ind import w_paths as WP
from riichiskill.ms.ind import w_pop as PP
from riichiskill.ms.ind import w_smooth as SM
from riichiskill.ms.ind import w_tests as TT

B = 200
SEED = 20261221
VD_EPS = 0.05                                   # V_D 的点估计小于它算“为 0”（对应水平之差的标准差不到 0.22 分）
LONG_N = {"throne": 1500, "jade": 260}
WINS = ("w1000", "w500")
NAMES = ["results", "S0"]
WLAB = {"w1000": "最近1000", "w500": "最近500"}
PRIMARY = {"throne": "par", "jade": "day"}
TIE = 0.02


def pooled_const(cells: list) -> tuple[float, float, float]:
    """逐格的 V_D（全部账号 + 重抽样列）→ 沿记录长度合并成一个常数（IND-3 的 smooth_series：指数连接、0 次、权重 1/se²）；区间 = 重抽样各列各自合并后的 2.5%、97.5% 分位。"""
    M = np.array([c["V_D"] for c in cells])
    se = np.maximum(M[:, 3:].std(1, ddof=1), 1e-6)
    x = np.log([c["N"] for c in cells])
    pt = float(SM.smooth_series(x, M[:, 0], se, "exp", deg=0)["fitted"][0])
    bt = np.array([SM.smooth_series(x, M[:, r], se, "exp", deg=0)["fitted"][0] for r in range(3, M.shape[1])])
    return pt, float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))


def vd_table(rec_t, Wm_t) -> tuple[dict, list]:
    """V_D（全部账号的合并值）：房间 / 抽样比例组 / 窗口 → dict(pt, lo, hi, n_cells, n_acc, source)。"""
    out, lines = {}, []
    fams = [("throne", "all", "throne"), ("jade", "main", "jade:main"), ("jade", "low", "jade:low"), ("jade", "high", "jade:high")]
    for room, pname, key in fams:
        path = WP.RUN / "pop" / ("pop_throne_all.json" if room == "throne" else f"pop_jade_{pname}.json")
        pop = PP.Pop(json.loads(path.read_text(encoding="utf-8")))
        for lab in WINS:
            ks = [k for k in pop.series.get(lab, []) if "V_D" in pop.cells[k]]
            nacc = [pop.cells[k]["n_acc"] for k in ks]
            if pop.has(lab, "V_D"):
                f = pop.d["fits"][lab]["V_D"]
                pt, lo, hi, src = float(f["all"]["fitted"][0]), float(f["ci_lo"][0]), float(f["ci_hi"][0]), "IND-3 人群表"
            elif room == "throne" and rec_t is not None and len(ks) >= 2:
                cells = [PP.cell_stats(rec_t, N, w, Wm_t) for (N, w) in ks]
                pt, lo, hi = pooled_const(cells)
                src = "这里按 IND-3 的办法合并（IND-3 的表要求至少三格）"
            else:
                continue
            out[f"{key}:{lab}"] = dict(room=room, pset=pname, lab=lab, pt=pt, lo=lo, hi=hi, n_cells=len(ks), n_acc=nacc, zero=bool(pt < VD_EPS), source=src,
                                       cells=[[int(k[0]), int(k[1])] for k in ks])
            wn = {"w500": "最近 500 个 与其前 500 个", "w1000": "最近 1,000 个 与其前 1,000 个"}[lab]
            plab = {"main": "主值 0.13", "low": "低值 0.115", "high": "高值 0.165"}.get(pname, "")
            room_s = P4.ROOM_NAME[room] + (f"（p = {plab}）" if room == "jade" else "")
            samp_s = f"（抽到的 {ks[0][1]} 对 {ks[0][1]} 个）" if (room == "jade" and ks) else ""
            nacc_s = ", ".join(f"{a:,}" for a in nacc)
            zero_s = "0（看不出变化）" if pt < VD_EPS else "大于 0"
            lines.append(f"| {room_s} | {wn}{samp_s} | {pt:.3f} | [{lo:.3f}, {hi:.3f}] | {len(ks)}（{nacc_s}） | {zero_s} | {src} |")
    return out, lines


def make_vfun(pop_all, vd: dict):
    """算法 (a)：V_窗 = V_整段(N) + ½ V_D（窗口不短于记录时 = V_整段(N)）。vd[lab] = V_D 点估计。"""
    def f(lab, N, fold, w):
        Vw = pop_all.lookup("whole", N, "V_day", fold)
        if lab == "whole" or w is None or w >= N:
            return Vw
        return Vw + 0.5 * vd[lab]
    return f


def run_vmode(P, room, split, vm, vfun, Wb, csv, summ):
    """一种算法（vm = 'a' | 'b'）：每个窗口（最近 1000、最近 500）× 记录类（短、长）一个合并行。返回 {(lab, cls): Collector}。"""
    rec = P["rec"]
    cols = {}
    for lab in WINS:
        if lab not in P["spS0"].series:
            continue
        for cls, test in (("short", lambda N: N < LONG_N[room]), ("long", lambda N: N >= LONG_N[room])):
            col = PT.Collector(NAMES, B, calib=False)
            for (N, w) in P["spS0"].series[lab]:
                if not test(N):
                    continue
                ids, rows = PT.split_rows(rec, room, lab, N, w, split, P, "prod", False, vfun=vfun)
                if not rows:
                    continue
                col.start_cell()
                for r in rows:
                    col.add(r, Wb)
                col.end_cell(dict(N=N, w=w, n_acc=int(len(rows[0]["aidx"]))))
            if not col.cells:
                continue
            cols[(lab, cls)] = col
            PT.cell_csv(csv, room, f"vmode_{vm}_{cls}", split, "prod", lab, col, NAMES)
            summ.append(dict(room=room, split=split, vmode=vm, window=lab, cls=cls, **PT.pooled_summary(col, NAMES)))
    return cols


def score(cols: dict) -> tuple[float, dict]:
    """长记录合并行的 |斜率 − 1| 之和（窗口 × 预测者）。"""
    tot, det = 0.0, {}
    for lab in WINS:
        col = cols.get((lab, "long"))
        if col is None:
            continue
        pool = col.pooled()
        for n in NAMES:
            d = abs(pool[n]["slope"] - 1.0)
            det[f"{lab}:{n}"] = d
            tot += d
    return tot, det


def main():
    t0 = time.time()
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    dec = {}
    vd_all, vd_lines = {}, []
    # （一）V_D 表：王座之间“最近 1000”要用账号记录现算
    rec_t, Wm_t = None, None
    if "throne" in rooms:
        P0 = PT.load_context("throne")
        rec_t = P0["rec"]
        Wm_t = PP.weight_matrix(rec_t, B, SEED)
        vd_all, vd_lines = vd_table(rec_t, Wm_t)
        P_throne = P0
    else:
        vd_all, vd_lines = vd_table(None, None)
        P_throne = None
    s2t = TT.s2_params("throne")["all"]
    s2j = TT.s2_params("jade")["all"]
    hd = ["| 房间 | 对象 | V_D 的点估计 | 95% 区间 | 用到的格数（每格账号数） | 点估计 | 来源 |", "|---|---|---|---|---|---|---|"]
    P4.block("第三步（一）两段之差的人群方差 V_D：全部账号的合并值与区间", [
        "V_D = 两段（各 w 个半庄、紧挨着）水平之差的人群方差，由“最近一段、其前一段的按打牌日分半协方差”算得（V_最近 + V_其前 − 2 C，IND-3 的办法，不含噪声）；沿记录长度合并成一个常数，区间 = 账号重抽样 200 次的 2.5%、97.5% 分位。"
        f"点估计小于 {VD_EPS} 算 0（成品里写“看不出变化”，不输出概率，另给 V_D 取区间上限时的结果）。成品一律用这里的全部账号合并值，不按折取。"] + hd + vd_lines)
    # 在 V_D 取点估计与区间上限时，“最近 500 个与其前 500 个之差”的人群先验能被数据看到多少
    L = ["| 房间 | V_D 取 | 先验标准差（分） | 数据的噪声标准差（分；2 s² ÷ w 的平方根） | 看到真实变化的比例 R = V_D ÷ (V_D + 噪声方差) |", "|---|---|---|---|---|"]
    for key, nm, s2 in (("throne:w500", "王座之间", s2t), ("jade:main:w500", "玉之间 p = 0.13（完整记录按 500 个）", s2j)):
        if key in vd_all:
            v = vd_all[key]
            nv = 2.0 * s2 / 500.0
            for lab_, x in (("点估计", v["pt"]), ("区间上限", v["hi"])):
                L.append(f"| {nm} | {lab_} | {np.sqrt(max(x, 0)):.2f}（V_D = {x:.2f}） | {np.sqrt(nv):.2f} | {x / (x + nv):.1%} |")
    P4.block("第三步（一）最近 500 个与其前 500 个之差：数据能看到多少真实变化", [f"s² 取各房间的账号内方差（王座之间 {s2t:.0f}，玉之间旧格式修正的截断成绩 {s2j:.0f}），完整记录两段各 500 个半庄。"] + L)
    # （二）两种先验方差算法
    for room in rooms:
        P = P_throne if room == "throne" else PT.load_context(room)
        rec = P["rec"]
        Wm = Wm_t if room == "throne" else PP.weight_matrix(rec, B, SEED)
        Wb = Wm[:, 3:]
        key = "throne" if room == "throne" else "jade:main"
        vd = {lab: vd_all[f"{key}:{lab}"]["pt"] for lab in WINS if f"{key}:{lab}" in vd_all}
        vfun = make_vfun(P["pop_all"], vd)
        csv, summ = [], []
        splits = ("par", "day") if room == "throne" else ("day",)
        res = {}
        for split in splits:
            sname = {"par": "序号单双", "day": "打牌日单双"}[split]
            for vm, vf in (("a", vfun), ("b", None)):
                res[(split, vm)] = run_vmode(P, room, split, vm, vf, Wb, csv, summ)
            lines = []
            for vm in ("a", "b"):
                for (lab, cls), col in sorted(res[(split, vm)].items(), key=lambda kv: (kv[0][1] != "long", WINS.index(kv[0][0]))):
                    lines += PT.pooled_table(col, NAMES, f"{'(a) 整段 V + ½ V_D' if vm == 'a' else '(b) 逐档平滑值'}：{WLAB[lab]}，{'长记录' if cls == 'long' else '短记录'}")
            sa, da = score(res[(split, "a")])
            sb, db = score(res[(split, "b")])
            P4.block(f"第三步（二）短窗口先验方差的两种算法 {P4.ROOM_NAME[room]}（{sname}{'；主要' if split == PRIMARY[room] else '；参考'}）", [
                f"S₀ 的“全部账号”拆半检验，先验取平滑表（prod）；(a) V_窗 = V_整段(N) + ½ V_D（V_D 取全部账号的合并值：" + "，".join(f"{WLAB[k]} {v:.2f}" for k, v in vd.items()) + "）；(b) 逐档平滑值（IND-3 的 V_day 平滑表）；"
                f"长记录 = {'王座之间 N ≥ 1500' if room == 'throne' else '玉之间抽到 ≥ 260 个'}，短记录 = 其余；账号重抽样 {B} 次；通过 = 合并行的 80%、95% 覆盖与名义相差不超过 3 个百分点且斜率的 95% 区间含 1。",
                f"长记录四个合并行的 |斜率 − 1| 之和：(a) {sa:.3f}，(b) {sb:.3f}（" + "；".join(f"{k} (a) {da[k]:.3f} / (b) {db[k]:.3f}" for k in da) + "）。"] + PT.HEAD + lines)
        sa, da = score(res[(PRIMARY[room], "a")])
        sb, db = score(res[(PRIMARY[room], "b")])
        choice = "a" if (sa <= sb + TIE) else "b"
        dec[room] = dict(vmode=choice, sum_a=sa, sum_b=sb, detail_a=da, detail_b=db, primary_split=PRIMARY[room], vd=vd,
                         vd_ci={lab: [vd_all[f"{key}:{lab}"]["lo"], vd_all[f"{key}:{lab}"]["hi"]] for lab in vd})
        P4.write_csv(P4.results_dir() / f"step3_vmode_{room}.csv", csv)
        (P4.run_dir("step3") / f"summary_vmode_{room}.json").write_text(json.dumps(summ, ensure_ascii=False), encoding="utf-8")
        print(room, "完成", round(time.time() - t0), "秒", P4.rss_mb(), flush=True)
        del P, Wm, Wb
        if room == "throne":
            P_throne = P0 = rec_t = Wm_t = None
    vpth =P4.run_dir("step3") / "vd_table.json"
    vold = json.loads(vpth.read_text(encoding="utf-8")) if vpth.exists() else {}
    vold.update(vd_all)
    vpth.write_text(json.dumps(vold, ensure_ascii=False), encoding="utf-8")
    P4.write_csv(P4.results_dir() / "step3_vd_table.csv", [dict(room=v["room"], pset=v["pset"], window=v["lab"], V_D=v["pt"], V_D_lo=v["lo"], V_D_hi=v["hi"], n_cells=v["n_cells"],
                                                                 n_acc_per_cell="/".join(str(a) for a in v["n_acc"]), point_is_zero=int(v["zero"]), source=v["source"]) for v in vold.values()])
    old = {}
    pth = P4.run_dir("step3") / "decision.json"
    if pth.exists():
        old = json.loads(pth.read_text(encoding="utf-8"))
    old.update(dec)
    pth.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    L = ["| 房间 | (a) 之和 | (b) 之和 | 入选 | 规则 |", "|---|---|---|---|---|"]
    for room in ("throne", "jade"):
        if room in old:
            d = old[room]
            L.append(f"| {P4.ROOM_NAME[room]}（{'序号单双' if PRIMARY[room] == 'par' else '打牌日单双'}） | {d['sum_a']:.3f} | {d['sum_b']:.3f} | ({d['vmode']}) | 事先写定：之和较小者入选；相差不到 {TIE} 取 (a) |")
    P4.block("第三步（二）短窗口先验方差：取舍", ["长记录四个合并行（最近 1000、最近 500 × 只用成绩记录、S₀）的 |斜率 − 1| 之和。"] + L)
    CV, CR = [], []
    for key, nm in (("throne:w500", "王座之间（最近 500 个对其前 500 个）"), ("jade:main:w500", "玉之间 p = 0.13（抽到的 65 对 65 个，相当于完整记录 500 对 500）"),
                    ("jade:low:w500", "玉之间 p = 0.115"), ("jade:high:w500", "玉之间 p = 0.165")):
        if key in vold:
            v = vold[key]
            CV.append(f"{nm}：V_D = {v['pt']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]")
    for room in ("throne", "jade"):
        if room in old:
            d = old[room]
            CR.append(f"{P4.ROOM_NAME[room]}：长记录四行 |斜率 − 1| 之和 (a) {d['sum_a']:.3f}、(b) {d['sum_b']:.3f}，入选 ({d['vmode']})")
    zero_keys = [k for k, v in vold.items() if v["zero"]]
    P4.block("第三步 结论", [
        "（1）两段之差：成品一律用全部账号的合并值 V_D 并带区间（" + "；".join(CV) + "）；点估计小于 " + f"{VD_EPS}" + " 时不输出概率，写“看不出变化”，另给 V_D 取区间上限时的后验；"
        "逐折取值才会出现的 0（IND-3 复核的问题）在合并值里没有出现于“最近 500 个”：各房间各 p 的合并值都大于 0。点估计为 0 的合并值：" + ("、".join(zero_keys) if zero_keys else "无") + "。",
        "（2）短窗口：成品不再有“最近 200 个”；保留最近 500 个、最近 1,000 个；先验方差两种算法并排的结果 " + "；".join(CR) + "（(a) = 整段的 V + ½ V_D；(b) = 逐档平滑值）。",
        "（3）技术分覆盖：成品函数按窗口取信息——窗口内每个半庄都有技术分且有打法计数时用合成分 S；有打法计数但技术分不齐用 S₀；只有技术分没有打法计数时用 IND-3 的技术分版；都没有就只用成绩记录。"
        "技术分覆盖的长度只由数据里有没有技术分决定（人群表的最长档以外先验取最长档，不外推，报告里写明）。检验见 tests/ms/ind/test_ind_v7.py。"])
    print(f"完成 {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
