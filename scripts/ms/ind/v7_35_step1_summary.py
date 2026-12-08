"""IND-4 第一步（总表）：把拆半检验与向前看检验的汇总 JSON（~/riichiskill/ms/runs/ind4/step1/summary_*.json）排成“四种信息并排”的总表，
并列出没通过事先写定的检验线的合并行（覆盖与名义相差超过 3 个百分点、斜率的 95% 区间不含 1）。只有人群层面的数。
扩展技术分（总控 2026-12-05 17:35 补充）就绪的房间：读 summary_*_<房间>_ext.json（技术分覆盖到更长记录；系数与人群表重估），
  原覆盖档（N ≤ 原表覆盖长度）与新档分开列（窗口列写“，新档”）；进度段标题加“（扩展覆盖）”，旧段保留；S 对技术分的取舍按原覆盖档与新档各记一次（decision_ext.json）。
用法：v7_run.sh v7_35_step1_summary.py [throne] [jade]
"""
import json
import sys

from riichiskill.ms.ind import p_paths as P4

WLAB = {"whole": "整段", "w1000": "最近1000", "w500": "最近500"}
PN = {"results": "只用成绩记录", "tech": "加技术分", "S": "加合成分 S", "S0": "只用打法 S₀"}


def fm(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def load(kind, room):
    f = P4.RUN / "step1" / f"summary_{kind}_{room}{P4.ext_tag(room)}.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else []


def wl(it):
    """窗口列：窗口名；新档（扩展技术分才有的更长记录）加“，新档”。"""
    return WLAB[it["window"]] + ("，新档" if it.get("cover") == "ext" else "")


def ok_mark(p):
    return "是" if p["ok"] else "否"


def four_rows(items):
    L = ["| 检验 | 窗口 | 行数 | 后验标准差：只用成绩记录 / 技术分 / S / S₀ | 标准差比值（对只用成绩记录）：技术分 / S / S₀ | 均方误差差（只用成绩记录 − 本行）：技术分 / S / S₀ | S 对技术分：标准差比值 | S 对技术分：均方误差差（技术分 − S）[95%] | 通过：只用成绩记录 / 技术分 / S / S₀ |",
         "|---|---|---|---|---|---|---|---|---|"]
    for it in items:
        pr, pa = it["pred"], it["pair"]
        L.append(f"| {it['label']} | {wl(it)} | {pr['results']['n']:,.0f} | " + " / ".join(f"{pr[n]['sd']:.2f}" for n in ("results", "tech", "S", "S0")) + " | "
                 + " / ".join(f"{pa['results-' + n]['sd_ratio'][0]:.3f}" for n in ("tech", "S", "S0")) + " | "
                 + " / ".join(f"{pa['results-' + n]['mse_diff'][0]:.2f}" for n in ("tech", "S", "S0")) + f" | {pa['tech-S']['sd_ratio'][0]:.3f} [{pa['tech-S']['sd_ratio'][1]:.3f}, {pa['tech-S']['sd_ratio'][2]:.3f}] | "
                 + f"{fm(pa['tech-S']['mse_diff'])} | " + " / ".join(ok_mark(pr[n]) for n in ("results", "tech", "S", "S0")) + " |")
    return L


def verdict(t):
    return "S 更准" if t[1] > 0 else ("技术分更准" if t[2] < 0 else "看不出差别")


def long_table(room):
    """S₀ 在长记录上：拆半检验（主：cell）里指定的 N（整段窗口）逐格行，来自 results/ind4/test_split_{room}{_ext}.csv。"""
    import csv
    f = P4.results_dir() / f"test_split_{room}{P4.ext_tag(room)}.csv"
    rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    want = (1500, 2000, 3000) if room == "throne" else (260, 390)
    L = ["| N（单位） | 账号 | 行数 | 80% / 95% 覆盖：只用成绩记录 | 80% / 95% 覆盖：S₀ | 斜率 [95%]：只用成绩记录 | 斜率 [95%]：S₀ | 通过：只用成绩记录 / S₀ | 均方误差差（只用成绩记录 − S₀）[95%] | 标准差比值 |", "|---|---|---|---|---|---|---|---|---|---|"]
    prim = "par" if room == "throne" else "day"
    for N in want:
        sel = [r for r in rows if r["test"] == "split_s0all_long" and r["mode"] == "cell" and r["split"] == prim and r["window"] == "whole" and int(r["N"]) == N]
        a = next(r for r in sel if r["predictor"] == "results")
        b = next(r for r in sel if r["predictor"] == "S0")
        g = lambda r, k: float(r[k])
        L.append(f"| {N} | {int(a['n_acc']):,} | {int(a['n_rows']):,} | {g(a, 'cov80'):.1%} / {g(a, 'cov95'):.1%} | {g(b, 'cov80'):.1%} / {g(b, 'cov95'):.1%} | "
                 f"{g(a, 'slope'):.2f} [{g(a, 'slope_lo'):.2f}, {g(a, 'slope_hi'):.2f}] | {g(b, 'slope'):.2f} [{g(b, 'slope_lo'):.2f}, {g(b, 'slope_hi'):.2f}] | "
                 f"{'是' if int(a['ok']) else '否'} / {'是' if int(b['ok']) else '否'} | {g(b, 'mse_diff_vs_results'):.2f} [{g(b, 'mse_diff_lo'):.2f}, {g(b, 'mse_diff_hi'):.2f}] | {g(b, 'sd_ratio_vs_results'):.3f} |")
    return L


def decision(rooms):
    """S 对技术分的取舍：规则事先写定——主检验（拆半、cell）的各窗口合并行里，均方误差差（技术分 − S）的 95% 区间下端都 > 0 才用 S，否则用技术分。
    扩展覆盖的房间：原覆盖档的合并行与新档的合并行各按同一规则记一次（各自的合并行都要满足）。返回 {房间: {"orig": 是否用 S, "ext": 是否用 S（没有新档 = None）}}。"""
    L = ["| 房间 | 检验 | 窗口 | 均方误差差（技术分 − S）[95%] | 标准差比值 S/技术分 | 判断 |", "|---|---|---|---|---|---|"]
    out = {}
    for room in rooms:
        prim = "par" if room == "throne" else "day"
        sp, fw = load("split", room), load("forward", room)
        main_ok = {"orig": [], "ext": []}
        for it in sp:
            if it["test"] == "split_four" and it["split"] == prim and it["mode"] in ("cell", "prod"):
                pa = it["pair"]["tech-S"]
                lab = f"拆半（{'序号单双' if prim == 'par' else '打牌日单双'}；{it['mode']}）" + ("[主]" if it["mode"] == "cell" else "[副]")
                L.append(f"| {P4.ROOM_NAME[room]} | {lab} | {wl(it)} | {fm(pa['mse_diff'])} | {pa['sd_ratio'][0]:.3f} | {verdict(pa['mse_diff'])} |")
                if it["mode"] == "cell":
                    main_ok[it.get("cover", "orig")].append(pa["mse_diff"][1] > 0)
        for it in fw:
            if it["test"].startswith("fwd_four"):
                pa = it["pair"]["tech-S"]
                L.append(f"| {P4.ROOM_NAME[room]} | 向前看 K = {it['test'].split('_K')[1]}（prod）[副] | {wl(it)} | {fm(pa['mse_diff'])} | {pa['sd_ratio'][0]:.3f} | {verdict(pa['mse_diff'])} |")
        out[room] = dict(orig=all(main_ok["orig"]) if main_ok["orig"] else None, ext=all(main_ok["ext"]) if main_ok["ext"] else None)
    return L, out


def main():
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    fails = {r: [] for r in rooms}
    for room in rooms:
        xt = P4.ext_title(room)
        sp = load("split", room)
        fw = load("forward", room)
        if not sp or not fw:
            continue
        prim = "par" if room == "throne" else "day"
        sname = {"par": "序号单双", "day": "打牌日单双"}
        items = []
        for it in sp:
            if it["test"] == "split_four" and it["mode"] == "cell" and it["split"] == prim:
                items.append(dict(it, label=f"拆半（{sname[it['split']]}；cell）[主]"))
        for it in sp:
            if it["test"] == "split_four" and it["mode"] == "prod" and it["split"] == prim:
                items.append(dict(it, label=f"拆半（{sname[it['split']]}；prod）"))
        for it in fw:
            if it["test"].startswith("fwd_four"):
                K = it["test"].split("_K")[1]
                items.append(dict(it, label=f"向前看 K = {K}（prod）"))
        if room == "throne":
            for it in sp:
                if it["test"] == "split_four" and it["mode"] == "cell" and it["split"] == "day":
                    items.append(dict(it, label="拆半（打牌日单双；cell）[另加]"))
        lines = four_rows(items)
        P4.block(f"第一步 总表：四种信息并排 {P4.ROOM_NAME[room]}{xt}（有技术分的账号；窗口 = 整段、最近 1000、最近 500）", [
            "后验标准差 = 窗口水平后验标准差的平均；标准差比值 < 1 表示后验更窄；均方误差差 > 0 表示本行比只用成绩记录更准（95% 区间见各检验的明细表）；"
            "S 对技术分的均方误差差 > 0 表示 S 比技术分更准，区间含 0 表示看不出差别；通过 = 合并行的 80%、95% 覆盖与名义相差不超过 3 个百分点且斜率的 95% 区间含 1。"
            + (f"扩展覆盖：技术分覆盖到 N = {P4.TECH_MAX[room]}；原覆盖档（N ≤ {P4.TECH_MAX_ORIG[room]}）与新档分开合并，新档的行窗口列写“，新档”。" if xt else "")] + lines)
        L2 = ["| 检验 | 窗口 | 记录 | 行数 | 后验标准差：只用成绩记录 / S₀ | 标准差比值 [95%] | 均方误差差（只用成绩记录 − S₀）[95%] | 斜率 [95%]：只用成绩记录 / S₀ | 通过：只用成绩记录 / S₀ |", "|---|---|---|---|---|---|---|---|---|"]
        sel = [it for it in sp if it["test"] == "split_s0all" and it["mode"] == "cell" and it["split"] == prim]
        sel2 = [it for it in fw if it["test"].startswith("fwd_s0all")]
        for it, lab in [(i, f"拆半（{sname[prim]}；cell）[主]") for i in sel] + [(i, f"向前看 K = {i['test'].split('_K')[1]}（prod）") for i in sel2]:
            pr, pa = it["pred"], it["pair"]["results-S0"]
            L2.append(f"| {lab} | {wl(it)} | {'长' if it['cls'] == 'long' else '短'} | {pr['results']['n']:,.0f} | {pr['results']['sd']:.2f} / {pr['S0']['sd']:.2f} | {fm(pa['sd_ratio'], 3)} | {fm(pa['mse_diff'])} | "
                      f"{fm(pr['results']['slope'])} / {fm(pr['S0']['slope'])} | {ok_mark(pr['results'])} / {ok_mark(pr['S0'])} |")
        P4.block(f"第一步 总表：S₀ 对只用成绩记录（全部账号）{P4.ROOM_NAME[room]}{xt}", [
            f"被检验账号 = 打满 N 个半庄的全部账号（含没有技术分的）；短记录 N < {1500 if room == 'throne' else 260}，长记录 N ≥ {1500 if room == 'throne' else 260}"
            f"（{'半庄' if room == 'throne' else '抽到的半庄'}）；均方误差差 > 0 表示 S₀ 比只用成绩记录更准。"] + L2)
        for arr in (sp, fw):
            for it in arr:
                for n, p in it["pred"].items():
                    if not p["ok"]:
                        why = ", ".join(x for x, f in (("80% 覆盖", p["ok80"]), ("95% 覆盖", p["ok95"]), ("斜率", p["ok_slope"])) if not f)
                        cls = ("，" + ("长" if it["cls"] == "long" else "短")) if "cls" in it else ""
                        sp_ = ("/" + it["split"]) if "split" in it else ""
                        fails[room].append(f"| {P4.ROOM_NAME[room]} | {it['test']}{sp_} | {it['mode']} | {wl(it)}{cls} | {PN[n]} | {p['cov80']:.1%} / {p['cov95']:.1%} | {fm(p['slope'])} | {why} |")
        P4.block(f"第一步 没通过事先写定的检验线的合并行 {P4.ROOM_NAME[room]}{xt}", ["通过线：合并行的名义 80%、95% 覆盖与名义相差不超过 3 个百分点；斜率的 95% 区间含 1。下面是没有通过的行，不是调到通过为止的结果。",
                 "| 房间 | 检验 | 先验 | 窗口 | 预测者 | 80% / 95% 覆盖 | 斜率 [95%] | 没通过的线 |", "|---|---|---|---|---|---|---|---|"] + fails[room])
        P4.block(f"第一步 S₀ 在长记录上（整段窗口，拆半检验 主：cell）{P4.ROOM_NAME[room]}{xt}", [
            f"被检验账号 = 打满 N 个{'半庄' if room == 'throne' else '抽到的半庄'}的全部账号；先验 = 该格在被检验账号里另一折的逐格值；均方误差差 > 0 表示 S₀ 比只用成绩记录更准；各窗口的向前看长记录合并行见上面的总表。"] + long_table(room))
    rr = [r for r in rooms if load("split", r)]
    for ext in (False, True):
        rs = [r for r in rr if bool(P4.ext_tag(r)) == ext]
        if not rs:
            continue
        L, use_s = decision(rs)
        if not ext:
            flat = {r: bool(v["orig"]) for r, v in use_s.items()}
            P4.block("第一步 S 对技术分：取舍", [
                "规则事先写定：主检验（拆半、cell）各窗口合并行里，均方误差差（技术分 − S）的 95% 区间下端都 > 0 才在成品里用 S（技术分齐全的窗口），否则用技术分；其余行（prod 先验、向前看）只作参考，区间含 0 写“看不出差别”。",
                f"结论：{'; '.join(P4.ROOM_NAME[r] + ' → ' + ('用 S' if v else '用技术分') for r, v in flat.items())}。"] + L)
            f = P4.run_dir("step1") / "decision.json"
            old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            old.update(flat)
            f.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
        else:
            def vtxt(v):
                return "（没有）" if v is None else ("用 S" if v else "用技术分")
            P4.block("第一步 S 对技术分：取舍（扩展覆盖）", [
                "规则同上（事先写定）：主检验（拆半、cell）各窗口合并行里，均方误差差（技术分 − S）的 95% 区间下端都 > 0 才用 S，否则用技术分；扩展覆盖下原覆盖档的合并行与新档的合并行各按这条规则记一次。",
                "结论：" + "；".join(f"{P4.ROOM_NAME[r]}：原覆盖档 → {vtxt(v['orig'])}，新档 → {vtxt(v['ext'])}" for r, v in use_s.items()) + "。"] + L)
            f = P4.run_dir("step1") / "decision_ext.json"
            old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            old.update(use_s)
            f.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    print("完成", flush=True)


if __name__ == "__main__":
    main()
