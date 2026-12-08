"""IND-4 第二步（总表）：预计接下来的水平——回归与 IND-1 做法 2、3b 的并排结论，以及没通过事先写定的检验线的合并行；写 step2/decision.json 供成品取用。
规则（任务单）：用更准的；配对均方误差差的 95% 区间含 0 算持平，持平用回归。
扩展技术分（总控 2026-12-05 17:35 补充）就绪的房间：读 summary_next_<房间>_ext.json，“有 S 的行”分原覆盖档与新档；进度段标题加“（扩展覆盖）”，旧段保留；写 step2/decision_ext.json。
用法：v7_run.sh v7_41_next_summary.py [throne] [jade]
"""
import json
import sys

from riichiskill.ms.ind import p_paths as P4

CN = {"ind1_2": "IND-1 做法 2", "ind1_3b": "IND-1 做法 3b", "reg_P0": "回归 P0", "reg_P1": "回归 P1", "reg_P2": "回归 P2", "reg_P2t": "回归 P2t", "reg_P3": "回归 P3", "reg_prod": "回归（成品取法）",
      "reg_R0": "回归 R0", "reg_R1": "回归 R1", "reg_R2": "回归 R2"}
SETNAME = {"A_all": "全部行", "A_short": "全部行，短记录", "A_long": "全部行，长记录", "B_tech": "有 S 的行（技术分齐全）", "B_all": "有 S 的行（技术分齐全）",
           "B_orig": "有 S 的行，原覆盖档", "B_ext": "有 S 的行，新档", "D_all": "记录长于技术分段、早期技术分齐全的行", "D_short": "…短记录", "D_long": "…长记录"}


def load(room):
    return json.loads((P4.RUN / "step2" / f"summary_next_{room}{P4.ext_tag(room)}.json").read_text(encoding="utf-8"))


def fm(t, d=2):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def verdict(t):
    """t = 均方误差差（参照 − 回归）[点, 下, 上]；> 0 = 回归更准。"""
    return "回归更准" if t[1] > 0 else ("IND-1 更准" if t[2] < 0 else "持平")


def use_s_next(room):
    """向前看回归里技术分齐全的整段窗口用 S（P2）还是技术分（P2t）：v7_40 里同一批行上的配对检验定的（写在 next_fits_*.json）。"""
    f = P4.RUN / "step2" / f"next_fits_{room}{P4.ext_tag(room)}.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    return bool(next(iter(d.values())).get("use_S_next", P4.use_S(room)))


def main_name_of(room, rs):
    if rs.startswith("B_"):
        return "reg_P2" if use_s_next(room) else "reg_P2t"
    return "reg_P3" if rs.startswith("D_") else "reg_prod"


def main():
    rooms = [a for a in sys.argv[1:] if a in ("throne", "jade")] or ["throne", "jade"]
    dec, fails = {}, {}
    for room in rooms:
        xt = P4.ext_title(room)
        S = load(room)
        L = ["| K | 行集 | 行数 | 回归（成品取法 / P2 / P2t / P3）对 IND-1 做法 3b：均方误差差 [95%] | 判断 | 回归 P0 对 IND-1 做法 2 [95%] | 判断 | 回归 P1 对 IND-1 做法 2 [95%] | 判断 | 通过（回归 / 做法 3b / 做法 2）|", "|---|---|---|---|---|---|---|---|---|---|"]
        dec[room] = {"use_S_next": use_s_next(room)}
        fails[room] = []
        for it in S:
            if it["rowset"].startswith("C_"):
                continue
            K, rs, pr = it["K"], it["rowset"], it["pred"]
            main_name = main_name_of(room, rs)
            if main_name not in pr:
                continue
            a = pr[main_name]["diff_3b"]
            p0 = pr["reg_P0"]["diff_ref"]
            p1 = pr["reg_P1"]["diff_ref"]
            okm = "是" if pr[main_name]["ok"] else "否"
            ok3 = "是" if pr["ind1_3b"]["ok"] else "否"
            ok2 = "是" if pr["ind1_2"]["ok"] else "否"
            L.append(f"| {K} | {SETNAME[rs]} | {pr['ind1_2']['n']:,.0f} | {fm(a)} | {verdict(a)} | {fm(p0)} | {verdict(p0)} | {fm(p1)} | {verdict(p1)} | {okm} / {ok3} / {ok2} |")
            if rs in ("A_short", "A_long"):
                dec[room].setdefault(str(K), {})[rs.split("_")[1]] = dict(vs_3b=verdict(a), vs_3b_diff=a, P0_vs_2=verdict(p0), P1_vs_2=verdict(p1))
            for nm, p in pr.items():
                if not p["ok"]:
                    why = "斜率区间不含 1" if not (p["slope"][1] <= 1.0 <= p["slope"][2]) else "覆盖偏离超过 3 个百分点"
                    fails[room].append(f"| {P4.ROOM_NAME[room]} | K = {K} | {SETNAME[rs]} | {CN[nm]} | {p['cov80']:.1%} / {p['cov95']:.1%} | {fm(p['slope'])} | {why} |")
        us = use_s_next(room)
        P4.block(f"第二步 总表：预计接下来的水平，回归与 IND-1 做法并排 {P4.ROOM_NAME[room]}{xt}", [
            "均方误差差 = IND-1 的均方误差 − 回归的均方误差（账号重抽样 200 次的 95% 区间）；> 0 表示回归更准，区间含 0 算持平（持平用回归）。回归（成品取法）：整段技术分齐全用 "
            + ("P2（整段的成绩与合成分 S 的后验均值）" if us else "P2t（整段的成绩与技术分的后验均值）") + "，"
            "记录长于技术分段且早期技术分齐全用 P3（整段 S₀ 的后验均值 + 早期技术分段的 S 的后验均值），否则 P1（S₀）；P0 = 只用成绩记录。"] + L)
        L2 = ["| K | 行集 | 窗口（等价） | P0：不加 − 加“最近 − 整段” [95%] | P1：不加 − 加 [95%] |", "|---|---|---|---|---|"]
        for it in S:
            if it["rowset"].startswith("C_") and it["rowset"].endswith("_all"):
                L2.append(f"| {it['K']} | 全部行 | 最近 {it['rowset'].split('_')[1]} 个 | {fm(it['rec_gain']['P0'])} | {fm(it['rec_gain']['P1'])} |")
        P4.block(f"第二步 总表：加“最近 − 整段”项是否更准 {P4.ROOM_NAME[room]}{xt}", ["均方误差差 > 0 表示加了更准，区间含 0 表示看不出差别（看不出差别就不加，用更简单的）。"] + L2)
    ext_rooms = [r for r in rooms if P4.ext_tag(r)]
    if ext_rooms:
        for r in ext_rooms:
            P4.block(f"第二步 没通过事先写定的检验线的合并行 {P4.ROOM_NAME[r]}{P4.ext_title(r)}", ["| 房间 | K | 行集 | 预测者 | 80% / 95% 覆盖 | 斜率 [95%] | 没通过的线 |", "|---|---|---|---|---|---|---|"] + fails[r])
    if len(ext_rooms) < len(rooms):
        P4.block("第二步 没通过事先写定的检验线的合并行", ["| 房间 | K | 行集 | 预测者 | 80% / 95% 覆盖 | 斜率 [95%] | 没通过的线 |", "|---|---|---|---|---|---|---|"] + [x for r in rooms if r not in ext_rooms for x in fails[r]])
    conclusion(dec, rooms)
    for ext in (False, True):
        rs_ = [r for r in rooms if bool(P4.ext_tag(r)) == ext]
        if not rs_:
            continue
        f = P4.run_dir("step2") / ("decision_ext.json" if ext else "decision.json")
        old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        old.update({r: dec[r] for r in rs_})
        f.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    print("完成", flush=True)


def conclusion(dec, rooms):
    """第二步结论：各房间、各 K 上，回归（成品取法 / P2 / P2t / P3）对 IND-1 做法 3b、回归 P0 对做法 2、回归 P1 对做法 2 的胜负个数；加“最近 − 整段”项的胜负个数。"""
    L = ["| 房间 | K | 比较 | 回归更准的行集个数 | 持平 | IND-1 更准 | 说明 |", "|---|---|---|---|---|---|---|"]
    for room in rooms:
        S = load(room)
        for K in sorted({it["K"] for it in S}):
            cnt = {"vs3b": [0, 0, 0], "P0": [0, 0, 0], "P1": [0, 0, 0]}
            lose = []
            for it in S:
                if it["K"] != K or it["rowset"].startswith("C_"):
                    continue
                pr, rs = it["pred"], it["rowset"]
                main_name = main_name_of(room, rs)
                for key, t in (("vs3b", pr[main_name]["diff_3b"]), ("P0", pr["reg_P0"]["diff_ref"]), ("P1", pr["reg_P1"]["diff_ref"])):
                    v = verdict(t)
                    cnt[key][0 if v == "回归更准" else (1 if v == "持平" else 2)] += 1
                    if v == "IND-1 更准":
                        lose.append(f"{key}:{SETNAME[rs]}")
            for key, nm in (("vs3b", "回归（成品取法 / P2 / P2t / P3）对 IND-1 做法 3b"), ("P0", "回归 P0（只用成绩记录）对 IND-1 做法 2"), ("P1", "回归 P1（加 S₀）对 IND-1 做法 2")):
                c = cnt[key]
                note = ("IND-1 更准的行集：" + "；".join(x.split(":", 1)[1] for x in lose if x.startswith(key))) if c[2] else ""
                L.append(f"| {P4.ROOM_NAME[room]}{P4.ext_title(room)} | {K} | {nm} | {c[0]} | {c[1]} | {c[2]} | {note} |")
    G = ["| 房间 | K | 窗口 | 加“最近 − 整段”更准（区间在 0 的一侧）| 看不出差别 | 加了反而更不准 |", "|---|---|---|---|---|---|"]
    for room in rooms:
        S = load(room)
        agg = {}
        for it in S:
            if it["rowset"].startswith("C_") and it["rowset"].endswith("_all"):
                for b in ("P0", "P1"):
                    t = it["rec_gain"][b]
                    k = (it["K"], it["rowset"].split("_")[1])
                    a = agg.setdefault(k, [0, 0, 0])
                    a[0 if t[1] > 0 else (2 if t[2] < 0 else 1)] += 1
        for (K, w), a in sorted(agg.items()):
            G.append(f"| {P4.ROOM_NAME[room]}{P4.ext_title(room)} | {K} | 最近 {w} 个 | {a[0]} | {a[1]} | {a[2]} |")
    ext_rooms = [r for r in rooms if P4.ext_tag(r)]
    title = "第二步 结论：预计接下来的水平" if not ext_rooms else "第二步 结论：预计接下来的水平（扩展覆盖：" + "、".join(P4.ROOM_NAME[r] for r in ext_rooms) + "）"
    tail = (["没通过的检验线见上一块“没通过事先写定的检验线的合并行”（王座之间长记录用只含成绩记录的 P0 时斜率 1.31 [1.03, 1.59] 偏高；玉之间 K = 25 的长记录行上 IND-1 做法 3b 更准、回归 P3 的斜率 0.84 [0.68, 0.97] 偏低）。"
             "成品取法：王座之间、玉之间都以 K = 100 为主要地平线；玉之间 K = 25 只在抽样记录 < 260（完整记录约 2,000 个半庄以内）时作为较短地平线提供，较长记录只给 K = 100。"]
            if not ext_rooms else
            ["没通过的检验线见上面各房间的“没通过事先写定的检验线的合并行”块。成品取法：王座之间、玉之间都以 K = 100 为主要地平线；玉之间 K = 25 只在抽样记录 < 260（完整记录约 2,000 个半庄以内）时作为较短地平线提供，较长记录只给 K = 100。"])
    P4.block(title, [
        "取法：成品的“预计接下来的水平”用回归（整段技术分齐全 → P2（用 S 时）或 P2t（用技术分时）；记录长于技术分段且早期技术分齐全 → P3；否则 → P1，即 S₀）；与 IND-1 做法 2、3b 持平的行集一律用回归（任务单规则）。",
        "下面两张表按行集（全部行、短记录、长记录、有 S 的行、早期有技术分的行等）数胜负；区间 = 配对均方误差差的账号重抽样 95% 区间。"] + L +
        ["", "“最近 − 整段”项（P0、P1 各一行；表内个数 = 两个预测者里的个数）：不加更简单，只有加了更准的才加。"] + G + [""] + tail)


if __name__ == "__main__":
    main()
