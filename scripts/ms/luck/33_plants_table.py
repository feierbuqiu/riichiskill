"""MS-4 植入错误对照表：把 run_plants.sh 的四个标签（P_norm 正常，P_badcnt 他家手牌当作未见牌，P_sign 摸牌项符号取反，P_leak 摸牌网络看到下一次摸牌）
在同一批对局（王座之间 2023 年前 20,000 个保留对局）上的检验结果并排列出，并判定各个植入错误是否报警（任一项检验报警即算报警）。
读 results/ms4/plants/ 下 30_stats.py / 32_checks.py 的输出，写 results/ms4/plants_summary.csv，并打印。
用法（run.sh 33_plants_table.py）
"""
import csv

from riichiskill.ms.luck import common as C

TAGS = [("P_norm", "正常（同一批对局）"), ("P_badcnt", "植入：他家手牌当作未见牌"), ("P_sign", "植入：摸牌项符号取反"),
        ("P_leak", "植入：摸牌网络看到下一次摸牌")]
SCOPE_V = "throne 2023"
SCOPE_C = "throne 合计"


def load(name):
    with open(C.RESULTS / "plants" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    out = []
    hdr = ["对照", "摸牌方差比(β=1)", "节点四类合计方差比", "C1 摸牌 参照座位：最大|z|", "C1 摸牌 参照座位：z标准差", "C1 摸牌 另外三个座位：最大|z|",
           "C1 摸牌 另外三个座位：z标准差", "C1 摸牌 |z|>3 占比(参照/另三)", "C2 摸牌 座位0..3 的 z", "C3 摸牌 局序×座位 z 标准差", "C5 相邻摸牌 z",
           "C0 报警数", "C1 报警数", "C2 报警数", "C3 报警数", "C4 报警数", "C5 报警数", "判定"]
    for tag, label in TAGS:
        v = {r["类别"]: r for r in load(f"var_ratio_{tag}.csv") if r["范围"] == SCOPE_V and r["计分"] == "平均顺位"}
        cells = {r["角色"]: r for r in load(f"zero_mean_cells_{tag}.csv")
                 if r["范围"] == SCOPE_C and r["格子最小节点数"] == "200" and r["标量"] == "平均顺位尺度" and r["来源"] == "实际" and r["节点种类"] == "摸牌"}
        seat = [r for r in load(f"game_level_by_seat_{tag}.csv") if r["范围"] == SCOPE_C and r["类别"] == "摸牌" and r["起家座位"].startswith("座位")]
        rnd = [r for r in load(f"game_level_by_round_{tag}.csv") if r["范围"] == SCOPE_C and r["类别"] == "摸牌" and r["局序"] == "汇总"]
        adj = [r for r in load(f"adjacent_draw_{tag}.csv") if r["范围"] == SCOPE_C]
        cs = load(f"checks_summary_{tag}.csv")
        al = {}
        for r in cs:
            k = r["检验"].split()[0]
            # 植入试验只有 throne 2023 一批对局，“throne 2023”与“throne 合计”是同一批：C0 取前者，C1–C5 取后者，不重复计数
            if (k == "C0" and r["范围"] == SCOPE_V) or (k != "C0" and r["范围"] == SCOPE_C):
                al[k] = al.get(k, 0) + int(r["报警数"])
        ref, oth = cells["参照座位"], cells["另外三个座位"]
        tot = sum(al.values())
        out.append([label, f"{float(v['摸牌']['方差比(β=1)']):.4f}", f"{float(v['节点四类合计']['方差比(β=1)']):.4f}",
                    f"{float(ref['最大|z|']):.2f}", f"{float(ref['z标准差']):.3f}", f"{float(oth['最大|z|']):.2f}", f"{float(oth['z标准差']):.3f}",
                    f"{float(ref['|z|>3占比']):.3f} / {float(oth['|z|>3占比']):.3f}",
                    " ".join(f"{float(r['z']):+.2f}" for r in seat), f"{float(rnd[0]['标准误']):.3f}", f"{float(adj[0]['z']):+.2f}",
                    al.get("C0", 0), al.get("C1", 0), al.get("C2", 0), al.get("C3", 0), al.get("C4", 0), al.get("C5", 0),
                    "报警" if tot > 0 else "未报警"])
    path = C.RESULTS / "plants_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(out)
    for r in out:
        print(" | ".join(str(x) for x in r))
    C.note(f"33_plants_table: 已写 {path}", progress=False)


if __name__ == "__main__":
    main()
