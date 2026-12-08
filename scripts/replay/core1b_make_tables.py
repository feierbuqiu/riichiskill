"""CORE-1b：把 results/core1b/ 里各步的 JSON 整理成几张汇总表（CSV，UTF-8 带 BOM），并写出第 3 步的调用方清单、
第 8 步里“原来通过、改后不通过”的测试及其处理办法、当前默认节点顺序的文字说明。

用法：python scripts/replay/core1b_make_tables.py
输入：results/core1b/step5_*.json、step6_*.json、step7_*.json、step7_control_new_vs_original_code.json
输出：results/core1b/step3_callers.csv、step5_summary.csv、step6_summary.csv、step7_summary.csv、
      step8_broken_tests.csv、node_order_statement.txt
"""
import csv
import json
import pathlib

RES = pathlib.Path(__file__).resolve().parents[2] / "results" / "core1b"


def jload(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def wcsv(name, header, rows):
    with open(RES / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    # ---------------- 第 3、4 步：调用方清单 ----------------
    callers = [
        ["src/riichiskill/ms/replay/naive.py:472-473", "朴素重放对账：replay_arrays(nodes=True) 之后 node_table(res.nodes)，与自己按规范化事件流逐个算出的节点比较",
         "是", "否（按规范化事件流记节点：杠、dora、岭上牌，即旧顺序，不挪）",
         "变：大明杠与加杠的指示牌节点和岭上牌节点互换位置，比较时节点不一致（tests/ms/replay/test_ms2_naive.py 3 个测试由通过变失败）",
         "没有改。它不属于第 4 步允许的那一类（没有自己挪节点）；在整份拷贝里把第 473 行改成 api.node_table(res.nodes, legacy_kan_order=True) 后，ms/replay 全部 73 个通过"],
        ["src/riichiskill/ms/replay/fine.py:411-474（agg_batch 的杠宝牌与岭上牌部分在第 281-345 行）", "细分层累计：直接读引擎原始节点矩阵 ws.SINK，对相邻的（杠宝牌，岭上牌）两行按杠种累计两种放法",
         "否", "是（自己算两种放法）", "不变（读原始矩阵，引擎没有改）", "无需改动"],
        ["src/riichiskill/ms/replay/tenhou_fine.py:78-99", "天凤侧对账，调用 fine.agg_batch 读 ws.SINK", "否", "是（经 fine.agg_batch）", "不变", "无需改动"],
        ["src/riichiskill/ms/replay/run.py:136, 211", "把 ws.SINK 交给引擎，取校准累计量 ACC，不读节点表", "否", "否", "不变（ACC 在引擎内按引擎顺序累计，引擎没有改）", "无需改动"],
        ["src/riichiskill/replay/runner.py:77", "建缓存时的引擎调用，带 ws.SINK，取 ACC", "否", "否", "不变", "无需改动"],
        ["src/riichiskill/luck/kernel.py（chunk_kernel，经 luck/prep.py 的 run_chunk 调用）", "自己的 Numba 实现，从事件流直接算随机节点，大明杠与加杠的指示牌推迟到岭上牌之后（pend_open、pdora_tile）",
         "否", "是", "不变（不经过 node_table）", "无需改动"],
        ["src/riichiskill/luck2/kernel.py、luck2/kernel3.py", "与 luck 内核同样的做法", "否", "是", "不变", "无需改动"],
        ["scripts/replay/verify_cache.py:95-96", "比较原始文本重放与缓存数组重放的 replay_arrays(nodes=True).nodes 原始矩阵", "否（直接比较原始矩阵）", "否",
         "不变：两边同样带 ND_KAN 列，顺序相同；注意 res.nodes 现在是 48 列", "无需改动"],
        ["src/ 与 scripts/ 里其余位置（含 feats、decision、luck2 的其余文件、ms/catalog、ms/decision）", "没有 node_table、extract_nodes、replay_arrays(nodes=True)、state_before 的调用", "否", "否", "不变", "无需改动"],
        ["（补充，不在 src/ 与 scripts/ 里）tests/replay/replay_cmp.py:47、test_replay_truncation.py:28,44,119,146、tests/luck/test_kernel.py:57", "测试里的 node_table 调用，对照的参照按旧顺序写（test_kernel.py 里还手工把指示牌与岭上牌的未见牌向量改成新顺序）",
         "是", "test_kernel.py 是（手工调整）；其余否", "变：共 15 个测试由通过变失败（见 step8_broken_tests.csv）", "按任务单第 8 步不改；在整份拷贝里加 legacy_kan_order=True 后全部恢复通过"],
    ]
    wcsv("step3_callers.csv", ["位置", "做什么", "调用 node_table？", "自己把两种节点挪了位置？", "引擎或 node_table 改动后结果是否变", "第 4 步处理"], callers)

    # ---------------- 第 5 步 ----------------
    rows5 = []
    for name, label in (("step5_tenhou2023.json", "天凤 2023 缓存前 20000 局"), ("step5_ms_throne2021.json", "雀魂王座之间 2021 缓存全部")):
        j = jload(name)
        s = j["stats"]
        rows5.append([label, s["games"], s["engine_err_games"], s["nodes_old"], s["nodes_new"], s["moved_total"], s["moved_kan_dora"],
                      s["moved_rinshan"], s["moved_other"], s["disappeared"], s["appeared"], s["other_rows"], s["other_rows_identical"],
                      s["changed_fields_other_than_n_total"], s["legacy_vs_original_mismatch_games"], s["kan_dora_open"], s["kan_dora_ankan"],
                      s["open_kan_events"], s["open_kan_rinshan_win"], s["open_kan_chankan"], s["open_kan_other_no_node"]])
    wcsv("step5_summary.csv", ["样本", "对局数", "引擎出错而跳过的对局数", "总节点数（旧）", "总节点数（新）", "位置变了的节点数", "其中杠宝牌指示牌节点（均为大明杠或加杠）",
                              "其中岭上牌节点（与上一项互换的另一半）", "其中其他节点", "消失的节点数", "新增的节点数", "其余节点行数", "其余节点逐行逐位相同的行数",
                              "位置变了的行里，n 与 total 以外变了的字段数", "旧顺序选项与改动前 node_table 不同的对局数", "大明杠与加杠的指示牌节点数", "暗杠的指示牌节点数",
                              "大明杠与加杠的杠事件数", "其中岭上开花（日志里没有 dora 事件）", "其中被抢杠（没有 dora 事件）", "其中其他无节点"], rows5)

    # ---------------- 第 6 步 ----------------
    rows6 = []
    for name, label, order in (("step6_tenhou2023.json", "天凤 2023 缓存前 20000 局", "新顺序（默认）"),
                               ("step6_ms_throne2021.json", "雀魂王座之间 2021 缓存全部", "新顺序（默认）"),
                               ("step6_tenhou2023_legacy.json", "天凤 2023 缓存前 20000 局", "旧顺序（对照）"),
                               ("step6_ms_throne2021_legacy.json", "雀魂王座之间 2021 缓存全部", "旧顺序（对照）")):
        j = jload(name)
        t, b = j["totals"], j["by_category"]
        rows6.append([label, order, t["games"], t["kyoku"], t["nodes_compared"], t["nodes_unmatched_table"], t["nodes_unmatched_kernel"],
                      b["open_kan_indicator"]["nodes"], b["open_kan_indicator"]["mismatch_any"], b["open_kan_rinshan"]["nodes"], b["open_kan_rinshan"]["mismatch_any"],
                      b["ankan_indicator"]["nodes"], b["ankan_indicator"]["mismatch_any"], b["other"]["nodes"], b["other"]["mismatch_any"],
                      t["kyoku_kernel_rejected"]])
    wcsv("step6_summary.csv", ["样本", "node_table 的顺序", "对局数", "小局数", "逐节点比较的节点数（不含里宝）", "node_table 里没配上内核节点的数", "内核里没配上 node_table 节点的数",
                              "大明杠与加杠的指示牌节点数", "其中不一致", "其后的岭上牌节点数", "其中不一致", "暗杠的指示牌节点数", "其中不一致", "其余节点数", "其中不一致",
                              "内核判为不可用的小局数"], rows6)

    # ---------------- 第 7 步 ----------------
    j7 = jload("step7_val2_recompute_cpu.json")
    ctrl = jload("step7_control_new_vs_original_code.json")
    names = {"start": "起家项", "deal": "配牌", "ind": "宝牌指示牌", "draw": "摸牌", "ura": "里宝", "ALL": "五类合计（全部 20 列）"}
    rows7 = []
    for c in ("start", "deal", "ind", "draw", "ura", "ALL"):
        f = j7["final_by_category"][c]
        rows7.append([names[c], f["n"], f["max_abs_diff"], f["mean_abs_diff"], f["p999_abs_diff"], f["frac_exactly_equal"], f["max_abs_reference"]])
    rows7.append([])
    rows7.append(["逐小局层（不是验收项）", "项数", "最大绝对差", "平均绝对差"])
    for k, nm in (("per_kyoku_deal", "配牌（逐小局）"), ("per_kyoku_ind", "宝牌指示牌（逐小局）"), ("per_kyoku_draw", "摸牌（逐小局）"),
                  ("per_kyoku_ura", "里宝（逐小局）"), ("per_game_start", "起家项（逐对局）")):
        v = j7["per_level"][k]
        rows7.append([nm, v["n"], v["max_abs_diff"], v["mean_abs_diff"]])
    rows7.append([])
    rows7.append(["对照：改动后的代码与改动前的整份拷贝，同一脚本同一参数各算一遍，逐列比较", "行数", "最大绝对差", "不同的项数", "逐位相同"])
    rows7.append(["（20 个修正项列 + 座位、名次、小局数列）", ctrl["rows"], ctrl["max_abs_diff_over_all_columns"], ctrl["n_different_entries"], ctrl["all_bitwise_identical"]])
    rows7.append([])
    rows7.append(["对局数", j7["games_kept"], "（缓存顺序前 %d 个，全部保留）" % j7["games_requested"]])
    rows7.append(["（对局，座位）行数", j7["rows_compared"]])
    rows7.append(["小局行数", j7["kyoku_rows"]])
    rows7.append(["摸牌、指示牌、配牌节点数", j7["apply_stats"]["nodes_draw"], j7["apply_stats"]["nodes_ind"], j7["apply_stats"]["nodes_deal"]])
    rows7.append(["立直和了小局（里宝枚举）", j7["ura_stats"]["riichi_groups"], "失败 %d" % (j7["ura_stats"]["not_in_support"] + j7["ura_stats"]["delta_mismatch"] + j7["ura_stats"]["exception"] + j7["ura_stats"]["unseen_lt_k"])])
    rows7.append(["设备", "CPU", "cuda_available=%s" % j7["cuda_available"], "用时 %.0f 秒" % j7["seconds_total"]])
    rows7.append(["验收线", j7["tolerance"], "最大绝对差", j7["final_max_abs_diff"], "达标" if j7["within_tolerance"] else "未达标"])
    wcsv("step7_summary.csv", ["类别", "项数", "最大绝对差", "平均绝对差", "99.9% 分位绝对差", "与参考完全相等的比例", "参考值的最大绝对值"], rows7)

    # ---------------- 第 8 步：原来通过、改后不通过的测试 ----------------
    broken = [
        ["tests/replay/test_replay_samples.py::test_sample_equals_reference[kakan | kan_dora_gap2 | suukaikan | three_kans]", 4,
         "replay_cmp.compare_game 拿 node_table 的结果与纯 Python 参考实现（replay_ref.py，旧顺序）逐节点比；新顺序下大明杠、加杠的指示牌节点与岭上牌节点位置互换，比到杠宝牌节点就不等",
         "tests/replay/replay_cmp.py 第 47 行 api.node_table(res.nodes) 改成 api.node_table(res.nodes, legacy_kan_order=True)；或者把 replay_ref.py 的参照改成新顺序", "是（整份拷贝里 replay 189 个全部通过）"],
        ["tests/replay/test_replay_truncation.py::test_truncation_invariance_on_real_samples[ankan | kakan | kan_dora_gap2 | suukaikan | three_kans | ura2]", 6,
         "state_before 返回的 47 列前缀节点没有杠的种类，node_table 在有杠宝牌节点时抛 ValueError（设计如此，不猜）；前缀与完整表的比较也按引擎顺序写",
         "第 28、44 行的 api.node_table(...) 加 legacy_kan_order=True（完整表与前缀表同用旧顺序）", "是"],
        ["tests/replay/test_replay_truncation.py::test_raw_text_cut_before_every_draw[ankan | kakan | three_kans | kan_dora_gap2]", 4,
         "同上", "第 119、146 行的 api.node_table(...) 加 legacy_kan_order=True", "是"],
        ["tests/ms/replay/test_ms2_naive.py::test_naive_agrees_with_the_engine_on_real_games、test_naive_reports_mismatches_when_the_cache_arrays_are_corrupted、test_naive_agrees_with_the_pipeline_on_triple_ron_games", 3,
         "src/riichiskill/ms/replay/naive.py:473 用 node_table 的结果与朴素重放的节点（旧顺序）比较，新顺序下节点不一致（'nodes' 项 6 与 2 个不一致）",
         "src/riichiskill/ms/replay/naive.py 第 473 行 api.node_table(res.nodes) 改成 api.node_table(res.nodes, legacy_kan_order=True)", "是（整份拷贝里 ms/replay 73 个全部通过）"],
        ["tests/luck/test_kernel.py::test_kernel_nodes_match_engine_and_features", 1,
         "测试自己把大明杠与加杠的指示牌、岭上牌节点的未见牌向量手工改成内核的新顺序，再与引擎表比较；引擎表本身已是新顺序，等于改了两次",
         "tests/luck/test_kernel.py 第 57 行 node_table(r.nodes) 改成 node_table(r.nodes, legacy_kan_order=True)", "是（整份拷贝里 luck 16 个通过，另 3 个要显卡的与改前一样失败）"],
    ]
    wcsv("step8_broken_tests.csv", ["测试", "个数", "原因", "只需要的改动（调用处）", "在整份拷贝里验证过"], broken)

    # ---------------- 当前默认节点顺序 ----------------
    txt = """CORE-1b 之后 riichiskill.replay.api.node_table 的默认节点顺序（2026-12-04）

规则（新规则，与 luck 内核、luck2 内核一致）
1. 暗杠：杠宝牌指示牌节点留在杠的位置，顺序是 杠 → 指示牌节点 → 岭上牌节点（和以前一样）。
2. 大明杠、加杠：杠宝牌指示牌节点移到岭上牌摸完之后、打牌之前，顺序是 杠 → 岭上牌节点 → 指示牌节点。
3. 岭上开花的大明杠与加杠、被抢杠的加杠：没有指示牌节点。日志里这几种杠后面没有 dora 事件，表里原来就没有这个节点；
   若某个大明杠或加杠的指示牌节点后面没有岭上牌节点（日志不一致，真实数据里没有出现），这个指示牌节点被去掉，
   同一小局之后各行的未见牌向量里把这一枚指示牌加回去（n 加一枚，total 加 1）。
4. 互换的两个节点里只有未见牌向量 n 与未见牌总数 total 随之改变：
   岭上牌节点的 n 与 total 取旧表里指示牌节点的值（比旧表里的岭上牌节点多出指示牌这一枚）；
   指示牌节点的 n 取旧表里指示牌节点的值减去岭上牌这一枚，total 少 1。ev、seat、tile、turn、pstate、nreach、sub、kind 不变。
5. 其余节点（开局指示牌、摸牌、暗杠的两个节点、里宝）的位置与取值不变。

旧顺序：node_table(nodes, legacy_kan_order=True)，与改动前逐位相同
（天凤 2023 缓存前 20000 局与雀魂王座之间 2021 缓存全部：0 个对局不同）。extract_nodes(ga, ws, legacy_kan_order=True) 同理。

接口上要注意的三点
  * replay_arrays(..., nodes=True).nodes 现在有 48 列：原来的 47 列加一列 ND_KAN（api.ND_KAN），值是该杠的事件码
    （EV_DAIMINKAN、EV_ANKAN、EV_KAKAN），只有杠宝牌节点非 0，其余为 0。node_table 靠这一列区分暗杠与加杠。
  * node_table(nodes, ga=None, legacy_kan_order=False)：优先用 ga 查杠的种类，其次用 ND_KAN 列；
    矩阵里有杠宝牌节点而两者都没有时抛 ValueError。
  * 仍是引擎顺序（旧顺序）的东西：ws.SINK 原始矩阵、引擎内置的校准累计量 ACC、state_before 返回的 47 列前缀节点
    （要转成表时传 ga= 或 legacy_kan_order=True）。ms/replay/fine.py 与 tenhou_fine.py 读的就是这些，没有受影响。
"""
    (RES / "node_order_statement.txt").write_text(txt, encoding="utf-8")
    print("写出：step3_callers.csv step5_summary.csv step6_summary.csv step7_summary.csv step8_broken_tests.csv node_order_statement.txt")


if __name__ == "__main__":
    main()
