# -*- coding: utf-8 -*-
"""IND-4 第四步：一条命令出四部分个人实力评价报告（evaluate_account3.py）。

用法：
  1. 评价数据集内单个账号（只用账号编号，不查昵称、不读牌谱、不打开 accounts.parquet）：
     scripts/ms/ind/v7_run.sh evaluate_account3.py --room throne --account <账号编号> [--upto N] [--level old|raw]
  2. 评价外部逐半庄表（CSV 或 Parquet，必备列 date/日期、score/c/修正后得分；可选列 tech/技术分、26 项 <key>_num & <key>_den）：
     scripts/ms/ind/v7_run.sh evaluate_account3.py --room jade --file path/to/games.csv --complete --p main [--level old|full|raw]
  3. 两个同房间账号比较（四部分各给“甲高于乙的把握”）：
     scripts/ms/ind/v7_run.sh evaluate_account3.py --room throne --compare <账号A> <账号B>
     scripts/ms/ind/v7_run.sh evaluate_account3.py --room jade --file-a a.csv --file-b b.csv --complete --p main

固定输出四部分：
  一、只看成绩记录（数学上有保证）
  二、加上打法信息（靠模型）
  三、预计接下来的水平
  四、水平有没有在变
每一部分后附依据行。不联网、不读牌谱、不按昵称查找、不打开 accounts.parquet、不碰 2025/2026 年数据。
"""
import argparse
import json
import sys

from riichiskill.ms.ind import p_eval as PE


def _eval_one_internal(room: str, acc: int, level: str, upto: int | None, use_all: bool, prm: dict) -> dict:
    d = PE.load_account_data(room, acc, level=level, upto=upto)
    fold = None if use_all else d["account_fold"]
    return PE.evaluate_record(
        room=room,
        dates=d["dates"],
        scores=d["scores"],
        tech=d["tech"],
        style_num=d["style_num"],
        style_den=d["style_den"],
        complete=(room == "throne"),
        p="main",
        level=level,
        account_fold=fold,
        tech_group=d["tech_group"],
        params=prm,
    )


def _eval_one_external(room: str, path: str, complete: bool, p: str, level: str, upto: int | None, prm: dict) -> dict:
    keys = prm["consts"][room].keys if room in prm["consts"] else None
    d = PE.load_external_table(path, style_keys=keys, upto=upto)
    return PE.evaluate_record(
        room=room,
        dates=d["dates"],
        scores=d["scores"],
        tech=d["tech"],
        style_num=d["style_num"],
        style_den=d["style_den"],
        complete=complete,
        p=p,
        level=level,
        account_fold=None,
        tech_group=d["tech_group"],
        params=prm,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="IND-4 个人实力评价（四部分报告；离线，不读牌谱、不打开 accounts.parquet）")
    ap.add_argument("--room", choices=["jade", "throne"], required=True, help="房间：jade = 玉之间，throne = 王座之间")
    ap.add_argument("--account", type=int, default=None, help="数据集内的单个账号编号")
    ap.add_argument("--compare", type=int, nargs=2, metavar=("A", "B"), default=None, help="比较同房间的两个数据集账号编号")
    ap.add_argument("--file", default=None, help="外部逐半庄表路径（CSV 或 Parquet）")
    ap.add_argument("--file-a", default=None, help="外部表比较：账号甲路径")
    ap.add_argument("--file-b", default=None, help="外部表比较：账号乙路径")
    ap.add_argument("--complete", action="store_true", help="玉之间完整记录标记（王座之间总是完整记录）")
    ap.add_argument("--p", choices=["main", "low", "high"], default="main", help="玉之间完整记录换算用的抽样比例（main=0.13, low=0.115, high=0.165）")
    ap.add_argument("--level", choices=["old", "full", "raw"], default="old", help="修正口径：old（默认；王座之间即修正后，玉之间为旧格式修正）、full（玉之间完整信息修正）、raw（未修正）")
    ap.add_argument("--upto", type=int, default=None, help="只取前 N 个半庄")
    ap.add_argument("--params", default=None, help="参数文件路径（默认 ~/riichiskill/ms/runs/ind4/params_product.json）")
    ap.add_argument("--use-all-params", action="store_true", help="对数据集内账号也使用全人群参数（默认用另一折参数）")
    ap.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    modes = sum(bool(x) for x in (a.account is not None, a.compare is not None, a.file is not None, (a.file_a is not None or a.file_b is not None)))
    if modes != 1:
        ap.error("请且仅请指定一种输入：--account、--compare A B、--file 或 --file-a/--file-b")
    if (a.file_a is not None) != (a.file_b is not None):
        ap.error("--file-a 与 --file-b 必须同时给出")

    prm = PE.load_params(a.params)

    if a.account is not None:
        res = _eval_one_internal(a.room, a.account, a.level, a.upto, a.use_all_params, prm)
        if a.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(PE.format_report(res, title=f"账号 {a.account}（{res['room_name']}）个人实力评价"))
        return 0

    if a.file is not None:
        res = _eval_one_external(a.room, a.file, a.complete, a.p, a.level, a.upto, prm)
        if a.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(PE.format_report(res, title=f"外部记录（{res['room_name']}）个人实力评价"))
        return 0

    if a.compare is not None:
        ra = _eval_one_internal(a.room, a.compare[0], a.level, a.upto, a.use_all_params, prm)
        rb = _eval_one_internal(a.room, a.compare[1], a.level, a.upto, a.use_all_params, prm)
        la, lb = f"账号 {a.compare[0]}", f"账号 {a.compare[1]}"
    else:
        ra = _eval_one_external(a.room, a.file_a, a.complete, a.p, a.level, a.upto, prm)
        rb = _eval_one_external(a.room, a.file_b, a.complete, a.p, a.level, a.upto, prm)
        la, lb = "甲", "乙"

    cmp = PE.compare_records(ra, rb, label_a=la, label_b=lb)
    if a.json:
        print(json.dumps(dict(a=ra, b=rb, compare=cmp), ensure_ascii=False, indent=2))
    else:
        print(PE.format_report(ra, title=f"{la}（{ra['room_name']}）个人实力评价"))
        print("")
        print(PE.format_report(rb, title=f"{lb}（{rb['room_name']}）个人实力评价"))
        print("")
        print(PE.format_compare(cmp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
