"""VAL-3a 第 4 级及其后：把“摸牌项的评价结果”与“指示牌、配牌项的评价结果”合成一个与 51_apply3.py 输出格式相同的结果文件。

用法：run.sh 53_merge.py --draw-tag L3_main_eval --nodes-tag L4n_main_eval --out-tag L4_main_eval --set main --pass eval [--ind-tag 标签] [--years 2023,2024] [--force]
  --set、--pass 决定年份（同 51_apply3.py：eval = 评价期，val = 训练期的验证对局）；也可以用 --years 直接指定。
  --draw-tag   摸牌项取自这个标签的结果文件 corr/<标签>_<年>.npz（摸牌网络与指示牌、配牌网络不同的级别共用同一个摸牌网络时，只算一次摸牌推断）；
  --nodes-tag  指示牌、配牌项取自这个标签的结果文件（用 51_apply3.py --cats deal,ind 产出，只含这两类节点，用时很短）；
  --ind-tag    （可选）指示牌项改取自这个标签的结果文件，配牌项仍取自 --nodes-tag（最终模型的两项可以取自不同的网络：按验证集挑选）；
  --out-tag    合成结果的标签。已有文件的年份跳过（--force 覆盖）。
合并规则见 luck2/apply3.py 的 merge_results：摸牌项、相邻摸牌乘积、摸牌与岭上牌的格子取自摸牌结果，其余取自指示牌与配牌结果。
"""
import argparse
import json

import numpy as np

from riichiskill.luck2 import common as C
from riichiskill.luck2.apply3 import merge_results


def load(tag: str, year: int) -> dict:
    z = np.load(C.run_dir("corr") / f"{tag}_{year}.npz")
    d = {k: z[k] for k in z.files}
    d["stats"] = json.loads(str(d["stats"]))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw-tag", required=True)
    ap.add_argument("--nodes-tag", required=True)
    ap.add_argument("--ind-tag", default=None)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--set", default="main", choices=["main", "rep"])
    ap.add_argument("--pass", dest="which", default="eval", choices=["val", "eval"])
    ap.add_argument("--years", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = C.SETS[a.set]
    years = [int(x) for x in a.years.split(",")] if a.years else list(cfg["eval"] if a.which == "eval" else cfg["train"])
    for y in years:
        p = C.run_dir("corr") / f"{a.out_tag}_{y}.npz"
        if p.exists() and not a.force:
            continue
        res = merge_results(load(a.draw_tag, y), load(a.nodes_tag, y), load(a.ind_tag, y) if a.ind_tag else None)
        st = res.pop("stats")
        np.savez(p, stats=json.dumps(st), **res)
        C.note(f"53_merge {a.out_tag} {y}：摸牌项取自 {a.draw_tag}，配牌项取自 {a.nodes_tag}，指示牌项取自 {a.ind_tag or a.nodes_tag}", progress=False)
    C.note(f"53_merge {a.out_tag} 完成")


if __name__ == "__main__":
    main()
