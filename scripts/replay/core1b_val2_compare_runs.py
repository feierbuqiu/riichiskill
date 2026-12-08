"""CORE-1b 第 7 步的对照：比较两次 CPU 重算（改动后的代码、改动前的整份拷贝）写出的表，逐列看是否逐位相同。

用法：python core1b_val2_compare_runs.py <表 A.parquet> <表 B.parquet> <输出.json> [标签 A] [标签 B]
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq


def main():
    pa_, pb_, out = sys.argv[1], sys.argv[2], sys.argv[3]
    la = sys.argv[4] if len(sys.argv) > 4 else "A"
    lb = sys.argv[5] if len(sys.argv) > 5 else "B"
    ta, tb = pq.read_table(pa_), pq.read_table(pb_)
    assert ta.column_names == tb.column_names and ta.num_rows == tb.num_rows
    res = {"A": la, "B": lb, "rows": int(ta.num_rows), "columns": {}}
    worst = 0.0
    nbit = 0
    for c in ta.column_names:
        xa, xb = ta.column(c), tb.column(c)
        if c == "game_id":
            res["columns"][c] = {"identical": bool(xa.to_pylist() == xb.to_pylist())}
            continue
        a, b = xa.to_numpy(), xb.to_numpy()
        same_bits = bool(a.tobytes() == b.tobytes())
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))
        res["columns"][c] = {"bitwise_identical": same_bits, "max_abs_diff": float(d.max()), "n_different": int((a != b).sum())}
        worst = max(worst, float(d.max()))
        nbit += int((a != b).sum())
    res["max_abs_diff_over_all_columns"] = worst
    res["n_different_entries"] = nbit
    res["all_bitwise_identical"] = bool(nbit == 0 and all(v.get("bitwise_identical", v.get("identical")) for v in res["columns"].values()))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ("rows", "max_abs_diff_over_all_columns", "n_different_entries", "all_bitwise_identical")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
