"""luck2/apply3.merge_results 的三路合并（摸牌项、配牌项、指示牌项取自三个不同的评价结果）：按节点种类选格子，不需要显卡。"""
import numpy as np

from riichiskill.luck2.apply3 import DRAW_TYPES, IND_TYPES, merge_results

NCELL = 6 * 225


def _res(val, seed):
    rng = np.random.default_rng(seed)
    n = 5
    d = dict(rows=np.arange(n), adj=np.full(3, float(val)), draw=rng.normal(size=(n, 4, 4)).astype(np.float32),
             ind=rng.normal(size=(n, 4, 4)).astype(np.float32), deal=rng.normal(size=(n, 4, 4)).astype(np.float32),
             stats=dict(nodes_draw=val, nodes_ind=val + 1, nodes_deal=val + 2, seconds=1.0, wait_for_kernel_seconds=0.5))
    for pre in ("", "sim_"):
        for k in ("cell_n", "cell_s1", "cell_s2"):
            d[pre + k] = np.full((NCELL, 2), float(val) + (0.5 if pre else 0.0))
    return d


def test_three_way_merge_picks_cells_by_node_type():
    a, b, c = _res(1, 1), _res(2, 2), _res(3, 3)
    m = merge_results(a, b, c)
    assert np.array_equal(m["draw"], a["draw"]) and np.array_equal(m["deal"], b["deal"]) and np.array_equal(m["ind"], c["ind"])
    types = np.arange(NCELL) // 225
    for pre, off in (("", 0.0), ("sim_", 0.5)):
        for k in ("cell_n", "cell_s1", "cell_s2"):
            x = m[pre + k][:, 0]
            assert np.all(x[np.isin(types, DRAW_TYPES)] == 1 + off)
            assert np.all(x[np.isin(types, IND_TYPES)] == 3 + off)
            rest = ~np.isin(types, DRAW_TYPES + IND_TYPES)
            assert np.all(x[rest] == 2 + off)                  # 配牌（5）与里宝（4）的格子取自第二个结果
    assert m["stats"]["nodes_ind"] == c["stats"]["nodes_ind"] and m["stats"]["nodes_deal"] == b["stats"]["nodes_deal"]
    assert m["stats"]["nodes_draw"] == a["stats"]["nodes_draw"]


def test_two_way_merge_is_three_way_with_same_nodes_result():
    a, b = _res(1, 1), _res(2, 2)
    m2 = merge_results(a, b)
    m3 = merge_results(a, b, b)
    for k in ("rows", "adj", "draw", "ind", "deal", "cell_n", "cell_s1", "cell_s2", "sim_cell_n", "sim_cell_s1", "sim_cell_s2"):
        assert np.array_equal(m2[k], m3[k]), k
    assert np.array_equal(m2["ind"], b["ind"]) and np.array_equal(m2["deal"], b["deal"])
