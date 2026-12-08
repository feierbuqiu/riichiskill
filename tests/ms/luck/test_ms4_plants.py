"""MS-4 植入错误：同一批对局上，正常运行不报警，三个植入错误（他家手牌当作未见牌、摸牌项符号取反、摸牌网络看到下一次摸牌）都报警。
读 run_plants.sh + 32_checks.py 写出的 results/ms4/plants/checks_summary_<标签>.csv（范围“throne 合计”与“throne 2023”）。
"""
import csv

import pytest

from riichiskill.ms.luck import common as C

PLANTS = ("P_badcnt", "P_sign", "P_leak")
SCOPES = ("throne 合计", "throne 2023")


def _alarms(tag):
    p = C.RESULTS / "plants" / f"checks_summary_{tag}.csv"
    if not p.exists():
        pytest.skip(f"没有 {p.name}（先跑 run_plants.sh）")
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if r["范围"] in SCOPES:
            k = r["检验"].split()[0]
            out[k] = out.get(k, 0) + int(r["报警数"])
    return out


def test_normal_run_does_not_alarm():
    a = _alarms("P_norm")
    assert sum(a.values()) == 0, a


@pytest.mark.parametrize("tag", PLANTS)
def test_planted_error_alarms(tag):
    a = _alarms(tag)
    assert sum(a.values()) > 0, (tag, a)


def test_sign_flip_raises_draw_variance_ratio_above_one():
    p = C.RESULTS / "plants" / "var_ratio_P_sign.csv"
    if not p.exists():
        pytest.skip("没有 var_ratio_P_sign.csv")
    with open(p, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["范围"] == "throne 2023" and r["计分"] == "平均顺位" and r["类别"] == "摸牌"]
    assert float(rows[0]["方差比(β=1)"]) > 1.5
