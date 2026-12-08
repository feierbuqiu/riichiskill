"""MS-4 账号层：方法在合成数据上给出已知答案；写出的表不含账号编号、每格账号数不少于 20；代码里没有读 accounts.parquet。"""
import ast
import csv
import glob
import pathlib

import numpy as np
import polars as pl
import pytest

from riichiskill.ms.luck import accounts as AC
from riichiskill.ms.luck import common as C

HERE = pathlib.Path(__file__).resolve()
PROJECT = HERE.parents[3]


def _synthetic(n_acc=300, games=(600, 1500), true_sd=0.08, seed=1):
    """每个账号一个真实平均 μ_i（标准差 true_sd），每局得分 = μ_i + 噪声；修正项 = 噪声的一部分（只含噪声、与 μ 无关）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_acc):
        n = int(rng.integers(*games))
        mu = rng.normal(0, true_sd)
        luck = rng.normal(0, 0.7, n)
        other = rng.normal(0, 0.7, n)
        raw = mu + luck + other
        rows.append(pl.DataFrame({"account_id": np.full(n, a, np.int32), "game_no": np.arange(n, dtype=np.int64), "raw": raw, "cor": raw - luck, "luck": luck,
                                  "year": np.full(n, 2023, np.int32)}))
    df = pl.concat(rows).with_columns((pl.int_range(pl.len()).over("account_id") % 2).alias("half"))
    return df


def test_spread_ratio_recovers_known_true_spread():
    df = _synthetic()
    r = AC.spread_ratio(df, ["raw", "cor"], lo=500, nboot=200)
    true = 0.08 ** 2
    raw_var = 0.08 ** 2 + 0.98
    cor_var = 0.08 ** 2 + 0.49
    assert abs(r[0]["rho"] - true / raw_var) < 0.35 * true / raw_var
    assert abs(r[1]["rho"] - true / cor_var) < 0.35 * true / cor_var
    assert r[1]["rho"] > r[0]["rho"] * 1.5                                     # 修正去掉了一半噪声，比值接近翻倍
    for x in r:
        assert x["rho_lo"] < x["rho"] < x["rho_hi"]
        n = 1000
        assert abs(x["rel_1000"] - n * x["rho"] / (1 + n * x["rho"])) < 1e-12


def test_split_half_corrected_correlation_higher_and_luck_uncorrelated():
    df = _synthetic(n_acc=400, true_sd=0.05, seed=2)
    r = AC.split_half(df, "raw", "cor", "luck", lows=(400,), nboot=200)[0]
    assert r["cor_corr"] > r["raw_corr"] + 0.1
    assert r["pred_cor"] > r["pred_raw"]
    assert abs(r["luck_corr"]) < 3.5 / np.sqrt(r["n_acc"])                    # 修正项两半不相关


def test_cells_with_fewer_than_20_accounts_are_suppressed():
    df = _synthetic(n_acc=15)
    assert "raw_corr" not in AC.split_half(df, "raw", "cor", "luck", lows=(400,), nboot=20)[0]
    assert "rho" not in AC.spread_ratio(df, ["raw"], lo=500, nboot=20)[0]


def test_predictability_z_is_standard_normal_under_null():
    rng = np.random.default_rng(3)
    parts = []
    for a in range(500):
        for y, n in ((2021, 400), (2023, 200)):
            parts.append(pl.DataFrame({"account_id": np.full(n, a, np.int32), "year": np.full(n, y, np.int32), "raw": rng.normal(a % 7 * 0.05, 1, n),
                                       "luck": rng.normal(0, 0.7, n)}))
    df = pl.concat(parts)
    zs = []
    for seed in range(3):
        r = AC.predictability(df, (2023,), (2021,), "raw", "luck", min_prior=300, min_cur=100, nboot=20, seed=seed)
        zs.append(r["z"])
    assert abs(zs[0]) < 3.5 and r["n_acc"] == 500


def test_full_score_definition_equals_ms3_target_t1():
    """完整的王座之间规则得分 S = W[名次] + 向上取整((终局点数−25000)/1000) 与 MS-3 的目标 T1（雀圣二）逐行相同。"""
    from riichiskill.ms.decision import targets as TG
    rng = np.random.default_rng(4)
    rank = rng.integers(1, 5, 5000)
    pts = rng.integers(-300, 700, 5000) * 100 + 25000 * 0 + 25000
    S = AC.W_T1[rank - 1] + np.ceil((pts.astype(np.float64) - 25000.0) / 1000.0 - 1e-9)
    assert np.array_equal(S, TG.full_targets(rank, pts)[:, 0])


def test_result_tables_have_at_least_20_accounts_per_cell_and_no_ids():
    files = sorted(glob.glob(str(C.RESULTS / "account_*_*.csv")))
    if not files:
        pytest.skip("还没有账号层的结果表")
    for f in files:
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            if "账号数" in r and r["账号数"] not in ("", None):
                assert int(float(r["账号数"])) >= AC.MIN_ACCOUNTS, (f, r)
            for k, v in r.items():
                assert "account_id" not in k.lower()


def test_code_never_reads_accounts_parquet():
    """src/riichiskill/ms/luck 与 scripts/ms/luck 里没有任何一个非文档字符串的字符串常量含 accounts.parquet。"""
    paths = list((PROJECT / "src" / "riichiskill" / "ms" / "luck").glob("*.py")) + list((PROJECT / "scripts" / "ms" / "luck").glob("*.py"))
    assert paths
    for p in paths:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        doc_nodes = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                    and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                doc_nodes.add(id(n.body[0].value))
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc_nodes:
                assert "accounts.parquet" not in n.value and "accounts/" not in n.value, (p, n.value)
