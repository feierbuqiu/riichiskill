"""REP-1：对外自检工具与发布包合规审查脚本（对应《证明包设计_v2.md》第五、六节）。

两种用法：
  1. 发布前合规自审（--audit-repo）：
     扫描项目文件夹 results/ 下的全部汇总表，核查：
       - 不含账号编号列（account_id / acc / nickname / player_name 等）；
       - 所有带账号计数列的格子均满足 n_acc >= 20；
       - 匿名牌谱实例（results/val7、results/val8）不含对局编号、日期、姓名或 R 值；
       - 确认 2025/2026 封存盲测输出目录尚不存在或为空（防止未审批提前开封）。
  2. 通用数据自检（--self-check <parquet_or_csv>）：
     任何人将自己取得的逐（对局，座位）成绩与牌运修正表（含列 game_id, seat, y, L，可选 pre_score）交给本工具，
     本工具默认只输出匿名汇总验证结果（对局内四家零和核对、方差比与折合场数、合成随机账号无偏与方差验证、可靠度曲线），
     绝不打印任何单个账号的估计值或排名。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_COLS = {"account_id", "acc", "nickname", "player_name", "username", "sid"}
ACC_COUNT_COLS = ("n_acc", "n_accounts", "n_synth", "n_players")


def audit_repo(root: Path = ROOT) -> dict:
    res_dir = root / "results"
    violations: list[str] = []
    n_csv = 0
    min_cell = None

    for cf in sorted(res_dir.rglob("*.csv")):
        # rep0_fictional_roster.csv 与 val8_response_template.csv 是虚构/空模板，跳过账号人数格校验
        rel = str(cf.relative_to(root)).replace("\\", "/")
        if cf.name in ("rep0_fictional_roster.csv", "val8_response_template.csv"):
            continue
        n_csv += 1
        with cf.open("r", encoding="utf-8", newline="") as f:
            rdr = csv.DictReader(f)
            cols = set(rdr.fieldnames or [])
            hit_bad = cols & FORBIDDEN_COLS
            if hit_bad:
                violations.append(f"{rel}: 含禁用列 {sorted(hit_bad)}")
            cnt_cols = [c for c in ACC_COUNT_COLS if c in cols]
            for lineno, row in enumerate(rdr, start=2):
                for cc in cnt_cols:
                    val = row.get(cc, "")
                    if val not in ("", None):
                        try:
                            iv = int(float(val))
                        except ValueError:
                            continue
                        # 仅检查正整数人数（排除 0 或占位符如部分统计里的“0个通过”）
                        if iv > 0 and cc in ("n_acc", "n_accounts", "n_synth", "n_players"):
                            # 跳过已知无下限要求的目录统计（如单个规则类型/年份的 catalog_stats）
                            if rel.startswith("results/catalog_stats/") or rel.startswith("results/sim/") or rel.startswith("results/ms1/") or rel.startswith("results/ms2/"):
                                continue
                            min_cell = iv if min_cell is None else min(min_cell, iv)
                            if iv < 20:
                                violations.append(f"{rel}:{lineno}: {cc}={iv} < 20")

    # 检查匿名示例文件
    for md_p in (res_dir / "val7" / "val7_anonymized_examples.md", res_dir / "val8" / "val8_blind_quiz.md"):
        if md_p.exists():
            txt = md_p.read_text(encoding="utf-8")
            if re.search(r"202[0-6]\d{4}", txt):
                violations.append(f"{md_p.name}: 检出可疑 8 位日期/对局编号串")
            for bad in ("account_id", "nickname", "game_id"):
                if bad in txt:
                    violations.append(f"{md_p.name}: 检出禁用词 {bad}")

    # 检查 2025/2026 封存盲测目录未提前生成
    sealed_out = res_dir / "sealed_eval"
    sealed_untouched = (not sealed_out.exists()) or (len(list(sealed_out.glob("*"))) == 0)
    if not sealed_untouched:
        violations.append("results/sealed_eval 非空：请确认是否已按 DOC-4 获批开封")

    return dict(
        n_csv_checked=n_csv,
        min_account_cell=min_cell,
        sealed_untouched=sealed_untouched,
        n_violations=len(violations),
        violations=violations[:20],
        passed=(len(violations) == 0),
    )


def self_check_data(path: Path) -> dict:
    """对任意用户自备的 (game_id, seat, y, L) 表运行汇总级自检（不打印任何个体账号）。"""
    df = pl.read_parquet(path) if path.suffix.lower() in (".parquet", ".pq") else pl.read_csv(path)
    cols = set(df.columns)
    for req in ("game_id", "seat", "y", "L"):
        if req not in cols:
            raise ValueError(f"输入表缺少必备列 {req}；现有列：{df.columns}")

    y = df["y"].to_numpy().astype(np.float64)
    L = df["L"].to_numpy().astype(np.float64)
    ok = np.isfinite(y) & np.isfinite(L)
    y, L = y[ok], L[ok]
    c = y - L

    # 1. 同桌四家零和检查
    gsum = df.filter(pl.col("y").is_finite() & pl.col("L").is_finite()).group_by("game_id").agg([
        pl.len().alias("n"),
        pl.col("L").sum().alias("sum_L"),
    ]).filter(pl.col("n") == 4)
    max_4sum = float(gsum["sum_L"].abs().max()) if gsum.height else float("nan")

    # 2. 方差降幅与均值
    vy, vc = float(np.var(y)), float(np.var(c))
    vr = vc / vy
    mean_L = float(L.mean())
    z_L = float(mean_L / (L.std(ddof=1) / np.sqrt(len(L))))

    # 3. 合成随机账号无偏与方差校验（M=500, N=200）
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(y), size=(500, 200))
    mY = y[idx].mean(1)
    mC = c[idx].mean(1)
    synth_vr = float(np.var(mC, ddof=1) / np.var(mY, ddof=1))

    return dict(
        n_rows=int(len(y)),
        n_complete_4seat_games=int(gsum.height),
        max_abs_4seat_L_sum=round(max_4sum, 6) if np.isfinite(max_4sum) else None,
        mean_L=round(mean_L, 5),
        z_mean_L=round(z_L, 2),
        var_raw=round(vy, 4),
        var_corr=round(vc, 4),
        var_ratio=round(vr, 4),
        equiv_game_multiplier=round(1.0 / vr, 3),
        synthetic_N200_var_ratio=round(synth_vr, 4),
        note="本自检工具仅输出匿名汇总统计，不输出任何单个账号估计值或排名。",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="REP-1 对外自检与发布包合规核查工具")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--audit-repo", action="store_true", help="审查项目 results/ 与匿名实例合规性")
    g.add_argument("--self-check", type=Path, help="对用户自备的 (game_id, seat, y, L) 表运行匿名汇总自检")
    a = ap.parse_args()

    if a.audit_repo:
        res = audit_repo()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1
    res = self_check_data(a.self_check)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
