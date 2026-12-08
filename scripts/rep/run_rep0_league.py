"""REP-0：虚构联赛（代替真人榜单的对外展示品，对应《证明包设计_v2.md》第四节）。

用已验收的重采样模拟器 SIM-1（riichiskill.sim.world）生成一个完全虚构、可精确复现的玩家群体（4,000 个虚构账号 F0001..F4000，
真实水平事先设定且严格已知，按真实升降段、随机配桌、掉段回归与自愿停手规则打 10,000 个时段，牌运修正降幅取 45% 档，接近 VAL-3a / MS-4 的 48%–50% 实测）。

全部选手均为程序生成的虚构编号，不含任何真实账号或真实数据。任何人运行本脚本均可按同一随机种子精确复现全部虚构对局与汇总表。

输出至 results/rep0/：
  - rep0_fictional_roster.csv   ：虚构联赛活跃选手明细（n ≥ 200，含设定真值、各方法估计与区间、真实名次与估计名次）
  - rep0_method_comparison.csv  ：各指标（段位、安定段位、原始顺位、修正顺位、原始层级后验、修正层级后验）与设定真值的对照
  - rep0_stopping_bias.csv      ：按结局（打满 / 掉段出局 / 自愿停手）分组的停手偏差与区间覆盖对照
  - rep0_resolution_table.csv   ：不同场数（200–5,000 半庄）下原始与牌运修正的分辨率表
  - rep0_league_showcase.md     ：面向读者的虚构联赛展示报告（含前 20 名虚构榜单对照、方法对比与复现说明）
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats

from riichiskill.sim.evaluate import evaluate_world
from riichiskill.sim.world import WorldParams, generate_world

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "rep0"

Z80 = float(stats.norm.ppf(0.90))
Z90 = float(stats.norm.ppf(0.95))
Z95 = float(stats.norm.ppf(0.975))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def stable_dan_from_ranks(ranks_flat: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """天凤凤南安定段位公式：(6·p1 + 3·p2) / p4 − 2（p4 = 0 时记为 nan）。"""
    A = len(offsets) - 1
    out = np.full(A, np.nan, dtype=np.float64)
    for i in range(A):
        a, b = int(offsets[i]), int(offsets[i + 1])
        n = b - a
        if n == 0:
            continue
        r = ranks_flat[a:b]
        n1 = int(np.sum(r == 1))
        n2 = int(np.sum(r == 2))
        n4 = int(np.sum(r == 4))
        if n4 > 0:
            out[i] = (6.0 * n1 + 3.0 * n2) / n4 - 2.0
    return out


def pairwise_accuracy(score: np.ndarray, truth_rank: np.ndarray, lower_is_better: bool) -> float:
    """随机抽 100,000 对虚构选手，判对真实强弱先后的比例（truth_rank 越小越强）。"""
    rng = np.random.default_rng(12345)
    n = len(score)
    i = rng.integers(0, n, size=100_000)
    j = rng.integers(0, n, size=100_000)
    ok = (truth_rank[i] != truth_rank[j]) & np.isfinite(score[i]) & np.isfinite(score[j])
    i, j = i[ok], j[ok]
    tie = score[i] == score[j]
    if lower_is_better:
        good = (~tie) & ((score[i] < score[j]) == (truth_rank[i] < truth_rank[j]))
    else:
        good = (~tie) & ((score[i] > score[j]) == (truth_rank[i] < truth_rank[j]))
    return float((good.sum() + 0.5 * tie.sum()) / len(i))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    params = WorldParams(
        n_accounts=4_000,
        n_steps=10_000,
        rank_sd=0.030,          # 接近中宽人群真实平均顺位标准差 0.030 位
        seed=20261205,
    )
    print(f"[1/4] 生成虚构联赛（{params.n_accounts:,} 名虚构选手，{params.n_steps:,} 时段，rank_sd={params.rank_sd}）...", flush=True)
    world = generate_world(params)
    rec = world.records()
    ev_all = evaluate_world(world, use="all", with_opp=False)
    ev_first = evaluate_world(world, use="first", with_opp=False)
    sdan = stable_dan_from_ranks(rec.y, rec.offsets)

    n_games = ev_all["n_games"]
    truth = ev_all["mu_real"]        # 在所打对局里的真实平均顺位（越小越强）
    t_level = ev_all["t_level"]      # 固定人群真值

    print(f"  共模拟 {world.n_tables:,} 个半庄；活跃选手（≥200 局）{int(np.sum(n_games >= 200)):,} 名，（≥1,000 局）{int(np.sum(n_games >= 1000)):,} 名。", flush=True)

    # ---- 2. 活跃选手名册（≥200 局）
    print("[2/4] 汇总虚构选手名册与方法对比...", flush=True)
    act_idx = np.flatnonzero(n_games >= 200)
    # 按真实水平排序的真实名次（1 = 最强，平均顺位最小）
    true_order = np.argsort(truth[act_idx])
    true_rank = np.empty(len(act_idx), dtype=np.int64)
    true_rank[true_order] = np.arange(1, len(act_idx) + 1)

    est_c45 = ev_all["c45__hm"][act_idx]
    est_raw = ev_all["raw__hm"][act_idx]
    rank_c45 = np.empty(len(act_idx), dtype=np.int64)
    rank_c45[np.argsort(est_c45)] = np.arange(1, len(act_idx) + 1)
    rank_raw = np.empty(len(act_idx), dtype=np.int64)
    rank_raw[np.argsort(est_raw)] = np.arange(1, len(act_idx) + 1)

    roster_rows = []
    out_map = {0: "打满仍在桌", 1: "掉段出局", 2: "自愿停手"}
    for pos, i in enumerate(act_idx):
        roster_rows.append(dict(
            fictional_id=f"F{i + 1:04d}",
            n_games=int(n_games[i]),
            career_outcome=out_map.get(int(ev_all["final_outcome"][i]), "未知"),
            final_dan=int(world.final_dan[i]),
            stable_dan=(round(float(sdan[i]), 2) if np.isfinite(sdan[i]) else ""),
            true_avg_rank=round(float(truth[i]), 4),
            true_rank=int(true_rank[pos]),
            raw_mean=round(float(ev_all["raw__mean"][i]), 4),
            corr45_mean=round(float(ev_all["c45__mean"][i]), 4),
            raw_hier_mean=round(float(ev_all["raw__hm"][i]), 4),
            raw_hier_sd=round(float(ev_all["raw__hsd"][i]), 4),
            raw_hier_rank=int(rank_raw[pos]),
            corr45_hier_mean=round(float(ev_all["c45__hm"][i]), 4),
            corr45_hier_sd=round(float(ev_all["c45__hsd"][i]), 4),
            corr45_hier_lo95=round(float(ev_all["c45__hlo"][i]), 4),
            corr45_hier_hi95=round(float(ev_all["c45__hhi"][i]), 4),
            corr45_hier_rank=int(rank_c45[pos]),
            corr45_cs95_lo=round(float(ev_all["c45__alo"][i]), 4),
            corr45_cs95_hi=round(float(ev_all["c45__ahi"][i]), 4),
            corr45_hier_covers_truth=bool(ev_all["c45__hlo"][i] <= truth[i] <= ev_all["c45__hhi"][i]),
        ))
    roster_rows.sort(key=lambda r: r["corr45_hier_rank"])
    write_csv(OUT_DIR / "rep0_fictional_roster.csv", roster_rows)

    # ---- 方法对比表（分层：≥200 / ≥500 / ≥1,000）
    comp_rows = []
    methods = [
        ("现行段位（终局段位）", world.final_dan.astype(float), False, None, None),
        ("安定段位", sdan, False, None, None),
        ("原始平均顺位（样本均值）", ev_all["raw__mean"], True, ev_all["raw__nlo"], ev_all["raw__nhi"]),
        ("牌运修正顺位（45% 样本均值）", ev_all["c45__mean"], True, ev_all["c45__nlo"], ev_all["c45__nhi"]),
        ("原始层级后验", ev_all["raw__hm"], True, ev_all["raw__hlo"], ev_all["raw__hhi"]),
        ("牌运修正层级后验（45%）", ev_all["c45__hm"], True, ev_all["c45__hlo"], ev_all["c45__hhi"]),
    ]
    for min_g in (200, 500, 1000):
        m = (n_games >= min_g) & np.isfinite(truth)
        ng = int(m.sum())
        if ng < 50:
            continue
        tr = truth[m]
        k10 = max(1, int(round(0.10 * ng)))
        top10_true = set(np.argsort(tr)[:k10].tolist())
        top50_true = set(np.argsort(tr)[:min(50, ng)].tolist())
        for mname, vals, lower_better, lo95, hi95 in methods:
            v = vals[m]
            ok = np.isfinite(v)
            v_ok, tr_ok = v[ok], tr[ok]
            sgn = 1.0 if lower_better else -1.0
            sp_r = float(stats.spearmanr(sgn * v_ok, tr_ok).statistic)
            pe_r = float(np.corrcoef(sgn * v_ok, tr_ok)[0, 1])
            ord_m = np.argsort(v_ok) if lower_better else np.argsort(-v_ok)
            # 在 ok 子集上算 top10 / top50 重合
            ok_idx = np.flatnonzero(ok)
            top10_est = set(ok_idx[ord_m[:k10]].tolist())
            top50_est = set(ok_idx[ord_m[:min(50, len(ord_m))]].tolist())
            rmse = float(np.sqrt(np.mean((v_ok - tr_ok) ** 2))) if lower_better else float("nan")
            cov95 = float(np.mean((tr >= lo95[m]) & (tr <= hi95[m]))) if lo95 is not None else float("nan")
            pacc = pairwise_accuracy(v, tr, lower_better)
            comp_rows.append(dict(
                min_games=min_g, n_players=ng, method=mname,
                spearman_with_truth=round(sp_r, 4),
                pearson_with_truth=round(pe_r, 4),
                pairwise_acc=round(pacc, 4),
                top10pct_overlap=round(len(top10_est & top10_true) / k10, 4),
                top50_overlap=round(len(top50_est & top50_true) / min(50, ng), 4),
                rmse=(round(rmse, 4) if np.isfinite(rmse) else ""),
                cov95=(round(cov95, 4) if np.isfinite(cov95) else ""),
            ))
    write_csv(OUT_DIR / "rep0_method_comparison.csv", comp_rows)

    # ---- 3. 停手偏差对比（第一段在桌记录：严格由战绩决定的停时）
    print("[3/4] 汇总停手偏差与区间覆盖对照...", flush=True)
    stop_rows = []
    nf = ev_first["n_first"]
    fo = ev_first["first_outcome"]
    tr_f = ev_first["mu_real"]
    for code, lab in ((-99, "全体（≥30局）"), (0, "打满仍在桌"), (1, "掉段出局"), (2, "自愿停手")):
        m = (nf >= 30) & np.isfinite(tr_f) & (np.ones_like(fo, bool) if code == -99 else (fo == code))
        cnt = int(m.sum())
        if cnt < 20:
            continue
        stop_rows.append(dict(
            group=lab, n_players=cnt,
            mean_games=round(float(nf[m].mean()), 1),
            median_games=round(float(np.median(nf[m])), 1),
            bias_raw_mean=round(float((ev_first["raw__mean"][m] - tr_f[m]).mean()), 4),
            bias_corr45_mean=round(float((ev_first["c45__mean"][m] - tr_f[m]).mean()), 4),
            bias_raw_hier=round(float((ev_first["raw__hm"][m] - tr_f[m]).mean()), 4),
            bias_corr45_hier=round(float((ev_first["c45__hm"][m] - tr_f[m]).mean()), 4),
            clt95_cov_raw=round(float(np.mean((tr_f[m] >= ev_first["raw__nlo"][m]) & (tr_f[m] <= ev_first["raw__nhi"][m]))), 4),
            clt95_cov_corr45=round(float(np.mean((tr_f[m] >= ev_first["c45__nlo"][m]) & (tr_f[m] <= ev_first["c45__nhi"][m]))), 4),
            cs95_anytime_cov_corr45=round(float(np.mean(ev_first["c45__amiss"][m] == 0)), 4),
            hier95_cov_corr45=round(float(np.mean((tr_f[m] >= ev_first["c45__hlo"][m]) & (tr_f[m] <= ev_first["c45__hhi"][m]))), 4),
        ))
    write_csv(OUT_DIR / "rep0_stopping_bias.csv", stop_rows)

    # ---- 4. 分辨率表（平均顺位口径，rank_sd = 0.030，原始单局方差 1.25，45% 修正后 0.6875）
    print("[4/4] 生成分辨率表与展示报告...", flush=True)
    res_rows = []
    V = params.rank_sd ** 2
    for N in (200, 500, 1000, 2000, 3000, 5000):
        for tag, s2 in (("原始名次（无修正）", 1.25), ("牌运修正（降幅 45%）", 1.25 * 0.55)):
            nv = s2 / N
            R = V / (V + nv)
            post_sd = float(np.sqrt(V * nv / (V + nv)))
            # 两独立样本均值之差标准误 = sqrt(2 * s2 / N)；以 95% 单侧把握（z=1.645）或 95% 双侧（z=1.96）分开的最小真差距
            gap_95_two = Z95 * np.sqrt(2.0 * nv)
            # 随机两人比较：后验差 ~ N(0, 2 * R * V)，后验标准差 = sqrt(2 * (1 - R) * V)
            # P(Φ(|Z| * sqrt(R/(1-R))) >= c) = 2 * (1 - Φ(z_c * sqrt((1-R)/R)))
            ratio = np.sqrt((1.0 - R) / max(R, 1e-12))
            sh80 = float(2.0 * stats.norm.sf(Z80 * ratio))
            sh90 = float(2.0 * stats.norm.sf(Z90 * ratio))
            sh95 = float(2.0 * stats.norm.sf(Z95 * ratio))
            # 随机两人判对先后的平均把握 = 0.5 + arctan(sqrt(R/(1-R))) / pi
            avg_conf = float(0.5 + np.arctan(np.sqrt(R / max(1.0 - R, 1e-12))) / np.pi)
            res_rows.append(dict(
                N_games=N, method=tag, single_game_var=round(s2, 4),
                reliability_R=round(R, 4), post_sd_rank=round(post_sd, 4),
                min_gap_95ci_twosided=round(float(gap_95_two), 4),
                avg_pairwise_conf=round(avg_conf, 4),
                share_pairs_ge80=round(sh80, 4),
                share_pairs_ge90=round(sh90, 4),
                share_pairs_ge95=round(sh95, 4),
            ))
    write_csv(OUT_DIR / "rep0_resolution_table.csv", res_rows)

    # ---- 生成展示报告 Markdown
    md = [
        "# REP-0：虚构联赛展示报告（代替真人榜单的对外展示品）",
        "",
        "本报告展示由重采样模拟器 `SIM-1` 生成的**完全虚构联赛**（4,000 名虚构选手 `F0001–F4000`，共模拟 "
        f"{world.n_tables:,} 个半庄，选手真实平均顺位标准差设定为 {params.rank_sd:.3f} 位，按真实升降段、掉段回归与自愿停手规则运行，牌运修正降幅取 45%）。",
        "**不含任何真实玩家或真实对局**；任何人运行 `python scripts/rep/run_rep0_league.py` 即可按相同随机种子（`20261205`）精确复现。",
        "",
        "## 一、虚构联赛前 20 名榜单（按牌运修正层级后验排序，与设定真值逐人对照）",
        "",
        "| 修正后排名 | 虚构编号 | 半庄数 | 终局段位 | 真实顺位（真名次） | 原始顺位 | 修正顺位 | 修正层级后验 [95% 区间] | 区间盖住真值 | 原始层级排名 |",
        "|---:|---|---:|---:|---|---:|---:|---|---|---:|",
    ]
    def _fmt_dan(d: int) -> str:
        if d <= 0:
            return "掉出凤凰桌"
        if d >= 11:
            return "天凤位"
        return f"{d}段"

    for r in roster_rows[:20]:
        ok_s = "是" if r["corr45_hier_covers_truth"] else "否"
        md.append(
            f"| {r['corr45_hier_rank']} | `{r['fictional_id']}` | {r['n_games']:,} | {_fmt_dan(r['final_dan'])} | "
            f"{r['true_avg_rank']:.4f}（第 {r['true_rank']}） | {r['raw_mean']:.4f} | {r['corr45_mean']:.4f} | "
            f"{r['corr45_hier_mean']:.4f} [{r['corr45_hier_lo95']:.4f}, {r['corr45_hier_hi95']:.4f}] | {ok_s} | 第 {r['raw_hier_rank']} |"
        )

    md += [
        "",
        "## 二、各指标与设定真值对比（活跃选手 ≥ 500 局与 ≥ 1,000 局）",
        "",
        "| 最低场数 | 选手数 | 指标 | 秩相关 (Spearman) | 线性相关 | 两两判对率 | 前 10% 重合 | 前 50 重合 | RMSE | 95% 覆盖 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comp_rows:
        if r["min_games"] in (500, 1000):
            cov_s = f"{100 * r['cov95']:.1f}%" if r["cov95"] != "" else "—"
            md.append(
                f"| ≥{r['min_games']:,} | {r['n_players']:,} | {r['method']} | {r['spearman_with_truth']:.3f} | "
                f"{r['pearson_with_truth']:.3f} | {100 * r['pairwise_acc']:.1f}% | {100 * r['top10pct_overlap']:.1f}% | "
                f"{100 * r['top50_overlap']:.1f}% | {r['rmse'] if r['rmse'] != '' else '—'} | {cov_s} |"
            )

    md += [
        "",
        "## 三、“看战绩停手”之下的偏差与区间覆盖（第一段在桌记录，≥ 30 局）",
        "",
        "| 结局分组 | 选手数 | 平均场数 | 原始均值偏差 | 修正均值偏差 | 修正层级后验偏差 | 普通 95% 覆盖（原始/修正） | 随时有效 95% 覆盖（修正） | 层级 95% 覆盖（修正） |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in stop_rows:
        md.append(
            f"| {r['group']} | {r['n_players']:,} | {r['mean_games']:.1f} | {r['bias_raw_mean']:+.4f} | "
            f"{r['bias_corr45_mean']:+.4f} | {r['bias_corr45_hier']:+.4f} | "
            f"{100 * r['clt95_cov_raw']:.1f}% / {100 * r['clt95_cov_corr45']:.1f}% | "
            f"{100 * r['cs95_anytime_cov_corr45']:.1f}% | {100 * r['hier95_cov_corr45']:.1f}% |"
        )

    md += [
        "",
        "## 四、分辨率表（平均顺位口径，人群真实标准差 0.030 位）",
        "",
        "| 半庄数 N | 方法 | 可靠度 R | 后验标准差（位） | 95% 显著最小差距（位） | 随机两人平均把握 | 把握 ≥ 80% 配对 | ≥ 90% | ≥ 95% |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_rows:
        md.append(
            f"| {r['N_games']:,} | {r['method']} | {r['reliability_R']:.3f} | {r['post_sd_rank']:.4f} | "
            f"{r['min_gap_95ci_twosided']:.4f} | {100 * r['avg_pairwise_conf']:.1f}% | "
            f"{100 * r['share_pairs_ge80']:.1f}% | {100 * r['share_pairs_ge90']:.1f}% | {100 * r['share_pairs_ge95']:.1f}% |"
        )

    (OUT_DIR / "rep0_league_showcase.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_sec=round(time.time() - t0, 1),
        seed=params.seed,
        n_fictional_accounts=params.n_accounts,
        n_simulated_games=int(world.n_tables),
        n_active_ge200=int(len(act_idx)),
        note="全部为程序生成的虚构选手与模拟对局，不含任何真实账号或真实牌谱数据。",
    )
    (OUT_DIR / "summary_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"REP-0 完成（{time.time() - t0:.1f} 秒），输出至 {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
