# -*- coding: utf-8 -*-
"""Figures for the paper draft (2026-12-07), journal style.

Every figure is drawn from result tables already in results/ (no estimate is recomputed here);
the exact numbers plotted are written next to each figure as a CSV in results/paper/.
Style: Times New Roman (read from the Windows font folder, nothing installed), closed black frame,
inward ticks on all sides, no in-figure titles (captions live in the paper), panel letters,
series told apart by marker and line style as well as colour so that greyscale prints work.
Output: paper/figures/<name>.png (300 dpi) and paper/figures/pdf/<name>.pdf (vector).

Usage: python make_figures.py   (paths are resolved relative to this file; needs numpy + matplotlib)
"""
import csv
import math
import os
from datetime import date

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.font_manager as fm  # noqa: E402
from matplotlib.ticker import NullFormatter, FixedLocator, AutoMinorLocator  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(ROOT, "results")
OUTFIG = os.path.join(ROOT, "paper", "figures")
OUTPDF = os.path.join(OUTFIG, "pdf")
OUTDAT = os.path.join(RES, "paper")
for d in (OUTFIG, OUTPDF, OUTDAT):
    os.makedirs(d, exist_ok=True)

for cand in ("/mnt/c/Windows/Fonts", "C:/Windows/Fonts"):
    for f in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        p = os.path.join(cand, f)
        if os.path.exists(p):
            fm.fontManager.addfont(p)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.linewidth": 0.8, "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black", "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0, "ytick.minor.size": 2.0, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6, "ytick.minor.width": 0.6, "axes.grid": False,
    "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False, "legend.framealpha": 1.0,
    "legend.borderpad": 0.4, "legend.handlelength": 2.2, "patch.linewidth": 0.7,
    "lines.linewidth": 1.1, "lines.markersize": 4.5, "errorbar.capsize": 2.5,
    "savefig.dpi": 300, "figure.dpi": 100, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})

# Muted colour palette (Tableau 10): coloured but not loud; markers/line styles still differ per series.
BLACK, GREY, LGREY = "#000000", "#7f7f7f", "#c7c7c7"
BLUE, ORANGE, RED, TEAL, GREEN = "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"
YELLOW, PURPLE, BROWN, LBLUE, LORANGE = "#EDC948", "#B07AA1", "#9C755F", "#A0CBE8", "#FFBE7D"
EDGE = "#333333"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, header, rows):
    with open(os.path.join(OUTDAT, name), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save(fig, stem):
    fig.savefig(os.path.join(OUTFIG, stem + ".png"), facecolor="white")
    fig.savefig(os.path.join(OUTPDF, stem + ".pdf"), facecolor="white", metadata={"CreationDate": None})   # 不写生成时刻，重跑逐字节相同
    plt.close(fig)
    print("wrote", stem)


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")


def minor(ax, x=True, y=True):
    if x:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    if y:
        ax.yaxis.set_minor_locator(AutoMinorLocator())


# ---------------------------------------------------------------------------------------------
def fig_toy():
    txt = open(os.path.join(RES, "toy", "exact_checks_summary.txt"), encoding="utf-8").read()
    rand = txt.split("表：随机策略组合")[1].split("表：确定/怪策略组合")[0]
    weird = txt.split("表：确定/怪策略组合")[1].split("表：(b)")[0]
    rows, maxbias = [], 0.0
    for block, kind in ((rand, "random policies"), (weird, "deterministic/odd policies")):
        for ln in block.splitlines():
            p = [s.strip() for s in ln.split("|")]
            if len(p) == 11 and p[1] in ("zero", "random", "exact", "exact+noise"):
                maxbias = max(maxbias, float(p[3]))
                rows.append([kind, p[0], p[1], int(p[2]), float(p[3]), float(p[4]), float(p[5]), float(p[8]), float(p[9]), float(p[10])])
    write_csv("fig04_toy_exact.csv", ["policy_set", "setting", "value_function", "n_profiles", "max_abs_bias", "max_cond_mean", "max_node_cov", "vr_min", "vr_mean", "vr_max"], rows)
    settings = ["2人", "3人", "2人+指示牌", "3人+指示牌"]
    names = ["2 players", "3 players", "2 players\n+ indicator", "3 players\n+ indicator"]
    fams = [("zero", r"$f\equiv 0$", "o", GREY, GREY), ("random", r"random $f$", "s", ORANGE, ORANGE),
            ("exact+noise", r"exact $+$ noise", "^", GREEN, GREEN), ("exact", r"exact $E[Y\mid H,X]$", "D", BLUE, BLUE)]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(settings))
    for j, (fk, lab, mk, fc, ec) in enumerate(fams):
        r = {row[1]: row for row in rows if row[0] == "random policies" and row[2] == fk}
        m = np.array([r[s][8] for s in settings])
        lo = np.array([r[s][7] for s in settings])
        hi = np.array([r[s][9] for s in settings])
        ax.errorbar(x + (j - 1.5) * 0.17, m, yerr=[m - lo, hi - m], fmt=mk, mfc=fc, mec=EDGE, mew=0.6, ecolor=ec, color=ec, ms=6, elinewidth=1.0, capsize=2.5, label=lab)
    ax.axhline(1.0, color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5]))
    ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.1, 6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel(r"$\mathrm{Var}(Y-L)\,/\,\mathrm{Var}(Y)$")
    ax.text(0.015, 0.04, r"max $|E[Y-L]-E[Y]|$ over all profiles and seats $= %.1f\times10^{-16}$" % (maxbias * 1e16), transform=ax.transAxes, fontsize=8.5)
    ax.legend(loc="upper left", ncol=4, columnspacing=1.0, handletextpad=0.3)
    save(fig, "fig04_toy_exact")


def fig_uniformity():
    rows = [r for r in read_csv(os.path.join(RES, "replay_checks", "calibration_cell_tile.csv")) if float(r["V"]) >= 5]
    z = np.sort(np.array([float(r["z"]) for r in rows]))
    n = len(z)
    bins = np.arange(-4.25, 4.26, 0.25)
    h, _ = np.histogram(z, bins=bins)
    cen = (bins[:-1] + bins[1:]) / 2
    exp = n * 0.25 * np.exp(-cen ** 2 / 2) / math.sqrt(2 * math.pi)
    write_csv("fig03_uniformity_z.csv", ["bin_from", "bin_to", "observed_cells", "expected_under_N01"], [[bins[i], bins[i + 1], int(h[i]), round(exp[i], 2)] for i in range(len(h))])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    ax.hist(z, bins=bins, histtype="bar", color=LBLUE, edgecolor=BLUE, lw=0.6, label=f"Observed ($n$ = {n:,})")
    xs = np.linspace(-4.25, 4.25, 400)
    ax.plot(xs, n * 0.25 * np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), color=RED, lw=1.4, label=r"$\mathcal{N}(0,1)$ density")
    ax.set_xlim(-4.25, 4.25)
    ax.set_ylim(0, 600)
    ax.set_xlabel(r"Standardized residual $z$")
    ax.set_ylabel("Number of cells")
    minor(ax)
    ax.legend(loc="upper left")
    ax.text(0.97, 0.95, f"mean = {z.mean():+.4f}\nSD = {z.std(ddof=1):.4f}", transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
    panel(ax, "a")
    ax = axes[1]
    from statistics import NormalDist
    q = np.array([NormalDist().inv_cdf((i + 0.5) / n) for i in range(n)])
    ax.plot(q, z, "o", ms=2.4, mfc=LBLUE, mec=BLUE, mew=0.5)
    ax.plot([-4, 4], [-4, 4], color=RED, lw=1.0, ls=(0, (4, 3)))
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_xlabel("Theoretical quantile")
    ax.set_ylabel(r"Observed $z$ quantile")
    ax.set_aspect("equal")
    minor(ax)
    panel(ax, "b", x=-0.2)
    fig.subplots_adjust(wspace=0.32)
    save(fig, "fig03_uniformity_z")


def fig_sealed_vr():
    th = {r["metric"]: r for r in read_csv(os.path.join(RES, "sealed_th", "test1_luck_metrics.csv"))}
    ms = read_csv(os.path.join(RES, "sealed_ms", "test1_luck_metrics.csv"))
    items = [
        ("Tenhou 2025, average rank", float(th["avg_rank"]["var_ratio"]), float(th["avg_rank"]["vr_se"]), (0.48, 0.54), int(th["avg_rank"]["n_games"])),
        ("Tenhou 2025, 7-dan net points", float(th["7dan_pt"]["var_ratio"]), float(th["7dan_pt"]["vr_se"]), (0.49, 0.55), int(th["7dan_pt"]["n_games"])),
        ("Tenhou 2025, 10-dan net points", float(th["10dan_pt"]["var_ratio"]), float(th["10dan_pt"]["vr_se"]), (0.50, 0.56), int(th["10dan_pt"]["n_games"])),
    ]
    lab = {("throne", "2026"): "Throne 2026, rank-point score", ("jade", "2025"): "Jade 2025, truncated score", ("jade", "2026"): "Jade 2026, truncated score"}
    band = {"throne": (0.49, 0.56), "jade": (0.59, 0.66)}
    for r in sorted(ms, key=lambda r: (r["room"] != "throne", r["year"])):
        items.append((lab[(r["room"], r["year"])], float(r["var_ratio"]), float("nan"), band[r["room"]], int(r["n_games"])))
    write_csv("fig05_sealed_variance_ratio.csv", ["test", "variance_ratio", "jackknife_se", "preregistered_low", "preregistered_high", "games"], [[a, b, c, d[0], d[1], e] for a, b, c, d, e in items])
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    k = len(items)
    for i, (name, vr, se, (lo, hi), n) in enumerate(items):
        y = k - 1 - i
        col = BLUE if name.startswith("Tenhou") else (ORANGE if name.startswith("Throne") else GREEN)
        ax.add_patch(plt.Rectangle((lo, y - 0.3), hi - lo, 0.6, facecolor="#dce6f2", edgecolor="#9fb3cc", lw=0.6))
        if not math.isnan(se):
            ax.errorbar([vr], [y], xerr=[[1.96 * se], [1.96 * se]], fmt="o", color=col, mfc=col, mec=EDGE, mew=0.6, ms=6, elinewidth=1.0, capsize=2.5)
        else:
            ax.plot([vr], [y], "o", color=col, mec=EDGE, mew=0.6, ms=6)
        ax.text(0.712, y, f"{vr:.4f}", va="center", fontsize=9)
        ax.text(0.785, y, f"{n:,}", va="center", ha="right", fontsize=9)
    ax.text(0.712, k - 0.35, "Ratio", fontsize=9, fontweight="bold", va="bottom")
    ax.text(0.785, k - 0.35, "Games", fontsize=9, fontweight="bold", va="bottom", ha="right")
    ax.set_yticks(range(k))
    ax.set_yticklabels([it[0] for it in items[::-1]])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_xlim(0.44, 0.70)
    ax.set_ylim(-0.6, k - 0.1)
    ax.set_xlabel(r"Variance ratio $\mathrm{Var}(Y-L)\,/\,\mathrm{Var}(Y)$ on sealed games")
    minor(ax, y=False)
    ax.spines["right"].set_visible(True)
    save(fig, "fig05_sealed_variance_ratio")


def fig_categories():
    rows = read_csv(os.path.join(RES, "val7", "val7_category_distribution.csv"))
    sets = [("tenhou_2024_7dan_pt", "Tenhou 2024 (7-dan net points)", BLUE, ""), ("majsoul_throne_2024_s2_pt", "Throne 2024 (rank-point score)", ORANGE, "")]
    cats = [("draw", "Draws (incl. replacement)"), ("ura", "Ura-dora indicators"), ("deal", "Deal assignment"), ("ind", "Dora and kan-dora indicators"), ("start", "Seat order")]
    data = {(r["dataset"], r["category"]): float(r["share_of_luck_var"]) for r in rows}
    write_csv("fig07_category_share.csv", ["dataset", "category", "share_of_correction_variance"], [[s, c, data[(s, c)]] for s, _, _, _ in sets for c, _ in cats])
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    y = np.arange(len(cats))
    for j, (s, sl, fc, hatch) in enumerate(sets):
        v = [data[(s, c)] * 100 for c, _ in cats]
        ax.barh(y + (j - 0.5) * 0.34, v, height=0.32, color=fc, edgecolor=EDGE, hatch=hatch, lw=0.5, alpha=0.9, label=sl)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.8, yy + (j - 0.5) * 0.34, f"{vv:.1f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([c[1] for c in cats])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the variance of the total correction (%)")
    minor(ax, y=False)
    ax.legend(loc="lower right")
    save(fig, "fig07_category_share")


def fig_learning():
    rows = [r for r in read_csv(os.path.join(RES, "luck_big", "LC", "learning_curve_main.csv")) if r["系列"] == "数据量"]
    n = np.array([float(r["训练样本数"]) for r in rows])
    vr = np.array([float(r["摸牌项方差比(β=1)"]) for r in rows])
    se = np.array([float(r["刀切SE"]) for r in rows])
    write_csv("fig06_learning_curve.csv", ["training_samples", "draw_term_variance_ratio", "jackknife_se", "label"], [[int(a), b, c, r["标签"]] for a, b, c, r in zip(n, vr, se, rows)])
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.errorbar(n / 1e6, vr, yerr=1.96 * se, fmt="o-", color=BLUE, mfc=BLUE, mec=EDGE, mew=0.6, ms=6, lw=1.4, elinewidth=1.0, capsize=2.5)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(list(n / 1e6)))
    ax.set_xticklabels([f"{v:.1f}" for v in n / 1e6])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Training samples for the draw value function (millions)")
    ax.set_ylabel("Variance ratio, draw term")
    ax.set_ylim(0.555, 0.630)
    minor(ax, x=False)
    save(fig, "fig06_learning_curve")


def fig_stopping():
    rows = read_csv(os.path.join(RES, "acc2b", "acc2b_stopping_rule.csv"))
    groups = [("all", "All"), ("stopped_low_demoted", "Stopped after\nbad run"), ("stopped_high_target", "Stopped at\ntarget"), ("survived_full", "Played all\n1,000 games")]
    meths = [("clt95_cov_corr", "Ordinary 95% interval", RED, ""), ("cs95_stop_cov_corr", "Anytime-valid 95% CS", BLUE, ""), ("hier95_cov_corr", "Hierarchical 95% posterior", GREEN, "")]
    sets = [("tenhou_7dan", "Tenhou synthetic accounts"), ("ms_throne", "Throne synthetic accounts")]
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
    for ax, (ds, title), letter in zip(axes, sets, "ab"):
        d = {r["group"]: r for r in rows if r["dataset"] == ds}
        x = np.arange(len(groups))
        for j, (mk, ml, fc, hatch) in enumerate(meths):
            v = [float(d[g][mk]) for g, _ in groups]
            out += [[ds, g, mk, float(d[g][mk])] for g, _ in groups]
            ax.bar(x + (j - 1) * 0.26, v, width=0.25, color=fc, edgecolor=EDGE, hatch=hatch, lw=0.5, alpha=0.9, label=ml)
        ax.axhline(0.95, color=BLACK, lw=0.8, ls=(0, (4, 3)))
        ax.set_xticks(x)
        ax.set_xticklabels([g[1] for g in groups], fontsize=8.5)
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.set_ylim(0.80, 1.02)
        ax.set_title(title, fontsize=9.5)
        minor(ax, x=False)
        panel(ax, letter, x=-0.1 if letter == "a" else -0.04)
    axes[0].set_ylabel("Coverage of the true level")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True)
    fig.subplots_adjust(wspace=0.06)
    write_csv("fig08_stopping_coverage.csv", ["dataset", "group", "method", "coverage"], out)
    save(fig, "fig08_stopping_coverage")


def fig_league():
    rows = read_csv(os.path.join(RES, "rep0", "rep0_method_comparison.csv"))
    meth = [("现行段位（终局段位）", "Current dan", GREY, (0, (1, 1.5)), "x", GREY),
            ("安定段位", "Stable dan", BROWN, (0, (5, 2)), "+", BROWN),
            ("原始平均顺位（样本均值）", "Raw average", ORANGE, (0, (5, 2)), "o", "white"),
            ("原始层级后验", "Raw, hierarchical posterior", ORANGE, "-", "s", ORANGE),
            ("牌运修正顺位（45% 样本均值）", "Luck-corrected average", BLUE, (0, (5, 2)), "o", "white"),
            ("牌运修正层级后验（45%）", "Luck-corrected, hierarchical posterior", BLUE, "-", "s", BLUE)]
    out = []
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    for mk, ml, col, ls, mar, mfc in meth:
        rr = [r for r in rows if r["method"] == mk]
        y = [float(r["spearman_with_truth"]) for r in rr]
        out += [[mk, ml, int(r["min_games"]), float(r["spearman_with_truth"])] for r in rr]
        ax.plot([0, 1, 2], y, color=col, ls=ls, marker=mar, mfc=mfc, mec=col, ms=5.5, lw=1.4, label=ml)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([r"$\geq$200", r"$\geq$500", r"$\geq$1,000"])
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.25, 2.25)
    ax.set_ylim(0.3, 0.9)
    minor(ax, x=False)
    ax.set_xlabel("Minimum games per fictional player")
    ax.set_ylabel("Spearman correlation with true level")
    ax.legend(loc="center left", bbox_to_anchor=(1.03, 0.5), fontsize=8.5, ncol=1)
    write_csv("fig10_fictional_league.csv", ["method_cn", "method", "min_games", "spearman_with_truth"], out)
    save(fig, "fig10_fictional_league")


STYLE_REC = {  # consistent encodings for record-based and decision-based information levels
    "raw": dict(color=ORANGE, ls=(0, (1, 1.5)), marker="o", mfc="white"),
    "cor_old": dict(color=TEAL, ls=(0, (5, 2)), marker="s", mfc="white"),
    "cor": dict(color=BLUE, ls="-", marker="s", mfc=BLUE),
    "tech": dict(color=GREEN, ls="-", marker="^", mfc=GREEN),
    "S": dict(color=PURPLE, ls=(0, (5, 2)), marker="D", mfc=PURPLE),
}


def fig_resolution():
    th = read_csv(os.path.join(RES, "ind4", "step5_throne.csv"))
    # 玉之间：IND-FINAL（2026-12-08）在重建的终局成绩上重估的人群表（results/ind4/step5_jade_complete_main.csv 已是终局口径）
    jd = read_csv(os.path.join(RES, "ind4", "step5_jade_complete_main.csv"))
    th_rows = [("1. 只用原始成绩", "Raw record", "raw"), ("2. 只用修正后成绩", "Luck-corrected record (full information)", "cor"), ("3. 修正后成绩 + 逐手技术分", "Corrected record + decision score", "tech"), ("4. 修正后成绩 + 合成分 S", r"Corrected record + composite score $S$", "S")]
    jd_rows = [("1. 只用原始成绩", "Raw record", "raw"), ("2a. 只用修正后成绩（旧格式）", "Luck-corrected record (old-format logs, Jade only)", "cor_old"), ("2b. 只用修正后成绩（完整信息）", "Luck-corrected record (full information)", "cor"), ("3b. 完整信息修正 + 逐手技术分", "Corrected record + decision score", "tech"), ("4b. 完整信息修正 + 合成分 S", r"Corrected record + composite score $S$", "S")]
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for ax, rows, spec, title, letter in ((axes[0], th, th_rows, "Throne (complete records)", "a"), (axes[1], jd, jd_rows, r"Jade (complete-record equivalent, $p$ = 0.13)", "b")):
        for key, lab, sk in spec:
            rr = [r for r in rows if r["info"] == key]
            x = [int(r["N_complete"]) for r in rr]
            y = [float(r["avg_conf"]) for r in rr]
            out += [[title, lab, a, b, float(r["R"])] for a, b, r in zip(x, y, rr)]
            st = STYLE_REC[sk]
            ax.plot(x, y, color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], mec=st["color"], ms=5, lw=1.4, label=lab)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([200, 500, 1000, 2000, 3000]))
        ax.set_xticklabels(["200", "500", "1,000", "2,000", "3,000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(170, 3500)
        ax.set_xlabel("Hanchan in the record")
        ax.set_title(title, fontsize=9.5)
        panel(ax, letter, x=-0.14 if letter == "a" else -0.04)
    axes[0].set_ylabel("Average pairwise confidence")
    axes[0].set_ylim(0.60, 0.92)
    minor(axes[0], x=False)
    h1, l1 = axes[1].get_legend_handles_labels()
    order = [0, 1, 2, 3, 4]
    fig.legend([h1[i] for i in order], [l1[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8.5)
    fig.subplots_adjust(wspace=0.06)
    write_csv("fig11_resolution.csv", ["room", "information", "N_complete", "avg_pair_confidence", "reliability_R"], out)
    save(fig, "fig11_resolution")


def fig_fixed_population():
    th = read_csv(os.path.join(RES, "ind4", "step5_throne.csv"))
    jd = read_csv(os.path.join(RES, "ind4", "step5_jade_complete_main.csv"))
    V_th = float([r for r in th if r["N_complete"] == "1000"][0]["V_smooth"])
    V_jd = float([r for r in jd if r["N_complete"] == "1000"][0]["V_smooth"])
    # 玉之间 s²：终局成绩、截到 2024-08-19（~/riichiskill/ms/runs/ind1/s2_jade_final.json，IND-FINAL）：原始 = ŷ 的账号内方差 + 最后一局残余方差
    specs = [("Throne", V_th, [("Raw record", 23329.0, "raw"), ("Luck-corrected record", 12064.0, "cor")]),
             ("Jade", V_jd, [("Raw record", 17285.71, "raw"), ("Corrected (old-format logs)", 10324.37, "cor_old"), ("Corrected (full information)", 9333.31, "cor")])]
    cs = np.linspace(0.60, 0.95, 141)
    k2 = np.tan((cs - 0.5) * math.pi) ** 2
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for ax, (title, V, recs), letter in zip(axes, specs, "ab"):
        for lab, s2, sk in recs:
            st = STYLE_REC[sk]
            ax.plot(cs * 100, s2 * k2 / V, color=st["color"], ls=st["ls"], lw=1.5, label=f"{lab} ($s^2$ = {s2:,.0f})")
            pts = []
            for c in (0.80, 0.85, 0.90, 0.95):
                nn = s2 * math.tan((c - 0.5) * math.pi) ** 2 / V
                pts.append((c * 100, nn))
                out.append([title, lab, s2, V, c, math.ceil(nn - 1e-9)])   # 第一次达到目标的整数局数：向上取整
            ax.plot([p[0] for p in pts], [p[1] for p in pts], st["marker"], color=st["color"], mfc=st["mfc"], mec=st["color"], ms=4.5)
        ax.set_yscale("log")
        ax.set_xlim(60, 96)
        ax.set_xlabel("Target average pairwise confidence (%)")
        ax.set_title(f"{title} ($V$ = {V:.2f})", fontsize=9.5)
        ax.legend(loc="upper left", fontsize=7.5)
        minor(ax, y=False)
        panel(ax, letter, x=-0.14 if letter == "a" else -0.04)
    axes[0].set_ylabel("Hanchan per player")
    axes[0].set_ylim(80, 1.5e5)
    fig.subplots_adjust(wspace=0.06)
    write_csv("fig12_fixed_population.csv", ["room", "record", "s2_within_account", "V_true_variance", "target_confidence", "hanchan_needed"], out)
    save(fig, "fig12_fixed_population")


def fig_calibration():
    th_i = [r for r in read_csv(os.path.join(RES, "sealed_th", "test3_interval_calib.csv")) if r["model"] == "corr_eb"]
    ms_i = [r for r in read_csv(os.path.join(RES, "sealed_ms", "test3_interval_calib.csv")) if r["room"] == "throne" and r["model"] == "part1_cor"]
    th_p = read_csv(os.path.join(RES, "sealed_th", "test3_pairwise_calib.csv"))
    ms_p = [r for r in read_csv(os.path.join(RES, "sealed_ms", "test3_pairwise_calib.csv")) if r["room"] == "throne"]
    jd_p = read_csv(os.path.join(RES, "sealed_ms", "jade_clean_oot_pair.csv"))
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    spec_i = ((th_i, "Tenhou 2025 (blind, 16 cells)", "o", BLUE, BLUE), (ms_i, "Throne 2026 (blind, 6 cells)", "s", ORANGE, ORANGE))
    for j, (rows, lab, mk, col, mfc) in enumerate(spec_i):
        for lvl, xpos in (("cov80", 0), ("cov95", 1)):
            v = np.array([float(r[lvl]) for r in rows]) * 100
            xs = xpos + (j - 0.5) * 0.3 + np.linspace(-0.07, 0.07, len(v))
            ax.plot(xs, v, mk, color=col, mfc=mfc, mec=EDGE, mew=0.5, ms=5, label=lab if lvl == "cov80" else None)
            out += [["coverage", lab, lvl, float(x), ""] for x in v]
    ax.plot([-0.42, 0.42], [80, 80], color=BLACK, lw=0.8, ls=(0, (4, 3)))
    ax.plot([0.58, 1.42], [95, 95], color=BLACK, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["80% interval", "95% interval"])
    ax.tick_params(axis="x", which="both", bottom=False, top=False)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("Observed coverage (%)")
    ax.set_ylim(74, 99)
    minor(ax, x=False)
    ax.legend(loc="center left", fontsize=7.5)
    panel(ax, "a", x=-0.2)
    ax = axes[1]
    spec_p = ((th_p, "Tenhou 2025 (blind)", "o", BLUE, BLUE), (ms_p, "Throne 2026 (blind)", "s", ORANGE, ORANGE), (jd_p, "Jade 2024 (development period)", "^", GREEN, GREEN))
    for rows, lab, mk, col, mfc in spec_p:
        rr = [r for r in rows if r["bin"] in ("pred_ge_0.60", "pred_ge_0.70", "all_pairs") and int(r["n_pairs"]) >= 500]
        x = np.array([float(r["pred_prob"]) for r in rr]) * 100
        y = np.array([float(r["actual_win"]) for r in rr]) * 100
        ax.plot(x, y, mk, color=col, mfc=mfc, mec=EDGE, mew=0.5, ms=5, label=lab)
        out += [["pairwise", lab, f'{r.get("metric", r.get("room", ""))}|{r.get("target")}|{r["bin"]}|{r.get("min_hist", r.get("horizon", ""))}', float(a), float(b)] for r, a, b in zip(rr, x, y)]
    ax.plot([50, 82], [50, 82], color=BLACK, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(52, 82)
    ax.set_ylim(45, 82)
    ax.set_xlabel("Predicted probability (%)")
    ax.set_ylabel("Observed frequency (%)")
    minor(ax)
    ax.legend(loc="upper left", fontsize=7.5)
    panel(ax, "b", x=-0.16)
    fig.subplots_adjust(wspace=0.32)
    write_csv("fig09_calibration.csv", ["panel", "series", "key", "x_or_value", "y"], out)
    save(fig, "fig09_calibration")


def fig_decision():
    # stage3_disc = the adopted version (discard decisions only; adding call decisions lowered predictive power)
    rows = read_csv(os.path.join(RES, "dec2", "stage3_disc", "main_table.csv"))
    keys = [("raw", "Raw record", "raw"), ("cor", "Luck-corrected record", "cor"), ("tech1", "Decision score (single number)", "tech"), ("techall", "All information combined", "S")]
    out = []
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    for j, (k, lab, sk) in enumerate(keys):
        rr = [r for r in rows if r["预测量代号"] == k and r["计分"].startswith("王座之间")]
        x = np.array([int(r["N"]) for r in rr], float)
        y = np.array([float(r["可预测部分的方差"]) for r in rr])
        lo = np.array([float(r["方差区间下限"]) for r in rr])
        hi = np.array([float(r["方差区间上限"]) for r in rr])
        st = STYLE_REC[sk]
        ax.errorbar(x * (1 + (j - 1.5) * 0.035), y, yerr=[y - lo, hi - y], color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], mec=st["color"], ms=5.5, lw=1.4, elinewidth=1.0, capsize=2.5, label=lab)
        out += [[k, lab, int(a), b, c, d] for a, b, c, d in zip(x, y, lo, hi)]
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([200, 500, 1000]))
    ax.set_xticklabels(["200", "500", "1,000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(160, 1250)
    ax.set_ylim(0, 21)
    minor(ax, x=False)
    ax.set_xlabel("Hanchan used to compute the predictor")
    ax.set_ylabel(r"Predictable variance (points$^2$)")
    ax.legend(loc="upper right", fontsize=7.8)
    write_csv("fig13_decision_layer.csv", ["predictor", "label", "N", "predictable_variance", "ci_low", "ci_high"], out)
    save(fig, "fig13_decision_layer")


def fig_dan_boundary():
    rows = read_csv(os.path.join(RES, "acc", "c9_within_account_dan_shift.csv"))
    pairs = ["七段→八段", "八段→九段", "九段→十段", "七段→九段", "七段→十段", "八段→十段"]
    en = {"七段→八段": r"7 $\rightarrow$ 8 dan", "八段→九段": r"8 $\rightarrow$ 9 dan", "九段→十段": r"9 $\rightarrow$ 10 dan", "七段→九段": r"7 $\rightarrow$ 9 dan", "七段→十段": r"7 $\rightarrow$ 10 dan", "八段→十段": r"8 $\rightarrow$ 10 dan"}
    modes = [("全量配对(每段≥50局)", "All games of each dan period", "o", RED, RED), ("剔除升降段前后10局内部段(每段≥50局)", "Excluding 10 games either side of each promotion/demotion", "s", BLUE, BLUE)]
    out = []
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    y = np.arange(len(pairs))
    for j, (mk, ml, mar, col, mfc) in enumerate(modes):
        d = {r["dan_pair"]: r for r in rows if r["mode"] == mk}
        v = np.array([float(d[p]["cor_diff_r4_pp"]) for p in pairs])
        se = np.array([float(d[p]["cor_se_r4_pp"]) for p in pairs])
        ax.errorbar(v, y + (j - 0.5) * 0.28, xerr=1.96 * se, fmt=mar, color=col, mfc=mfc, mec=EDGE, mew=0.5, ms=5.5, elinewidth=1.1, capsize=2.5, label=ml)
        out += [[p, mk, a, b, int(d[p]["n_acc"])] for p, a, b in zip(pairs, v, se)]
    ax.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels([en[p] for p in pairs])
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.invert_yaxis()
    ax.set_xlim(-1.15, 1.35)
    minor(ax, y=False)
    ax.set_xlabel("Change in luck-corrected 4th-place rate (percentage points)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8)
    write_csv("fig14_dan_boundary.csv", ["dan_pair", "mode", "diff_4th_rate_pp", "se_pp", "n_accounts"], out)
    save(fig, "fig14_dan_boundary")


def fig_jade_break():
    rows = read_csv(os.path.join(RES, "paper", "jade_seat_linkage_weekly.csv"))
    wk = [date.fromisoformat(r["week"]) for r in rows]
    spec = [(0, "Seat 0", BLUE, "-", "o", BLUE), (1, "Seat 1", TEAL, (0, (5, 2)), "s", TEAL), (2, "Seat 2", GREEN, (0, (1, 1.5)), "^", GREEN), (3, "Seat 3", RED, "-", "D", RED)]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for s, lab, col, ls, mk, mfc in spec:
        ax.plot(wk, [float(r[f"share_old_{s}"]) * 100 for r in rows], color=col, ls=ls, marker=mk, mfc=mfc, mec=col, ms=3.8, lw=1.3, label=lab)
    ax.axvline(date(2024, 8, 20), color=BLACK, lw=0.8, ls=(0, (4, 3)))
    ax.text(date(2024, 8, 23), 11.2, "2024-08-20", fontsize=8.5, rotation=90, va="bottom")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
    ax.set_xlim(date(2024, 2, 26), date(2025, 1, 6))
    ax.set_ylim(7, 17)
    minor(ax, x=False)
    ax.set_ylabel("Seats held by accounts first\nseen before 2022 (%)")
    ax.set_xlabel("Week of 2024 (Jade room)")
    ax.legend(loc="lower left", ncol=4, fontsize=8)
    save(fig, "fig15_jade_linkage_break")


if __name__ == "__main__":
    for fn in (fig_toy, fig_uniformity, fig_sealed_vr, fig_categories, fig_learning, fig_stopping, fig_league, fig_resolution, fig_fixed_population, fig_calibration, fig_decision, fig_dan_boundary, fig_jade_break):
        fn()
