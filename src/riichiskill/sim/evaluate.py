"""对一个世界里的每个账号，用各估计器与区间算一遍，输出“逐账号明细”（SIM-1 实验 1、2、4、8 的共同底表）。

记录口径（use 参数）：
- "first"：第一段在桌记录（从进入到第一次掉段出局或自愿停手为止，一直没停则到期末）。停时 N = 第一段的局数，
  这正是定理六说的“由战绩决定的停时”；与回归规则无关。
- "all"：账号的全部对局（含掉段后回来的各段），按期末状态分组。

真值：
- mu_real：账号在所用对局里“事前期望名次”的平均（定义规格第三节的实力档案 μ_i，含同桌对手的差异）。
  除含对手项的模型外，所有估计器都对它评价。
- t_level：账号水平 θ_i 对应的真实平均顺位 m(θ_i)（对手来自初始人群）。含对手项的模型估计的是它。
两者的差（组合效应）单独报告。

每个成绩口径（raw、c30、c45、c60）输出的列（前缀 "<口径>__"）：
  mean, se, nlo, nhi           逐人样本均值与普通正态区间
  hm, hsd, hlo, hhi            层级正态（不含对手项）后验
  om, osd, olo, ohi            含对手项的层级模型（水平 = μ0 + â）
  alo, ahi, amiss              渐近随时有效区间：终点区间、整条序列曾经不覆盖（-1 不适用）
  elo, ehi, ewid, emiss        经验伯恩斯坦随时有效区间（有界；上下界见 score_bounds）
  etlo, ethi, etwid, etmiss    同上，但上下界取该口径成绩在世界里的实际最小最大值（仅作灵敏度，不保证覆盖）
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from ..account import basic, cs, hier, opp
from .world import World

LENGTH_EDGES = (1, 51, 201, 501, 1001, 2001, 10 ** 9)
LENGTH_LABELS = ("1-50", "51-200", "201-500", "501-1000", "1001-2000", "2001+")
Z95 = float(stats.norm.ppf(0.975))


def length_bin(n: np.ndarray) -> np.ndarray:
    """局数 → 分档编号 0..5（局数为 0 的返回 -1）。"""
    b = np.searchsorted(np.array(LENGTH_EDGES[1:-1]), n, side="right")
    return np.where(n >= 1, b, -1)


def score_bounds(beta: float, clip: float) -> tuple[float, float]:
    """修正后成绩的先验界：y∈[1,4]，|d| ≤ 1.5·clip（d = ℓ - 同桌均值，|ℓ|≤clip），ŷ = y - β d。"""
    pad = abs(beta) * 1.5 * clip
    return 1.0 - pad, 4.0 + pad


def prefix_mask(offsets: np.ndarray, n_use: np.ndarray) -> np.ndarray:
    """账号-序列里每个账号取前 n_use[i] 行的布尔掩码。"""
    n_games = np.diff(offsets)
    pos = np.arange(offsets[-1]) - np.repeat(offsets[:-1], n_games)
    return pos < np.repeat(n_use, n_games)


def evaluate_world(world: World, use: str = "first", with_opp: bool = True, t_star: float = 500.0,
                   alpha: float = 0.05, m_start: int = 30, nu0: float = 20.0) -> dict[str, np.ndarray]:
    p = world.params
    rec = world.records()
    A = p.n_accounts
    n_games = rec.n_games
    n_use = world.n_first.astype(np.int64) if use == "first" else n_games.astype(np.int64)
    mask = prefix_mask(rec.offsets, n_use)
    off = np.zeros(A + 1, np.int64)
    np.cumsum(n_use, out=off[1:])

    e_use = rec.e[mask].astype(np.float64)
    n_u, mu_real, _ = basic.segment_moments(e_use, off)
    truth_path = basic.running_mean(e_use, off)

    out: dict[str, np.ndarray] = {
        "n_use": n_u, "n_games": n_games.astype(np.int64), "mu_real": mu_real,
        "t_level": world.t_level, "theta0": world.theta0,
        "first_outcome": world.first_outcome(), "final_outcome": world.outcome(),
        "first_reason": world.first_reason, "n_first": world.n_first.astype(np.int64),
        "n_demoted": world.n_demoted, "n_returned": world.n_returned,
    }
    scores = rec.scores()
    n_tab = world.n_tables
    flat_rows = rec.row[mask].astype(np.int64)
    used_flat = np.zeros(n_tab * 4, bool)
    used_flat[flat_rows] = True
    acc_tab = world.acc.astype(np.int64)
    beta_by = {"raw": 0.0}
    for k, nm in enumerate([c for c in scores if c != "raw"]):
        beta_by[nm] = float(rec.betas[k])

    for name, xall in scores.items():
        x = xall[mask]
        pre = f"{name}__"
        n, mean, ss = basic.segment_moments(x, off)
        _, se, nlo, nhi = basic.sample_mean_ci(n, mean, ss)
        out[pre + "mean"], out[pre + "se"], out[pre + "nlo"], out[pre + "nhi"] = mean, se, nlo, nhi
        # 层级（无对手项）
        fit = hier.fit_hier_normal(n, mean, ss, nu0=nu0)
        hlo, hhi = fit.interval()
        out[pre + "hm"], out[pre + "hsd"], out[pre + "hlo"], out[pre + "hhi"] = fit.post_mean, fit.post_sd, hlo, hhi
        out[pre + "tau2"] = np.full(A, fit.tau2)
        # 含对手项
        if with_opp:
            y_flat = np.zeros(n_tab * 4)
            y_flat[flat_rows] = x
            y_tab = y_flat.reshape(n_tab, 4)
            mu0 = 2.5      # 四人一桌名次之和为 10，全体对局的平均顺位恰为 2.5；水平 a 的常数由先验均值 0 定住
            ofit = opp.fit_hier_opponent(acc_tab, y_tab, A, fit.sigma2, max(fit.tau2, 1e-8), mu0=mu0,
                                         row_mask=used_flat.reshape(n_tab, 4))
            lev = ofit.level
            out[pre + "om"] = lev
            out[pre + "osd"] = ofit.post_sd
            out[pre + "olo"] = lev - Z95 * ofit.post_sd
            out[pre + "ohi"] = lev + Z95 * ofit.post_sd
            out[pre + "oiter"] = np.full(A, ofit.iterations)
        # 随时有效区间
        sd_ref = float(np.sqrt(ss.sum() / max(n.sum() - (n >= 1).sum(), 1)))
        rho = cs.asymp_rho(t_star, sd_ref, alpha)
        alo, ahi, amiss = cs.asymp_cs_scan(x, off, rho, alpha, m_start, truth_path)
        out[pre + "alo"], out[pre + "ahi"], out[pre + "amiss"] = alo, ahi, amiss
        lo_b, hi_b = (1.0, 4.0) if name == "raw" else score_bounds(beta_by[name], p.luck_clip)
        elo, ehi, ewid, emiss = cs.eb_cs_scan(x, off, lo_b, hi_b, alpha, 0.5, m_start, truth_path)
        out[pre + "elo"], out[pre + "ehi"], out[pre + "ewid"], out[pre + "emiss"] = elo, ehi, ewid, emiss
        if name != "raw":
            tlo, thi = float(x.min()) - 1e-9, float(x.max()) + 1e-9
            etlo, ethi, etwid, etmiss = cs.eb_cs_scan(x, off, tlo, thi, alpha, 0.5, m_start, truth_path)
            out[pre + "etlo"], out[pre + "ethi"], out[pre + "etwid"], out[pre + "etmiss"] = etlo, ethi, etwid, etmiss
    out["pooled_resid_raw"] = np.array([float((rec.y[mask].astype(np.float64) - rec.e[mask]).mean())])
    return out


def save_detail(path, detail: dict[str, np.ndarray]) -> None:
    np.savez(path, **detail)


def load_detail(path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
