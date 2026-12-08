"""DEC-5：账号的打法特征 z（只用行为，不用结果）——特征清单、人群常数、收缩公式、两条生成路径（评价用与训练用）。

规矩（任务单“打法特征怎么定义”）
  1. 只用行为：每一项是“他自己选了什么”的频率，数的是 MS-3 座位级计数表里现成的列。不用和了率、放铳率、名次、点数、任何成绩、任何技术分。
     三类特征：
       z     进网络的打法特征（FEATS 里 use = "z"）
       proc  过程类（向听走得多快、立直时的听牌枚数）：只出现在第零步的表里，不进 z（它们更像技术与牌运的混合，不是“选择”）
       out   结果类（和了率、放铳率、荒牌流局听牌率）：只作第一步对照 (c) 里标明的对照，永远不进网络
  2. 不含被打分的那个半庄：评价路径与训练路径都从“来源半庄”的集合里去掉被打分（或训练样本所在）的半庄。
  3. 评价时只用前 N 个半庄：第 i 个半庄（位置从 0 数）的来源集合 = i < W 时取 [0, min(N, W)) 去掉 i；i ≥ W 时取 [i − W, i)，W = 200。
     任何来源半庄的位置都小于 max(N, W) 且 i ≥ W 时都在 i 之前，所以不含 N 之后的半庄；一遍推断同时服务 N = 200、500、1,000。
  4. 收缩：每一项 r = （计数 + k × 人群平均）÷（次数 + k）；k = 抽样方差 ÷ 账号之间的真实方差（每次数的抽样方差 σ²u 除以真实方差 τ²），由数据估。
     用了多少个来源半庄（m）另作输入给网络：log1p(m) ÷ log1p(200) 与“m = 0”标志。
  5. 训练时的 z 与评价时同分布：训练账号取时间上最近的 m 个其他来源半庄（m 在每个样本上按 M_PROBS 的概率随机取自 M_CHOICES，取不到就取能取到的），其余同上。
  6. 各项减去人群平均、除以人群真实标准差 τ，截尾到 ±5；全 0 = “平均打法”（m = 0 时 z = 0）。
  7. 个别账号的 z 只留在 WSL。

纯 numpy，不依赖数据文件；读数据的部分在 d5counts.py。
"""
from __future__ import annotations

import riichiskill.ms.skill  # noqa: F401  必须第一个导入

import numpy as np

W_EVAL = 200                              # 评价路径的来源半庄上限
M_CHOICES = (0, 20, 50, 100, 200)         # 训练路径每个样本随机取的来源半庄数
M_PROBS = (0.10, 0.10, 0.10, 0.20, 0.50)  # 取各个值的概率（总控 2026-12-05 14:06：原为各 1/5；评价时 N ≥ 200 的账号全部是 m = 200，所以 m = 200 取 50%；m = 0 留 10%，保证“平均打法”（z = 0、m = 0）是训练过的输入）
CLIP = 5.0
INFO_SCALE = float(np.log1p(200.0))


def draw_m(rng: np.random.Generator, n: int) -> np.ndarray:
    """n 个样本各自要取的来源半庄数 m：按 M_PROBS 的概率取自 M_CHOICES（训练、监控验证、训练前核对共用这一个函数）。"""
    return np.asarray(M_CHOICES, np.int64)[rng.choice(len(M_CHOICES), size=int(n), p=np.asarray(M_PROBS, np.float64))]

# ---------------------------------------------------------------------------------------------------------------
# 计数项：由座位级计数表的列（MS-3 的定义见 riichiskill/decision/schema.py、riichiskill/ms/decision/schema.py）求和而来
# ---------------------------------------------------------------------------------------------------------------
_SINGLE = ["n_kyoku", "fuuro_kyoku", "call_n", "call_chi", "call_first_turn_sum", "callcp_n", "callcp_adv", "callcp_back", "call_vsr", "vsr_kyoku",
           "ankan_n", "kakan_n", "riichi_decl", "rdec_n", "rdec_do", "rdec_c0_n", "rdec_c0_do", "rdec_c1_n", "rdec_c1_do", "rch_turn_sum", "rch_chase",
           "rch_wait_sum", "rch_wait_n", "rch_furiten", "sh6_n", "sh6_sum", "sh9_n", "sh9_sum", "sh12_n", "sh12_sum", "t0_n", "t0_sum",
           "agari", "houju", "ry_n", "ry_tenpai"]
TERMS: dict[str, tuple[str, ...]] = {c: (c,) for c in _SINGLE}
TERMS["call_far"] = ("call_sh2", "call_sh3p")


def _dg(ctx: int, sts: str, bs, f: str) -> tuple[str, ...]:
    return tuple(f"dg_c{ctx}_{st}_s{b}_{f}" for st in sts for b in bs)


# 决策格（MS-3 定义）：ctx 0 = 无他家立直，1 = 有他家立直；st m = 门清，o = 有副露；b = 打牌前 14 枚向听数的桶 0（sh14 = 0）、1、2（≥ 2）
for _f in ("n", "ns", "nse", "keep"):
    TERMS[f"dg1_{_f}"] = _dg(1, "mo", (0, 1, 2), _f)
for _b in (0, 1):
    TERMS[f"dg1_s{_b}_n"] = _dg(1, "mo", (_b,), "n")
    TERMS[f"dg1_s{_b}_ns"] = _dg(1, "mo", (_b,), "ns")
TERMS["dg1_s2m_n"] = _dg(1, "m", (2,), "n")
TERMS["dg1_s2m_ns"] = _dg(1, "m", (2,), "ns")
TERMS["dg0_m_n"] = _dg(0, "m", (0, 1, 2), "n")
TERMS["dg0_m_keep"] = _dg(0, "m", (0, 1, 2), "keep")
TERMS["dg0_o_n"] = _dg(0, "o", (0, 1, 2), "n")
TERMS["dg0_o_keep"] = _dg(0, "o", (0, 1, 2), "keep")
TERMS["dg0_s0_n"] = _dg(0, "mo", (0,), "n")
TERMS["dg0_s0_keep"] = _dg(0, "mo", (0,), "keep")

# ---------------------------------------------------------------------------------------------------------------
# 特征清单：(键, 名称, 分子项, 分母项, 用途)；比率 = 分子 ÷ 分母，分子分母都是上面的计数项（每个半庄一个数）
# ---------------------------------------------------------------------------------------------------------------
FEATS: list[tuple[str, str, str, str, str]] = [
    # 副露
    ("fuuro_rate", "副露率（有副露的局 ÷ 局）", "fuuro_kyoku", "n_kyoku", "z"),
    ("call_per_kyoku", "每局副露次数", "call_n", "n_kyoku", "z"),
    ("chi_share", "吃占副露的比例", "call_chi", "call_n", "z"),
    ("first_call_turn", "第一次副露的平均巡目", "call_first_turn_sum", "fuuro_kyoku", "z"),
    ("call_adv", "吃碰使向听前进的比例", "callcp_adv", "callcp_n", "z"),
    ("call_back", "吃碰使向听后退的比例", "callcp_back", "callcp_n", "z"),
    ("call_far", "两向听以上就副露的比例", "call_far", "call_n", "z"),
    ("call_vs_riichi", "他家立直的局里副露的次数（每个有他家立直的局）", "call_vsr", "vsr_kyoku", "z"),
    # 杠
    ("ankan_rate", "每局暗杠次数", "ankan_n", "n_kyoku", "z"),
    ("kakan_rate", "每局加杠次数", "kakan_n", "n_kyoku", "z"),
    # 立直
    ("riichi_rate", "立直率（宣言立直 ÷ 局）", "riichi_decl", "n_kyoku", "z"),
    ("riichi_able", "立直机会里立直的比例", "rdec_do", "rdec_n", "z"),
    ("riichi_able_first", "先制立直机会（无人立直时）里立直的比例", "rdec_c0_do", "rdec_c0_n", "z"),
    ("riichi_able_chase", "追立直机会（已有他家立直时）里立直的比例", "rdec_c1_do", "rdec_c1_n", "z"),
    ("riichi_turn", "立直的平均巡目", "rch_turn_sum", "riichi_decl", "z"),
    ("riichi_chase_share", "立直里追立直的比例", "rch_chase", "riichi_decl", "z"),
    ("riichi_furiten", "立直时已振听的比例", "rch_furiten", "riichi_decl", "z"),
    # 防守与进攻的取舍（决策格）
    ("ns_riichi", "他家立直下打非现物的比例", "dg1_ns", "dg1_n", "z"),
    ("ns_riichi_s0", "他家立直下、打一张就能听牌（14 枚向听 0）时打非现物的比例", "dg1_s0_ns", "dg1_s0_n", "z"),
    ("ns_riichi_s1", "他家立直下、14 枚向听 1 时打非现物的比例", "dg1_s1_ns", "dg1_s1_n", "z"),
    ("ns_riichi_s2m", "他家立直下、门清 14 枚向听 2 以上时打非现物的比例", "dg1_s2m_ns", "dg1_s2m_n", "z"),
    ("nse_riichi", "他家立直下打非扩展安全牌的比例", "dg1_nse", "dg1_n", "z"),
    ("keep_riichi", "他家立直下不退向听的比例", "dg1_keep", "dg1_n", "z"),
    ("keep_nr_menzen", "无人立直、门清时不退向听的比例", "dg0_m_keep", "dg0_m_n", "z"),
    ("keep_nr_open", "无人立直、有副露时不退向听的比例", "dg0_o_keep", "dg0_o_n", "z"),
    ("keep_nr_s0", "无人立直、14 枚向听 0（打一张就能听牌）时保持听牌的比例", "dg0_s0_keep", "dg0_s0_n", "z"),
    # 过程类（不进 z，只在第零步的表里）
    ("sh6_mean", "第 6 巡的平均向听数", "sh6_sum", "sh6_n", "proc"),
    ("sh9_mean", "第 9 巡的平均向听数", "sh9_sum", "sh9_n", "proc"),
    ("sh12_mean", "第 12 巡的平均向听数", "sh12_sum", "sh12_n", "proc"),
    ("tenpai_turn", "第一次听牌的平均巡目", "t0_sum", "t0_n", "proc"),
    ("riichi_wait", "立直时的平均听牌枚数（全视野口径）", "rch_wait_sum", "rch_wait_n", "proc"),
    # 结果类（只作第一步对照 (c)，不进网络）
    ("agari_rate", "和了率（和了 ÷ 局）", "agari", "n_kyoku", "out"),
    ("houju_rate", "放铳率（放铳局 ÷ 局）", "houju", "n_kyoku", "out"),
    ("ry_tenpai_rate", "荒牌流局时听牌的比例", "ry_tenpai", "ry_n", "out"),
]
FKEY = [f[0] for f in FEATS]
FLABEL = {f[0]: f[1] for f in FEATS}
FIDX = {k: i for i, k in enumerate(FKEY)}
USE = np.array([f[4] for f in FEATS])
IDX_Z = np.flatnonzero(USE == "z")
IDX_PROC = np.flatnonzero(USE == "proc")
IDX_OUT = np.flatnonzero(USE == "out")
F_ALL = len(FEATS)
F_Z = len(IDX_Z)
assert np.array_equal(IDX_Z, np.arange(F_Z)), "z 类特征必须排在最前面"
for _k, _n, _num, _den, _u in FEATS:
    assert _num in TERMS and _den in TERMS, (_k, _num, _den)
    assert _u in ("z", "proc", "out")
_FORBIDDEN = ("agari", "houju", "dealin", "rank", "pts", "tech", "score", "tsumoed")
for _k, _n, _num, _den, _u in FEATS:
    if _u == "z":
        for _t in (_num, _den):
            for _s in TERMS[_t]:
                assert not any(b in _s for b in _FORBIDDEN), f"z 类特征 {_k} 用了结果类的列 {_s}"


def source_columns(uses=("z", "proc", "out")) -> list[str]:
    """座位级计数表里需要读的原始列（去重，保持定义次序）。"""
    out: list[str] = []
    for k, _, num, den, u in FEATS:
        if u in uses:
            for t in (num, den):
                for s in TERMS[t]:
                    if s not in out:
                        out.append(s)
    return out


def build_terms(cols: dict[str, np.ndarray], uses=("z", "proc", "out")) -> dict[str, np.ndarray]:
    """原始列（每行一个半庄座位）→ 计数项（int32）。"""
    out: dict[str, np.ndarray] = {}
    for k, _, num, den, u in FEATS:
        if u not in uses:
            continue
        for t in (num, den):
            if t not in out:
                out[t] = sum(cols[s].astype(np.int32) for s in TERMS[t])
    return out


def feature_counts(terms: dict[str, np.ndarray], uses=("z", "proc", "out")) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计数项 → (分子 (n, F), 分母 (n, F), 特征下标)；F 只含 uses 里的用途，列次序同 FEATS。分子分母存 int16。"""
    sel = np.array([i for i, f in enumerate(FEATS) if f[4] in uses], np.int64)
    n = len(next(iter(terms.values())))
    NUM = np.zeros((n, len(sel)), np.int16)
    DEN = np.zeros((n, len(sel)), np.int16)
    for j, i in enumerate(sel):
        _, _, num, den, _ = FEATS[i]
        a, b = terms[num], terms[den]
        if a.max(initial=0) > 32000 or b.max(initial=0) > 32000 or a.min(initial=0) < 0 or b.min(initial=0) < 0:
            raise ValueError(f"特征 {FEATS[i][0]} 的每半庄计数超出 int16")
        NUM[:, j] = a
        DEN[:, j] = b
    return NUM, DEN, sel


# ---------------------------------------------------------------------------------------------------------------
# 人群常数：平均 μ、真实标准差 τ、收缩的 k
# ---------------------------------------------------------------------------------------------------------------
class Consts:
    """每项特征的人群常数。mu = 账号之间的平均（每个账号一个比率，账号等权）；tau = 账号之间的真实标准差（扣掉抽样噪声）；
    sigma2u = 每个分母单位的抽样方差（按半庄做整群的比率估计量方差，乘分母）；k = sigma2u ÷ tau²。"""

    FIELDS = ("mu", "tau", "k", "sigma2u", "var_between", "mean_noise", "n_acc", "mean_den_acc")

    def __init__(self, **kw):
        for f in self.FIELDS:
            setattr(self, f, np.asarray(kw[f], np.float64))
        self.meta = dict(kw.get("meta", {}))

    def save(self, path) -> None:
        np.savez(path, **{f: getattr(self, f) for f in self.FIELDS}, meta=np.array(repr(self.meta)))

    @classmethod
    def load(cls, path) -> "Consts":
        z = np.load(path, allow_pickle=True)
        d = {f: z[f] for f in cls.FIELDS}
        d["meta"] = eval(str(z["meta"]), {"__builtins__": {}}, {}) if "meta" in z.files else {}
        return cls(**d)

    def take(self, idx) -> "Consts":
        d = {f: getattr(self, f)[idx] for f in self.FIELDS}
        d["meta"] = self.meta
        return Consts(**d)


def _account_bounds(acc: np.ndarray) -> np.ndarray:
    """行按账号连续排好时每个账号第一行的下标（含末尾哨兵）。"""
    if len(acc) == 0:
        return np.zeros(1, np.int64)
    st = np.r_[0, np.flatnonzero(acc[1:] != acc[:-1]) + 1]
    return np.r_[st, len(acc)].astype(np.int64)


def estimate_consts(acc: np.ndarray, NUM: np.ndarray, DEN: np.ndarray, mask: np.ndarray | None = None, g_min: int = 40, b_min: float = 10.0, chunk: int = 6) -> Consts:
    """人群常数。acc（行按账号连续排好，行内次序无关）、NUM、DEN：每行一个半庄座位；mask：只用这些行（默认全部）。
    只取行数 ≥ g_min、分母合计 ≥ b_min 的账号（每项特征各自筛）。
      r_i = A_i ÷ B_i；V_i = [Σ_g (a_ig − r_i b_ig)²] ÷ B_i² × G_i ÷ (G_i − 1)（按半庄整群的比率估计量方差）；
      σ²u = 账号平均的 V_i × B_i；τ² = Var_i(r_i) − 平均 V_i（下限 1e-12）；k = σ²u ÷ τ²；μ = 平均 r_i。
    按 chunk 项一批做，省内存：不复制整张被选中的 NUM、DEN，每批只取这几列再按 mask 选行（数值与一次做完的完全相同）。"""
    if mask is not None:
        mask = np.asarray(mask, bool)
        acc = acc[mask]
    bnd = _account_bounds(acc)
    st = bnd[:-1]
    G = np.diff(bnd).astype(np.float64)
    rep = np.repeat(np.arange(len(st)), np.diff(bnd))
    F = NUM.shape[1]
    out = {f: np.full(F, np.nan) for f in ("mu", "tau", "k", "sigma2u", "var_between", "mean_noise", "n_acc", "mean_den_acc")}
    corr = (G / np.maximum(G - 1.0, 1.0))[:, None]
    for c0 in range(0, F, chunk):
        cols = np.arange(c0, min(c0 + chunk, F))
        nu = (NUM[:, cols] if mask is None else NUM[:, cols][mask]).astype(np.float64)
        de = (DEN[:, cols] if mask is None else DEN[:, cols][mask]).astype(np.float64)
        A = np.add.reduceat(nu, st, axis=0) if len(st) else np.zeros((0, len(cols)))
        B = np.add.reduceat(de, st, axis=0) if len(st) else np.zeros((0, len(cols)))
        with np.errstate(divide="ignore", invalid="ignore"):
            r = A / B
        tmp = np.nan_to_num(r)[rep]
        tmp *= de
        nu -= tmp
        del tmp
        nu *= nu
        S2 = np.add.reduceat(nu, st, axis=0) if len(st) else np.zeros((0, len(cols)))
        del nu, de
        with np.errstate(divide="ignore", invalid="ignore"):
            V = S2 / (B * B) * corr
        ok = (G[:, None] >= g_min) & (B >= b_min) & np.isfinite(r) & np.isfinite(V)
        for jj, j in enumerate(cols):
            o = ok[:, jj]
            n = int(o.sum())
            out["n_acc"][j] = n
            if n < 30:
                continue
            rj, Vj, Bj = r[o, jj], V[o, jj], B[o, jj]
            vb = float(rj.var(ddof=1))
            mn = float(Vj.mean())
            tau2 = max(vb - mn, 1e-12)
            s2u = float((Vj * Bj).mean())
            out["mu"][j] = float(rj.mean())
            out["var_between"][j] = vb
            out["mean_noise"][j] = mn
            out["tau"][j] = np.sqrt(tau2)
            out["sigma2u"][j] = s2u
            out["k"][j] = s2u / tau2
            out["mean_den_acc"][j] = float(Bj.mean())
    return Consts(**out, meta=dict(g_min=g_min, b_min=b_min))


# ---------------------------------------------------------------------------------------------------------------
# 收缩与标准化（评价路径与训练路径共用的内核）
# ---------------------------------------------------------------------------------------------------------------
def shrink_rate(num: np.ndarray, den: np.ndarray, c: Consts) -> np.ndarray:
    """收缩后的比率 = （计数 + k × 人群平均）÷（次数 + k）。num、den：(n, F) 或 (F,)。"""
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    return (num + c.k * c.mu) / (den + c.k)


def z_from_sums(num: np.ndarray, den: np.ndarray, c: Consts, clip: float = CLIP) -> np.ndarray:
    """窗口合计 → z：（收缩后的比率 − 人群平均）÷ 人群真实标准差，截尾 ±clip。次数为 0 的项恰好为 0（= 平均打法）。
    恒等式 z = (num − μ·den) ÷ ((den + k)·τ)，不必先算比率。"""
    num = np.asarray(num, np.float64)
    den = np.asarray(den, np.float64)
    z = (num - c.mu * den) / ((den + c.k) * c.tau)
    return np.clip(z, -clip, clip)


def info_features(m_used: np.ndarray) -> np.ndarray:
    """用了多少个来源半庄 → 网络的两个输入：log1p(m) ÷ log1p(200)，以及 m = 0 的标志。"""
    m = np.asarray(m_used, np.float64)
    return np.column_stack([np.log1p(m) / INFO_SCALE, (m <= 0).astype(np.float64)])


# ---------------------------------------------------------------------------------------------------------------
# 窗口：来源半庄的集合（位置都是账号内的位置，从 0 数）
# ---------------------------------------------------------------------------------------------------------------
def eval_windows(i: np.ndarray, G: np.ndarray, N: int, W: int = W_EVAL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """评价路径：被打分的第 i 个半庄（0 起数）的来源集合 = [lo, hi) 去掉 skip（skip = −1 表示不去掉）。
    i < W：[0, min(N, W, G))，去掉 i（i 落在窗内时）；i ≥ W：[i − W, i)。"""
    i = np.asarray(i, np.int64)
    G = np.asarray(G, np.int64)
    first = np.minimum(np.minimum(N, W), G)
    lo = np.where(i < W, 0, i - W)
    hi = np.where(i < W, first, i)
    skip = np.where((i < W) & (i < first), i, -1)
    return lo, hi, skip


def nearest_windows(j: np.ndarray, n: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """训练路径：账号的来源半庄表里第 j 个（共 n 个）；取时间上最近的 min(m, n − 1) 个其他半庄（距离相同取较早的）。
    返回 [lo, hi) 与 skip = j：来源集合 = [lo, hi) 去掉 j，个数恰为 min(m, n − 1)。"""
    j = np.asarray(j, np.int64)
    n = np.asarray(n, np.int64)
    m = np.asarray(m, np.int64)
    mm = np.minimum(m, np.maximum(n - 1, 0))
    b0 = (mm + 1) // 2
    before = np.minimum(j, b0)
    after = np.minimum(n - 1 - j, mm - before)
    rem = mm - before - after
    eb = np.minimum(j - before, rem)
    before = before + eb
    rem = rem - eb
    after = after + np.minimum(n - 1 - j - after, rem)
    return j - before, j + after + 1, j.copy()


def window_sums(P: np.ndarray, start: np.ndarray, lo: np.ndarray, hi: np.ndarray, skip: np.ndarray, X: np.ndarray) -> np.ndarray:
    """用账号内累计和做窗口合计。P：全体行的累计和 (n_rows + 1, C)（P[r] = 前 r 行之和，行按账号连续）；start：每个窗口所属账号的第一行的行号；
    lo、hi、skip：账号内的位置；X：原始行 (n_rows, C)，去掉 skip 行时用。返回 (len(lo), C) float64。"""
    s = P[start + hi] - P[start + lo]
    k = skip >= 0
    if k.any():
        s[k] = s[k] - X[start[k] + skip[k]]
    return s


def window_sums_cum(P: np.ndarray, start: np.ndarray, lo: np.ndarray, hi: np.ndarray, skip: np.ndarray) -> np.ndarray:
    """window_sums 的省内存版：被去掉的那一行直接用累计和的相邻两行之差（P[r + 1] − P[r]），不需要原始行。返回 (len(lo), C) float64。"""
    s = (P[start + hi].astype(np.int64) - P[start + lo].astype(np.int64)).astype(np.float64)
    k = skip >= 0
    if k.any():
        r = start[k] + skip[k]
        s[k] -= (P[r + 1].astype(np.int64) - P[r].astype(np.int64)).astype(np.float64)
    return s


def z_window(Pn: np.ndarray, Pd: np.ndarray, start: np.ndarray, lo: np.ndarray, hi: np.ndarray, skip: np.ndarray, c: Consts, clip: float = CLIP) -> tuple[np.ndarray, np.ndarray]:
    """评价路径与训练路径共用的内核：窗口 [lo, hi) 去掉 skip 之后的分子、分母合计 → z；同时返回用了多少个来源半庄 m。
    Pn、Pd：分子、分母的累计和（行按账号连续、前面补一行 0）；start：账号第一行的行号；lo、hi、skip：账号内的位置（skip < 0 = 不去掉）。"""
    lo = np.asarray(lo, np.int64)
    hi = np.asarray(hi, np.int64)
    skip = np.asarray(skip, np.int64)
    num = window_sums_cum(Pn, start, lo, hi, skip)
    den = window_sums_cum(Pd, start, lo, hi, skip)
    m = (hi - lo) - ((skip >= lo) & (skip < hi)).astype(np.int64)
    return z_from_sums(num, den, c, clip), m


def window_sums_brute(X: np.ndarray, start: int, lo: int, hi: int, skip: int) -> np.ndarray:
    """核对用的逐行直加（慢）。"""
    out = np.zeros(X.shape[1], np.float64)
    for p in range(lo, hi):
        if p != skip:
            out += X[start + p]
    return out


def cumsum0(X: np.ndarray) -> np.ndarray:
    """行方向累计和，前面补一行 0；int64 精确。"""
    P = np.zeros((X.shape[0] + 1, X.shape[1]), np.int64)
    np.cumsum(X, axis=0, dtype=np.int64, out=P[1:])
    return P
