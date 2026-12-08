"""IND-4 第一步：合成分 S（技术分 + 打法特征）与 S₀（只用打法特征）。

S̄ = b_T (t̄ − 组偏移) + Σ_j β_j z_j：窗口内平均技术分与 26 项 DEC-5 打法特征（z = (分子 − μ·分母) ÷ ((分母 + k) τ)，截尾 ±5，只用窗口内的半庄）的线性组合。
系数 (b_T, β) 用向前看的办法估：账号前 n_w 个半庄的特征 → 其后每个半庄的修正后得分的平均（权重 = 其后半庄数），加权岭回归（惩罚强度在训练账号内按账号分 5 折选；技术分几乎不惩罚），
与 DEC-5 第一步的做法一致（evalfw 的 fit_std / choose_lambda / ridge_path 原样用，只是不再对标准化后的特征截尾，好让 S̄ 是 z 的线性函数）。
交叉：按 IND-3 的账号折（fold）；折 fk 的系数只用折 fk 的账号估；折 f 的账号评价时用 fk = 1 − f 的系数与人群数，所以这个账号自己的数不进它用的任何系数和人群数。

两半平均：窗口按打牌日单双（Rec.hd）或序号单双（Rec.hp）分成 A、B 两半，每半的 z 用收缩常数 k/2（两半分母相等时两半的 z 的平均恰好等于整窗口用 k 的 z），
S̄_半 = b_T (t̄_半 − 组偏移) + β·z_半，窗口的合成分 S̄ = (S̄_A + S̄_B)/2。这样 V_S、C_LS、噪声方差、噪声协方差都能由两半直接量出（见 p_pop.py）。
全部是 numpy；个别账号的数只在内存里。
"""
from __future__ import annotations

import numpy as np

from . import p_data as PD
from . import p_paths as P4
from . import w_paths as WP
from .w_rec import Rec

import riichiskill.ms.skill  # noqa: F401,E402
from riichiskill.ms.skill import evalfw as EV  # noqa: E402

CLIP = 5.0
PEN_TECH = 0.01                 # 技术分一列几乎不惩罚（与 DEC-5 的 PEN_REC 相同）


def zfun(num: np.ndarray, den: np.ndarray, c, kfac: float = 1.0, clip: float = CLIP) -> np.ndarray:
    """窗口合计 → z = (分子 − μ·分母) ÷ ((分母 + kfac·k)·τ)，截尾 ±clip。kfac = 1：整窗口（DEC-5 的定义）；kfac = 0.5：一半窗口（两半平均时用）。"""
    z = (num - c.mu * den) / ((den + kfac * c.k) * c.tau)
    return np.clip(z, -clip, clip)


class PRec(Rec):
    """IND-3 的账号半庄记录 + DEC-5 的打法计数（NUM、DEN：每个半庄 26 项 z 类特征的分子、分母，行与 Rec 的行对齐）。"""

    def __init__(self, room: str, with_tech: bool = True, drop_nan: bool = True, tech_source: str | None = None):
        super().__init__(room, drop_nan=drop_nan, with_tech=with_tech)
        import polars as pl
        L = pl.read_parquet(WP.RUN1 / f"{room}_games.parquet", columns=["L"])["L"].to_numpy().astype(np.float64)
        keep = ~np.isnan(L) if drop_nan else np.ones(len(L), bool)
        self.src = None if keep.all() else np.flatnonzero(keep)
        if (len(L) if self.src is None else len(self.src)) != self.n_row:
            raise RuntimeError("打法计数表的行数与账号半庄记录对不上")
        NUM, DEN = PD.load_aligned(room, mmap=False)
        self.NUM, self.DEN = NUM, DEN
        self.consts = PD.load_consts(room)
        self.n_feat = NUM.shape[1]
        # 账号里有没修正项的半庄（Rec 去掉了这些行，位置与 IND-1 对不上；检验 5 与向前看的行集不用这些账号）
        bad_rows = np.isnan(L)
        self.bad_acc = np.zeros(self.n_acc, bool)
        if bad_rows.any():
            df_acc = pl.read_parquet(WP.RUN1 / f"{room}_games.parquet", columns=["acc"])["acc"].to_numpy().astype(np.int64)
            bad_ids = np.unique(df_acc[bad_rows])
            self.bad_acc = np.isin(self.acc_id, bad_ids)
        self.tech_source = "orig"
        if with_tech and (tech_source == "ext" or (tech_source is None and P4.tech_ext_active(room))):
            al = np.load(P4.run_dir("ext") / f"{room}_tech_ext.npy")
            ag = np.load(P4.run_dir("ext") / f"{room}_grp_ext.npy")
            if len(al) != len(L):
                raise RuntimeError("扩展技术分的行数与 IND-1 逐半庄表对不上")
            tk = al if self.src is None else al[self.src]
            gk = ag if self.src is None else ag[self.src]
            self._set_tech(tk.astype(np.float64), gk.astype(np.int64))
            self.tech_source = "ext"
        self.cnt_tech = (self.tn[self.start + self.G] - self.tn[self.start]).astype(np.int64) if self.has_tech else np.zeros(self.n_acc, np.int64)

    def _set_tech(self, tech: np.ndarray, grp: np.ndarray) -> None:
        """用给定的逐行技术分（nan = 没有）与评分网络组重建技术分的累计和（与 Rec.__init__ 里同一套算法）。"""
        from .w_rec import _c0
        ht = ~np.isnan(tech)
        d0, p0 = self.hd == 0, self.hp == 0
        self.has_tech = bool(ht.any())
        tm = float(np.nanmean(tech)) if ht.any() else 0.0
        self.t_mean = tm
        t = np.where(ht, tech, 0.0)
        t0 = np.where(ht, tech - tm, 0.0)
        self.ts = _c0(t)
        self.ts0 = _c0(t0)
        self.ts2 = _c0(t0 ** 2)
        self.tn = np.r_[0, np.cumsum(ht)].astype(np.int64)
        self.tsE = _c0(np.where(p0, t, 0.0))
        self.tnE = np.r_[0, np.cumsum(ht & p0)].astype(np.int64)
        self.tsA = _c0(np.where(d0, t, 0.0))
        self.tnA = np.r_[0, np.cumsum(ht & d0)].astype(np.int64)
        ga = np.full(self.n_acc, -1, np.int64)
        ga[self.aidx[ht]] = grp[ht]
        self.grp_acc = ga
        self.tech_row = tech

    # ------------------------------------------------------------------------------------------------
    def window_rows(self, ids: np.ndarray, b: int, e: int) -> np.ndarray:
        return (self.start[ids] + b)[:, None] + np.arange(e - b)[None, :]

    def style_sums(self, ids: np.ndarray, b: int, e: int, split: str = "day") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """账号 ids 的第 [b, e) 个半庄的打法计数合计：(分子合计, 分母合计, 分子 A 半, 分母 A 半)，float64 (len(ids), 26)；A 半 = 打牌日偶数（split = 'day'）或序号偶数（'par'）。B 半 = 合计 − A 半。"""
        F = self.n_feat
        n = len(ids)
        w = e - b
        out = [np.zeros((n, F)) for _ in range(4)]
        hh = self.hd if split == "day" else self.hp
        step = max(1, int(1_000_000 // max(w, 1)))
        for s0 in range(0, n, step):
            ii = ids[s0:s0 + step]
            rows = self.window_rows(ii, b, e)
            sr = rows if self.src is None else self.src[rows]
            nu = self.NUM[sr]
            de = self.DEN[sr]
            mA = (hh[rows] == 0)[:, :, None]
            sl = slice(s0, s0 + len(ii))
            out[0][sl] = nu.sum(1, dtype=np.int64)
            out[1][sl] = de.sum(1, dtype=np.int64)
            out[2][sl] = (nu * mA).sum(1, dtype=np.int64)
            out[3][sl] = (de * mA).sum(1, dtype=np.int64)
            del nu, de, rows, sr
        return tuple(out)

    def style_sums_range(self, ids: np.ndarray, b, e) -> tuple[np.ndarray, np.ndarray]:
        """b、e 可以是与 ids 等长的数组：每个账号一个窗口的打法计数合计（分子、分母），用于窗口长短不一的情形（评价外部记录之外的向前看行）。"""
        F = self.n_feat
        n = len(ids)
        num, den = np.zeros((n, F)), np.zeros((n, F))
        for i in range(n):
            a = self.start[ids[i]] + int(b[i])
            z = self.start[ids[i]] + int(e[i])
            sr = np.arange(a, z) if self.src is None else self.src[a:z]
            num[i] = self.NUM[sr].sum(0, dtype=np.int64)
            den[i] = self.DEN[sr].sum(0, dtype=np.int64)
        return num, den

    # ------------------------------------------------------------------------------------------------
    def zfull(self, ids, b, e) -> np.ndarray:
        """DEC-5 的定义：整窗口的 z（收缩常数 k）。"""
        nu, de, _, _ = self.style_sums(ids, b, e)
        return zfun(nu, de, self.consts, 1.0)

    def later_mean(self, ids: np.ndarray, N: int, kind: str = "c") -> tuple[np.ndarray, np.ndarray]:
        """其后（第 N 个半庄起到记录末）每个半庄修正后得分的平均与个数。"""
        a = self.start[ids] + N
        z = self.start[ids] + self.G[ids]
        nf = (z - a).astype(np.float64)
        return (self.cs[z] - self.cs[a]) / np.maximum(nf, 1), nf


# ---------------------------------------------------------------------------------------------------------------
# 岭回归（线性，不对标准化后的特征截尾）
# ---------------------------------------------------------------------------------------------------------------
def fit_beta(F: np.ndarray, y: np.ndarray, w: np.ndarray, pen: np.ndarray, seed: int = 0, inner: int = 5, groups: np.ndarray | None = None) -> dict:
    """加权岭回归：y ~ F。返回 dict(coef = 原始单位的系数, mu = 训练特征均值, lam = λ ÷ 训练行数)。惩罚强度在训练行内分 inner 折选（evalfw.choose_lambda）；
    groups 给定时（同一个账号出现在几行里）按 groups 分折（同一账号的行在同一折）。"""
    n = len(y)
    mu, sd = EV.fit_std(F)
    Z = np.where(np.isnan(F), mu, F)
    Z = (Z - mu) / sd
    wtr = np.asarray(w, np.float64) / np.mean(w)
    rng = np.random.default_rng(seed)
    if groups is None:
        inner_fold = rng.permutation(n) % inner
    else:
        ug, inv = np.unique(groups, return_inverse=True)
        inner_fold = (rng.permutation(len(ug)) % inner)[inv]
    lam = EV.choose_lambda(Z, y, wtr, pen, inner_fold, EV.LAM_GRID * n)
    beta_s, _ = EV.ridge_path(Z, y, wtr, pen, np.array([lam]))
    coef = beta_s[0] / sd
    return dict(coef=coef, mu=mu, lam=float(lam / n), n=int(n))


def apply_beta(F: np.ndarray, fit: dict) -> np.ndarray:
    """线性预测（不带截距，特征减训练均值）。"""
    return (F - fit["mu"]) @ fit["coef"]


def wcenter(x: np.ndarray, w: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """组内按权重去均值（DEC-5 的 wcenter）。"""
    x = np.array(x, np.float64)
    for k in np.unique(grp):
        m = grp == k
        wn = w[m] / w[m].sum()
        x[m] = x[m] - (wn[:, None] * x[m]).sum(0) if x.ndim == 2 else x[m] - (wn * x[m]).sum()
    return x


def window_feats(rec: PRec, ids: np.ndarray, b: int, e: int, split: str = "day", tech: bool = True) -> dict:
    """窗口 [b, e) 上每个账号的输入：得分平均（整段 x、两半 xA/xB 与各半个数）、打法 z（zA/zB：每半用 k/2；z = 两半平均；zF = 整窗口 k）、技术分（t 整段，tA/tB 两半，个数）。
    split = 'day'：A = 打牌日偶数；'par'：A = 序号偶数。"""
    c = rec.consts
    nu, de, nuA, deA = rec.style_sums(ids, b, e, split)
    zA = zfun(nuA, deA, c, 0.5)
    zB = zfun(nu - nuA, de - deA, c, 0.5)
    sg = rec.seg(ids, b, e)
    if split == "day":
        nA, nB, xA, xB = sg["nA"], sg["nB"], sg["xA"], sg["xB"]
    else:
        nA, nB, xA, xB = sg["nE"], sg["nO"], sg["xE"], sg["xO"]
    out = dict(n=e - b, ids=ids, x=sg["x"], s2=sg["s2"], nA=nA, nB=nB, xA=xA, xB=xB, zA=zA, zB=zB, z=0.5 * (zA + zB), zF=zfun(nu, de, c, 1.0))
    if tech:
        tg = rec.tseg(ids, b, e)
        if split == "day":
            ntA, ntB, tA, tB = tg["ntA"], tg["ntB"], tg["tA"], tg["tB"]
        else:
            ntA, ntB, tA, tB = tg["ntE"], tg["ntO"], tg["tE"], tg["tO"]
        out.update(t=tg["t"], t2=tg["t2"], nt=tg["nt"], tA=tA, tB=tB, ntA=ntA, ntB=ntB)
    return out


# ---------------------------------------------------------------------------------------------------------------
# 技术分的组偏移、回归设计、系数集
# ---------------------------------------------------------------------------------------------------------------
def group_offsets(rec: PRec) -> dict:
    """评分网络组（0/1）的逐半庄技术分平均（全部有技术分的半庄；每个房间一个数）。"""
    ht = ~np.isnan(rec.tech_row)
    g = rec.grp_acc[rec.aidx]
    return {k: float(rec.tech_row[ht & (g == k)].mean()) for k in (0, 1) if (ht & (g == k)).any()}


def tech_offset(rec: PRec, ids: np.ndarray, gm: dict) -> np.ndarray:
    g = rec.grp_acc[ids]
    off = np.full(len(ids), np.nan)
    for k, v in gm.items():
        off[g == int(k)] = v
    return off


def design_feats(wf: dict, rec: PRec, variant: str, gm: dict):
    """窗口输入 wf（window_feats）→ (F 两半平均的特征矩阵, FA, FB 各半的特征矩阵, ok 两半都有数)。S：列 = [技术分 − 组偏移, z_1..z_26]；S0：列 = z。"""
    ok = (wf["nA"] >= 1) & (wf["nB"] >= 1)
    if variant == "S":
        off = tech_offset(rec, wf["ids"], gm)
        ok = ok & (wf["ntA"] >= 1) & (wf["ntB"] >= 1) & np.isfinite(off)
        FA = np.column_stack([wf["tA"] - off, wf["zA"]])
        FB = np.column_stack([wf["tB"] - off, wf["zB"]])
    else:
        FA, FB = wf["zA"], wf["zB"]
    return 0.5 * (FA + FB), FA, FB, ok


def pen_vec(variant: str, d: int) -> np.ndarray:
    return np.r_[PEN_TECH, np.ones(d - 1)] if variant == "S" else np.ones(d)


def training_rows(rec: PRec, N: int, variant: str, gm: dict, fold: int | None = None, split: str = "day"):
    """前 N 个半庄的向前看回归行：账号打满 N+1 个半庄（S 另要前 N 个都有技术分）；返回 dict(ids, F, y, w)。fold 给定时只取该折账号。"""
    ok = rec.G >= N + 1
    if variant == "S":
        ok &= rec.cnt_tech >= N
    if fold is not None:
        ok &= rec.fold == fold
    ids = np.flatnonzero(ok)
    if len(ids) == 0:
        return dict(ids=ids, F=np.zeros((0, 27 if variant == "S" else 26)), y=np.zeros(0), w=np.zeros(0))
    wf = window_feats(rec, ids, 0, N, split, tech=(variant == "S"))
    F, _, _, good = design_feats(wf, rec, variant, gm)
    y, nf = rec.later_mean(ids, N)
    return dict(ids=ids[good], F=F[good], y=y[good], w=nf[good])


class CoefSet:
    """一个房间一个变体的系数集：coef[fk][键]，fk ∈ {'all', '0', '1'}（用哪一折的账号估），键 = 窗口长度（逐档）或 'global'。mode = 'global' | 'bin' 决定取哪一种。"""

    def __init__(self, d: dict):
        self.d = d
        self.mode = d["mode"]
        self.bins = [int(b) for b in d["bins"]]
        self.variant = d["variant"]

    def key_for(self, nw: float) -> str:
        if self.mode == "global":
            return "global"
        lb = np.log(np.asarray(self.bins, float))
        return str(self.bins[int(np.argmin(np.abs(lb - np.log(max(float(nw), 1.0)))))])

    def get(self, fk, nw: float) -> dict:
        f = self.d["fits"][str(fk)][self.key_for(nw)]
        return dict(coef=np.asarray(f["coef"], float), mu=np.asarray(f["mu"], float))

    def apply(self, F: np.ndarray, fk, nw: float) -> np.ndarray:
        c = self.get(fk, nw)
        return (F - c["mu"]) @ c["coef"]
