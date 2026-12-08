"""重采样模拟器：带升降段规则、随机配桌、自愿停手的世界（SIM-1）。

一个“世界”= 一批账号（各有已知的真实水平 θ_i）在 n_steps 个时间步里，按凤凰桌规则打出的全部半庄。
每个时间步：所有“在桌上、已进入、且这一步想打”的账号随机凑桌（四人一桌，余数这一步不打）；
每桌按 docs/实现细则_v1.md 第九章第 1 小节的生成模型打一个半庄：
    z_j = θ_j + ρ ℓ_j + sqrt(1-ρ²) ε_j，按 z 从高到低定名次，
    观测到的牌运修正项 d_j = ℓ_j - 同桌平均（同桌之和为零）。

一个关键事实：名次只依赖 u_j = z_j - θ_j = ρ ℓ_j + sqrt(1-ρ²) ε_j ~ N(0,1)，其边缘分布与 ρ 无关；
因此升降段、停手、配桌这些动态也与 ρ 无关。给定 u，ℓ_j | u_j ~ N(ρ u_j, 1-ρ²)，
所以同一个世界可以同时产出三档方差降幅（三个 ρ）的修正项，且每一档的 (名次, ℓ) 联合分布都与按定义直接抽样完全一致。

时间步的单位是抽象的“时段”：每步每个账号至多打一个半庄。
所有“假设”参数都集中在 WorldParams，默认值是为了让各账号对局数的分位数大致像真实情况
（对照表由 scripts/sim/00_calibration_check.py 产出），不是从真实数据里拟合出来的结论。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from numba import njit

from . import calibrate, rules

# 账号状态
ST_NOT_ENTERED = 0
ST_IN_ROOM = 1
ST_OUT_WAITING = 2     # 掉段出局，等待回来
ST_RETIRED = 3         # 自愿停手（永久）
ST_OUT_FOREVER = 4     # 掉段出局，不再回来
# 最后一次离开凤凰桌的原因
RS_NONE = 0
RS_DEMOTED = 1
RS_TARGET_DAN = 2
RS_BAD_RUN = 3

OUTCOME_NAMES = {"survived": "打满(到期仍在桌上)", "demoted": "掉段出局", "voluntary": "自愿停手"}


@dataclass
class WorldParams:
    """世界的全部参数。带“假设”字样的数值不是实测，改它们会改变结论，见报告。"""

    n_accounts: int = 10_000
    n_steps: int = 12_000
    rank_sd: float = calibrate.DEFAULT_RANK_SD   # 账号间真实平均顺位的标准差（位）；默认 0.02，档位 0.015/0.02/0.03/0.04/0.06
    # 活跃度：每步想打的概率，对数正态（假设；使对局数分位数大致像真实情况，见标定表）
    activity_median: float = 0.05
    activity_sigma: float = 2.2
    activity_max: float = 0.95
    entry_frac: float = 0.5          # 进入凤凰桌的时刻 ~ 均匀 {0..entry_frac·T}（假设）
    # 自愿停手（假设）
    p_target: float = 0.10           # 打到某个段位就不再打的账号占比
    target_dans: tuple = (8, 9, 10)  # 这些账号的目标段位，等概率
    p_quit_prone: float = 0.35       # 连续成绩很差时有退出倾向的账号占比
    quit_ema: float = 0.05           # 近况的指数滑动平均系数（约看最近 20 局）
    quit_threshold: float = 0.35     # 滑动平均(名次-2.5) ≥ 此值即“成绩很差”（约平均顺位 2.95）
    quit_hazard: float = 0.05        # 成绩很差时每局退出的概率
    # 掉段出局后的回归（假设）
    p_return: float = 0.75
    return_min_steps: int = 100
    return_mean_steps: float = 300.0
    # 水平随时间变化：每个 sqrt(步) 的 θ 随机游走标准差（z 单位）。默认关闭
    drift_sd: float = 0.0
    # 牌运：三档方差降幅；luck_clip 把 ℓ 截到 ±luck_clip（对称截断，不影响零均值，使修正后成绩有界）
    reductions: tuple = calibrate.REDUCTION_LEVELS
    luck_clip: float = 4.0
    seed: int = 20261204

    @property
    def sigma_theta(self) -> float:
        return calibrate.sigma_theta_for_rank_sd(self.rank_sd)

    @property
    def rhos(self) -> np.ndarray:
        return np.array([calibrate.rho_for_reduction(r) for r in self.reductions])

    @property
    def betas(self) -> np.ndarray:
        return np.array([calibrate.beta_for_rho(r) for r in self.rhos])

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, default=list)

    @staticmethod
    def from_json(s: str) -> "WorldParams":
        d = json.loads(s)
        for k in ("target_dans", "reductions"):
            d[k] = tuple(d[k])
        return WorldParams(**d)


@dataclass
class AccountRecords:
    """按账号排好的序列（账号内按时间先后），CSR 布局：账号 i 的行是 [offsets[i], offsets[i+1])。"""

    offsets: np.ndarray            # int64，长度 A+1
    y: np.ndarray                  # int8，名次 1..4
    e: np.ndarray                  # float32，这一局的事前期望名次（给定同桌）
    d: np.ndarray                  # float32，形状 (R, n)：各档 ρ 的牌运修正项 d_j（未乘系数）
    betas: np.ndarray              # float64，长度 R：各档系数 β（负数）
    rhos: np.ndarray
    step: np.ndarray | None = None   # int32 时间步
    dan: np.ndarray | None = None    # int8 赛前段位
    row: np.ndarray | None = None    # int32，指向 World 桌面数组展平后的行号（桌号*4+座位）

    @property
    def n_accounts(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_games(self) -> np.ndarray:
        return np.diff(self.offsets)

    def corrected(self, k: int) -> np.ndarray:
        """第 k 档 ρ 的修正后成绩 ŷ = y - β d（float64）。"""
        return self.y.astype(np.float64) - self.betas[k] * self.d[k].astype(np.float64)

    def scores(self) -> dict[str, np.ndarray]:
        """原始成绩与各档修正后成绩，键：raw、c30、c45、c60（按 reductions 命名）。"""
        out = {"raw": self.y.astype(np.float64)}
        for k in range(len(self.betas)):
            out[f"c{int(round(calibrate.reduction_for_rho(self.rhos[k]) * 100)):02d}"] = self.corrected(k)
        return out


@njit(cache=True)
def _run_world(A, T, theta, activity, entry_step, target_dan, quit_prone,
               start, promote, pt4, pt1, pt2, pt3, lowest_dan, tenhou_dan,
               quit_lam, quit_thr, quit_haz, p_return, ret_min, ret_mean,
               drift_sd, rhos, clip, capacity, seed):
    np.random.seed(seed)
    R = rhos.shape[0]
    status = np.zeros(A, np.int8)
    dan = np.zeros(A, np.int8)
    pts = np.zeros(A, np.float64)
    ema = np.zeros(A, np.float64)
    ret_step = np.zeros(A, np.int64)
    reason = np.zeros(A, np.int8)
    n_games = np.zeros(A, np.int32)
    n_dem = np.zeros(A, np.int32)
    n_ret = np.zeros(A, np.int32)
    last_upd = np.zeros(A, np.int64)
    n_first = np.zeros(A, np.int32)
    first_reason = np.zeros(A, np.int8)
    first_done = np.zeros(A, np.bool_)
    th_cur = theta.copy()

    acc_o = np.empty((capacity, 4), np.int32)
    rank_o = np.empty((capacity, 4), np.int8)
    u_o = np.empty((capacity, 4), np.float32)
    e_o = np.empty((capacity, 4), np.float32)
    d_o = np.empty((R, capacity, 4), np.float32)
    step_o = np.empty(capacity, np.int32)
    dan_o = np.empty((capacity, 4), np.int8)
    pts_o = np.empty((capacity, 4), np.int16)

    active = np.empty(A, np.int64)
    ids = np.empty(4, np.int64)
    th4 = np.empty(4, np.float64)
    u4 = np.empty(4, np.float64)
    z4 = np.empty(4, np.float64)
    rk4 = np.empty(4, np.int64)
    l4 = np.empty(4, np.float64)
    nt = 0
    overflow = False

    for t in range(T):
        na = 0
        for i in range(A):
            st = status[i]
            if st == 0:
                if entry_step[i] <= t:
                    status[i] = 1
                    dan[i] = 7
                    pts[i] = start[7]
                    ema[i] = 0.0
                    last_upd[i] = t
                    st = 1
            elif st == 2:
                if ret_step[i] <= t:
                    status[i] = 1
                    dan[i] = 7
                    pts[i] = start[7]
                    ema[i] = 0.0
                    n_ret[i] += 1
                    reason[i] = 0
                    st = 1
            if st == 1:
                if np.random.random() < activity[i]:
                    active[na] = i
                    na += 1
        for k in range(na - 1, 0, -1):
            j = np.random.randint(0, k + 1)
            tmp = active[k]
            active[k] = active[j]
            active[j] = tmp
        ntab = na // 4
        for q in range(ntab):
            if nt >= capacity:
                overflow = True
                break
            for s in range(4):
                i = active[4 * q + s]
                ids[s] = i
                if drift_sd > 0.0:
                    dt = t - last_upd[i]
                    if dt > 0:
                        th_cur[i] += drift_sd * math.sqrt(dt) * np.random.normal(0.0, 1.0)
                    last_upd[i] = t
                th4[s] = th_cur[i]
                u4[s] = np.random.normal(0.0, 1.0)
                z4[s] = th4[s] + u4[s]
            for s in range(4):
                c = 1
                for k in range(4):
                    if z4[k] > z4[s]:
                        c += 1
                rk4[s] = c
            for s in range(4):
                a = 0.0
                for k in range(4):
                    if k != s:
                        a += math.erf((th4[k] - th4[s]) * 0.5)
                e_o[nt, s] = 2.5 + 0.5 * a
                acc_o[nt, s] = ids[s]
                rank_o[nt, s] = rk4[s]
                u_o[nt, s] = u4[s]
                dan_o[nt, s] = dan[ids[s]]
                pts_o[nt, s] = pts[ids[s]]
            for r in range(R):
                rho = rhos[r]
                sr = math.sqrt(1.0 - rho * rho)
                lsum = 0.0
                for s in range(4):
                    l = rho * u4[s] + sr * np.random.normal(0.0, 1.0)
                    if l > clip:
                        l = clip
                    elif l < -clip:
                        l = -clip
                    l4[s] = l
                    lsum += l
                lm = lsum / 4.0
                for s in range(4):
                    d_o[r, nt, s] = l4[s] - lm
            step_o[nt] = t
            nt += 1
            # 结算与状态更新
            for s in range(4):
                i = ids[s]
                rk = rk4[s]
                n_games[i] += 1
                ema[i] = (1.0 - quit_lam) * ema[i] + quit_lam * (rk - 2.5)
                dn = dan[i]
                if dn < tenhou_dan:
                    if rk == 1:
                        pt = pt1
                    elif rk == 2:
                        pt = pt2
                    elif rk == 3:
                        pt = pt3
                    else:
                        pt = pt4[dn]
                    pts[i] += pt
                    if pts[i] < 0.0:
                        dan[i] = dn - 1
                        if dan[i] < lowest_dan:
                            dan[i] = 0
                            n_dem[i] += 1
                            reason[i] = 1
                            if not first_done[i]:
                                first_done[i] = True
                                n_first[i] = n_games[i]
                                first_reason[i] = 1
                            if np.random.random() < p_return:
                                status[i] = 2
                                ret_step[i] = t + ret_min + int(-math.log(1.0 - np.random.random()) * ret_mean)
                            else:
                                status[i] = 4
                        else:
                            pts[i] = start[dan[i]]
                    elif pts[i] >= promote[dn]:
                        dan[i] = dn + 1
                        pts[i] = start[dan[i]]
                if status[i] == 1:
                    if target_dan[i] > 0 and dan[i] >= target_dan[i]:
                        status[i] = 3
                        reason[i] = 2
                        if not first_done[i]:
                            first_done[i] = True
                            n_first[i] = n_games[i]
                            first_reason[i] = 2
                    elif quit_prone[i] and ema[i] >= quit_thr:
                        if np.random.random() < quit_haz:
                            status[i] = 3
                            reason[i] = 3
                            if not first_done[i]:
                                first_done[i] = True
                                n_first[i] = n_games[i]
                                first_reason[i] = 3
        if overflow:
            break
    return (nt, overflow, acc_o, rank_o, u_o, e_o, d_o, step_o, dan_o, pts_o,
            status, reason, n_games, n_dem, n_ret, dan, th_cur, n_first, first_reason, first_done)


@dataclass
class World:
    params: WorldParams
    # 账号层（真值与终态）
    theta0: np.ndarray             # 初始水平（z 单位）
    t_level: np.ndarray            # 初始水平对应的真实平均顺位 m(θ0)（对手来自初始人群）
    activity: np.ndarray
    entry_step: np.ndarray
    target_dan: np.ndarray
    quit_prone: np.ndarray
    status: np.ndarray             # 期末状态
    reason: np.ndarray
    n_games: np.ndarray
    n_demoted: np.ndarray
    n_returned: np.ndarray
    final_dan: np.ndarray
    theta_end: np.ndarray
    n_first: np.ndarray            # 第一段在桌记录的局数（第一次出局或停手为止；一直在桌上则等于总局数）
    first_reason: np.ndarray       # 第一段的结局：0 一直在桌上、1 掉段出局、2 到目标段位停手、3 成绩差退出
    # 桌面层（按时间先后，一行一桌）
    acc: np.ndarray                # int32 (n_tab, 4)
    rank: np.ndarray               # int8
    u: np.ndarray                  # float32
    e: np.ndarray                  # float32
    d: np.ndarray                  # float32 (R, n_tab, 4)
    step: np.ndarray               # int32 (n_tab,)
    dan: np.ndarray                # int8
    pts: np.ndarray                # int16
    _records: AccountRecords | None = field(default=None, repr=False)

    @property
    def n_tables(self) -> int:
        return self.acc.shape[0]

    def outcome(self) -> np.ndarray:
        """每个账号的期末结局：0 打满(仍在桌上)、1 掉段出局、2 自愿停手、-1 从未打过。"""
        out = np.full(len(self.status), -1, dtype=np.int8)
        played = self.n_games > 0
        st = self.status
        out[played & (st == ST_IN_ROOM)] = 0
        out[played & ((st == ST_OUT_WAITING) | (st == ST_OUT_FOREVER))] = 1
        out[played & (st == ST_RETIRED)] = 2
        return out

    def first_outcome(self) -> np.ndarray:
        """第一段在桌记录的结局：0 打满(到期仍在第一段里)、1 掉段出局、2 自愿停手、-1 从未打过。"""
        out = np.full(len(self.status), -1, dtype=np.int8)
        played = self.n_games > 0
        fr = self.first_reason
        out[played & (fr == 0)] = 0
        out[played & (fr == RS_DEMOTED)] = 1
        out[played & ((fr == RS_TARGET_DAN) | (fr == RS_BAD_RUN))] = 2
        return out

    def records(self) -> AccountRecords:
        if self._records is None:
            flat_acc = self.acc.reshape(-1)
            order = np.argsort(flat_acc, kind="stable")        # 桌面按时间排好，稳定排序保证账号内时间先后
            A = self.params.n_accounts
            cnt = np.bincount(flat_acc, minlength=A)
            offsets = np.zeros(A + 1, np.int64)
            np.cumsum(cnt, out=offsets[1:])
            nt = self.n_tables
            tab_of_row = (order // 4).astype(np.int32)
            self._records = AccountRecords(
                offsets=offsets,
                y=self.rank.reshape(-1)[order],
                e=self.e.reshape(-1)[order],
                d=np.stack([self.d[k].reshape(-1)[order] for k in range(self.d.shape[0])]),
                betas=self.params.betas,
                rhos=self.params.rhos,
                step=self.step[tab_of_row],
                dan=self.dan.reshape(-1)[order],
                row=order.astype(np.int32),
            )
        return self._records

    # ---- 存取 ----
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: getattr(self, k) for k in (
            "theta0", "t_level", "activity", "entry_step", "target_dan", "quit_prone", "status", "reason",
            "n_games", "n_demoted", "n_returned", "final_dan", "theta_end", "n_first", "first_reason",
            "acc", "rank", "u", "e", "d", "step", "dan", "pts")}
        np.savez(path, params=np.array(self.params.to_json()), **arrays)

    @staticmethod
    def load(path: str | Path) -> "World":
        z = np.load(path, allow_pickle=False)
        params = WorldParams.from_json(str(z["params"]))
        kw = {k: z[k] for k in z.files if k != "params"}
        return World(params=params, **kw)


def static_accounts(p: WorldParams, rng: np.random.Generator) -> dict[str, np.ndarray]:
    A = p.n_accounts
    sig = p.sigma_theta
    theta = rng.normal(0.0, sig, A)
    act = np.clip(p.activity_median * np.exp(p.activity_sigma * rng.standard_normal(A)), 1e-4, p.activity_max)
    entry = rng.integers(0, int(p.entry_frac * p.n_steps) + 1, A)
    target = np.zeros(A, np.int8)
    has_t = rng.random(A) < p.p_target
    target[has_t] = rng.choice(np.array(p.target_dans, dtype=np.int8), size=int(has_t.sum()))
    quit_prone = rng.random(A) < p.p_quit_prone
    return {
        "theta": theta,
        "t_level": calibrate.mean_rank_of_theta(theta, sig),
        "activity": act,
        "entry": entry.astype(np.int64),
        "target": target,
        "quit_prone": quit_prone,
    }


def generate_world(p: WorldParams) -> World:
    rng = np.random.default_rng(p.seed)
    st = static_accounts(p, rng)
    start, promote, pt4 = rules.dan_arrays()
    A, T = p.n_accounts, p.n_steps
    expected_rows = float(np.sum(st["activity"] * np.maximum(T - st["entry"], 0)))
    capacity = int(expected_rows / 4.0 * 1.05) + 2000
    numba_seed = int(rng.integers(1, 2 ** 31 - 1))
    for _ in range(6):
        out = _run_world(
            A, T, st["theta"], st["activity"], st["entry"], st["target"], st["quit_prone"],
            start, promote, pt4, float(rules.PT_FIRST), float(rules.PT_SECOND), float(rules.PT_THIRD),
            rules.LOWEST_DAN, rules.TENHOU_DAN,
            p.quit_ema, p.quit_threshold, p.quit_hazard, p.p_return, p.return_min_steps, p.return_mean_steps,
            p.drift_sd, p.rhos, p.luck_clip, capacity, numba_seed)
        if not out[1]:
            break
        capacity = int(capacity * 1.5)
    else:
        raise RuntimeError("容量估计连续失败")
    (nt, _ov, acc_o, rank_o, u_o, e_o, d_o, step_o, dan_o, pts_o,
     status, reason, n_games, n_dem, n_ret, dan_end, th_end, n_first, first_reason, first_done) = out
    n_first = np.where(first_done, n_first, n_games).astype(np.int32)
    sl = slice(0, nt)
    return World(
        params=p, theta0=st["theta"], t_level=st["t_level"], activity=st["activity"],
        entry_step=st["entry"], target_dan=st["target"], quit_prone=st["quit_prone"],
        status=status, reason=reason, n_games=n_games, n_demoted=n_dem, n_returned=n_ret,
        final_dan=dan_end, theta_end=th_end, n_first=n_first, first_reason=first_reason,
        acc=acc_o[sl].copy(), rank=rank_o[sl].copy(), u=u_o[sl].copy(), e=e_o[sl].copy(),
        d=d_o[:, sl].copy(), step=step_o[sl].copy(), dan=dan_o[sl].copy(), pts=pts_o[sl].copy())


def games_quantiles(n_games: np.ndarray, qs=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) -> dict:
    g = n_games[n_games >= 1]
    out = {f"quantile_{q}": float(np.quantile(g, q)) for q in qs}
    out["accounts"] = int(len(g))
    out["mean_games"] = float(g.mean())
    out["max_games"] = int(g.max())
    return out


def make_luck_variant(u: np.ndarray, rho: float, clip: float, seed: int) -> np.ndarray:
    """按 ℓ | u ~ N(ρu, 1-ρ²) 给任意 ρ 补出牌运修正项 d（桌面形状 (n_tab,4)）。"""
    rng = np.random.default_rng(seed)
    l = rho * u.astype(np.float64) + math.sqrt(1.0 - rho * rho) * rng.standard_normal(u.shape)
    l = np.clip(l, -clip, clip)
    return (l - l.mean(axis=1, keepdims=True)).astype(np.float32)
