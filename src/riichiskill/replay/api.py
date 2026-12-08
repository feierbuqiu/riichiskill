"""重放引擎的 Python 接口：解析一个对局、重放、抽取随机节点、逐事件快照。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import consts as C
from .engine import replay_game, replay_kyoku, snapshot
from .parse import F_LEN, PAT_SIZE, parse_game

# replay_arrays 返回的节点矩阵比引擎的节点表（ND_COLS 列）多一列：杠宝牌节点所对应的杠的种类
# （C.EV_DAIMINKAN / C.EV_ANKAN / C.EV_KAKAN），其余节点为 0。引擎的节点只记了“杠宝牌”，分不清暗杠与加杠，
# 而 node_table 的新顺序要按杠的种类排，所以在收集节点时从事件数组里查出来，随矩阵带着走。
ND_KAN = C.ND_COLS
_KAN_EVENTS = (C.EV_DAIMINKAN, C.EV_ANKAN, C.EV_KAKAN)


class Workspace:
    """所有 Numba 内核要用的工作数组。一个进程建一份，反复使用。"""

    def __init__(self, max_events=1 << 17, max_meld=1 << 14, max_kyoku=1 << 12, raw_events=8192,
                 raw_meld=512, sink_cap=1, trace_rows=1, errlog_cap=8192):
        self.out_ev = np.zeros((max_events, 4), np.uint8)
        self.out_meld = np.zeros((max_meld, 8), np.uint8)
        self.out_kh = np.zeros((max_kyoku, C.NKH), np.int32)
        self.cnt = np.zeros(8, np.int64)
        self.raw_ev = np.zeros((raw_events, 4), np.uint8)
        self.raw_meld = np.zeros((raw_meld, 8), np.uint8)
        self.F = np.zeros(F_LEN, np.int64)
        self.pat = np.zeros(PAT_SIZE, np.int64)
        self.Z = np.zeros((C.Z_ROWS, 37), np.int16)
        self.S = np.zeros(C.S_LEN, np.int32)
        self.RIV = np.zeros((4, C.RIV_MAX, C.RIV_COLS), np.int16)
        self.MEL = np.zeros((4, C.MEL_MAX, C.MEL_COLS), np.int16)
        self.cfg = np.zeros(C.CFG_LEN, np.int64)
        self.cfg[C.CFG_STOP] = -1
        self.cfg[C.CFG_CHECK] = 2
        self.ACC = np.zeros((3, C.N_CELL, 37), np.float64)
        self.NC = np.zeros(8, np.int64)
        self.SINK = np.zeros((sink_cap, C.ND_COLS), np.int16)
        self.TRACE = np.zeros((trace_rows, C.SNAP_LEN), np.int32)
        self.ERR = np.zeros(2, np.int64)
        self.ERRLOG = np.zeros((errlog_cap, 5), np.int64)
        self.ERRCNT = np.zeros(C.N_ERR + 1, np.int64)

    def reset_errors(self):
        self.ERRCNT[:] = 0
        self.ERRLOG[:] = 0


@dataclass
class GameArrays:
    """一个对局的紧凑表示。ev 的下标从 0 开始；kh 里的区间指向 ev 与 meld。"""
    ev: np.ndarray        # uint8 (n, 4)
    meld: np.ndarray      # uint8 (m, 8)
    kh: np.ndarray        # int32 (k, NKH)
    aka: int = 1
    kyoku_first: int = 0
    game_id: str = ""

    @property
    def n_kyoku(self) -> int:
        return self.kh.shape[0]

    def kyoku_events(self, k: int) -> np.ndarray:
        return self.ev[self.kh[k, C.KH_EV_LO]: self.kh[k, C.KH_EV_HI]]

    def copy(self) -> "GameArrays":
        return GameArrays(self.ev.copy(), self.meld.copy(), self.kh.copy(), self.aka, self.kyoku_first, self.game_id)


class ParseError(ValueError):
    def __init__(self, code: int):
        super().__init__(f"解析失败：{C.ERR_NAMES.get(code, code)}")
        self.code = code


_WS: Workspace | None = None


def default_workspace() -> Workspace:
    global _WS
    if _WS is None:
        _WS = Workspace()
    return _WS


def parse_bytes(data: bytes, ws: Workspace | None = None, game_id: str = "") -> GameArrays:
    """把一个对局的 mjai JSON 行文本解析成紧凑数组（含杠宝牌指示牌挪位）。"""
    ws = ws or default_workspace()
    buf = np.frombuffer(bytearray(data), np.uint8)
    ws.cnt[:] = 0
    err = parse_game(buf, 0, buf.shape[0], ws.out_ev, ws.out_meld, ws.out_kh, ws.cnt, ws.raw_ev, ws.raw_meld,
                     ws.F, ws.pat)
    if err != 0:
        raise ParseError(err)
    ne, nm, nk = int(ws.cnt[0]), int(ws.cnt[1]), int(ws.cnt[2])
    return GameArrays(ws.out_ev[:ne].copy(), ws.out_meld[:nm].copy(), ws.out_kh[:nk].copy(),
                      int(ws.cnt[3]), int(ws.cnt[4]), game_id)


def _setup(ws, check, acc, sink_cap, trace_rows, stop, peek):
    ws.cfg[:] = 0
    ws.cfg[C.CFG_CHECK] = check
    ws.cfg[C.CFG_ACC] = 1 if acc else 0
    ws.cfg[C.CFG_STOP] = -1 if stop is None else stop
    ws.cfg[C.CFG_PEEK] = 1 if peek else 0
    if sink_cap > 0:
        ws.SINK = np.zeros((sink_cap, C.ND_COLS), np.int16)
        ws.cfg[C.CFG_SINK] = 1
        ws.cfg[C.CFG_SINK_CAP] = sink_cap
    else:
        ws.cfg[C.CFG_SINK] = 0
        ws.cfg[C.CFG_SINK_CAP] = 0
    if trace_rows > 0:
        ws.TRACE = np.zeros((trace_rows, C.SNAP_LEN), np.int32)
        ws.cfg[C.CFG_TRACE] = 1
    else:
        ws.TRACE = np.zeros((1, 1), np.int32)
        ws.cfg[C.CFG_TRACE] = 0


@dataclass
class ReplayResult:
    status: int                 # 0 全部通过，否则第一个错误码
    errors: list                # (小局序, 事件下标, 错误码, 补充)
    ga: GameArrays              # kh 里已写入结果种类、点数变动合计等
    nodes: np.ndarray | None = None


def _kan_kinds(nodes: np.ndarray, ga: GameArrays) -> np.ndarray:
    """节点矩阵每一行对应的杠的种类（int16，长度与行数相同）。只有杠宝牌节点有值，其余行为 0。
    杠宝牌事件在解析时已挪到它的杠事件紧后面，所以看它前一个事件；前一个不是杠时（人工构造的事件流）
    继续往前找最近的杠，找不到记 0。"""
    out = np.zeros(len(nodes), np.int16)
    for r in np.flatnonzero(nodes[:, C.ND_KIND] == C.NK_KAN_DORA).tolist():
        k = int(nodes[r, C.ND_KYOKU])
        lo = int(ga.kh[k, C.KH_EV_LO])
        j = lo + int(nodes[r, C.ND_EV]) - 1
        while j >= lo:
            t = int(ga.ev[j, 0])
            if t in _KAN_EVENTS:
                out[r] = t
                break
            j -= 1
    return out


def _with_kan_column(sink: np.ndarray, ga: GameArrays) -> np.ndarray:
    """复制引擎的节点矩阵并在最后追加 ND_KAN 列。"""
    out = np.zeros((len(sink), C.ND_COLS + 1), np.int16)
    out[:, :C.ND_COLS] = sink
    out[:, ND_KAN] = _kan_kinds(sink, ga)
    return out


def replay_arrays(ga: GameArrays, check: int = 2, acc: bool = False, nodes: bool = False,
                  ws: Workspace | None = None) -> ReplayResult:
    """重放整个对局（修改 ga.kh 里的结果列）。nodes=True 时同时收集全部随机节点。
    返回的节点矩阵保持引擎的顺序（杠宝牌节点紧跟在杠事件后面，在岭上牌之前），并多一列 ND_KAN（见上）；
    交给 node_table 才得到按新规则排的节点表。"""
    ws = ws or default_workspace()
    cap = (len(ga.ev) + 16 * ga.n_kyoku + 64) if nodes else 0
    _setup(ws, check, acc, cap, 0, None, False)
    ws.reset_errors()
    ws.NC[:] = 0
    st = replay_game(ga.ev, ga.meld, ga.kh, 0, ga.n_kyoku, ga.aka, ws.Z, ws.S, ws.RIV, ws.MEL, ws.cfg, ws.ACC,
                     ws.NC, ws.SINK, ws.TRACE, ws.ERR, 0, ws.ERRLOG, ws.ERRCNT)
    n = int(ws.ERRCNT[-1])
    errs = [(int(r[1]), int(r[2]), int(r[3]), int(r[4])) for r in ws.ERRLOG[:n]]
    nd = _with_kan_column(ws.SINK[: int(ws.cfg[C.CFG_SINK_N])], ga) if nodes else None
    return ReplayResult(st, errs, ga, nd)


def kyoku_trace(ga: GameArrays, k: int, check: int = 2, ws: Workspace | None = None):
    """重放第 k 个小局，返回 (错误码, 快照矩阵)。快照第 j 行是处理了前 j 个事件之后的状态（第 0 行是开局）。"""
    ws = ws or default_workspace()
    ne = int(ga.kh[k, C.KH_NEV])
    _setup(ws, check, False, 0, ne + 1, None, False)
    err = replay_kyoku(ga.ev, ga.kh[k], ga.meld, ga.aka, ws.Z, ws.S, ws.RIV, ws.MEL, ws.cfg, ws.ACC, ws.NC,
                       ws.SINK, ws.TRACE, ws.ERR)
    return err, ws.TRACE.copy()


def state_before(ga: GameArrays, k: int, rel: int, ws: Workspace | None = None, peek: bool = True,
                 check: int = 2):
    """只处理小局 k 里下标小于 rel 的事件，返回 (错误码, 快照向量, 节点矩阵)。
    节点矩阵含这段前缀里的全部节点，以及（peek=True 且 rel 处的事件是摸牌或杠宝牌指示牌时）
    rel 处那个节点的记录——它的牌值被屏蔽（tile=255），n[37] 与总数是节点发生之前的状态。
    节点矩阵是引擎原样的顺序（杠宝牌节点在岭上牌节点之前）、没有 ND_KAN 列；要变成节点表，
    传 node_table(nodes, ga=<这里传入的 ga>) 或 node_table(nodes, legacy_kan_order=True)。"""
    ws = ws or default_workspace()
    _setup(ws, check, False, rel + 64, 0, rel, peek)
    ws.cfg[C.CFG_KYOKU] = k
    err = replay_kyoku(ga.ev, ga.kh[k], ga.meld, ga.aka, ws.Z, ws.S, ws.RIV, ws.MEL, ws.cfg, ws.ACC, ws.NC,
                       ws.SINK, ws.TRACE, ws.ERR)
    vec = np.zeros(C.SNAP_LEN, np.int32)
    snapshot(ws.Z, ws.S, ws.RIV, ws.MEL, vec)
    nd = int(ws.cfg[C.CFG_SINK_N])
    return err, vec, ws.SINK[:nd].copy()


def truncate_game(ga: GameArrays, k: int, rel: int) -> GameArrays:
    """造一个只含小局 k 的前 rel 个事件的对局，第 rel 个事件保留类型和座位、牌值屏蔽（要求 rel 小于该小局事件数）；
    小局头里所有只有事件之后才知道的结果信息（和了、流局、里宝）清空。"""
    kh = ga.kh[k: k + 1].copy()
    lo, hi = int(kh[0, C.KH_EV_LO]), int(kh[0, C.KH_EV_HI])
    if not (0 <= rel < hi - lo):
        raise ValueError("rel 必须落在小局的事件范围内")
    ev = ga.ev[lo: lo + rel + 1].copy()
    ev[rel, 2] = C.NO_TILE
    ev[rel, 3] = 0
    nm = int(np.isin(ev[:rel, 0], (C.EV_CHI, C.EV_PON, C.EV_DAIMINKAN, C.EV_ANKAN, C.EV_KAKAN)).sum())
    mlo = int(kh[0, C.KH_MELD_LO])
    meld = ga.meld[mlo: mlo + nm].copy()
    kh[0, C.KH_EV_LO] = 0
    kh[0, C.KH_EV_HI] = len(ev)
    kh[0, C.KH_MELD_LO] = 0
    kh[0, C.KH_MELD_HI] = len(meld)
    kh[0, C.KH_NHORA] = 0
    for base in (C.KH_H1, C.KH_H2):
        kh[0, base: base + 12] = 0
        kh[0, base + C.H_URA: base + C.H_URA + 5] = 255
    kh[0, C.KH_RY_DELTA0: C.KH_RY_DELTA0 + 4] = 0
    kh[0, C.KH_NRYUKYOKU] = 0
    kh[0, C.KH_RESULT:] = 0
    return GameArrays(ev, meld, kh, ga.aka, ga.kyoku_first, ga.game_id)


# ------------------------------------------------------------------ 节点表
NODE_DTYPE = np.dtype([
    ("kyoku", "i2"), ("ev", "i4"), ("sub", "u1"), ("kind", "u1"), ("seat", "i1"), ("tile", "u1"),
    ("total", "i2"), ("turn", "i2"), ("pstate", "u1"), ("nreach", "u1"), ("n", "i1", (37,)),
])


def _engine_order_table(nodes: np.ndarray) -> np.ndarray:
    """节点矩阵逐列搬进结构化数组，行顺序与数值都不动（引擎的顺序）。"""
    out = np.zeros(len(nodes), NODE_DTYPE)
    out["kyoku"] = nodes[:, C.ND_KYOKU]
    out["ev"] = nodes[:, C.ND_EV]
    out["sub"] = nodes[:, C.ND_SUB]
    out["kind"] = nodes[:, C.ND_KIND]
    out["seat"] = nodes[:, C.ND_SEAT]
    out["tile"] = nodes[:, C.ND_TILE]
    out["total"] = nodes[:, C.ND_TOTAL]
    out["turn"] = nodes[:, C.ND_TURN]
    out["pstate"] = nodes[:, C.ND_PSTATE]
    out["nreach"] = nodes[:, C.ND_NREACH]
    out["n"] = nodes[:, C.ND_N0:C.ND_N0 + 37]
    return out


def _open_kan_dora_after_rinshan(tab: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """把引擎顺序的节点表改成新规则：大明杠、加杠的杠宝牌节点挪到岭上牌节点后面；暗杠的不动。

    引擎里每个杠的节点顺序是 [杠宝牌, 岭上牌]。大明杠、加杠的指示牌要等岭上牌摸完（且没有岭上开花）才翻，
    所以新顺序是 [岭上牌, 杠宝牌]，两行的未见牌随之重算：
      岭上牌行：n 取原杠宝牌行的 n（指示牌还没翻，仍在未见牌里），total 取原杠宝牌行的 total；
      杠宝牌行：n 取原杠宝牌行的 n 减去刚摸到的岭上牌，total 比原杠宝牌行少 1。
    其余列（kyoku、ev、sub、kind、seat、tile、turn、pstate、nreach）原样保留，ev 仍是各自事件的下标。
    大明杠、加杠的杠宝牌节点后面没有岭上牌节点（抢杠：杠没有成立，指示牌不翻）时，这个节点删除，
    同一小局里排在它后面的节点的 n 加回这枚指示牌、total 加 1。"""
    n_rows = len(tab)
    kd = np.flatnonzero(tab["kind"] == C.NK_KAN_DORA)
    kk = kinds[kd]
    if not np.isin(kk, _KAN_EVENTS).all():
        raise ValueError("杠宝牌节点找不到对应的杠事件，判定不了是暗杠还是大明杠、加杠")
    open_rows = kd[kk != C.EV_ANKAN].tolist()
    if not open_rows:
        return tab
    kyoku, seat, ev, kind = tab["kyoku"], tab["seat"], tab["ev"], tab["kind"]
    drop = np.zeros(n_rows, bool)
    for i in open_rows:                       # 按表里的先后处理：前面删除节点造成的加回，会先于后面的换位生效
        j = i + 1
        d = int(tab["tile"][i])
        if (j < n_rows and kind[j] == C.NK_RINSHAN and kyoku[j] == kyoku[i] and seat[j] == seat[i]
                and ev[j] == ev[i] + 1):
            r = int(tab["tile"][j])
            if d == C.NO_TILE or r == C.NO_TILE:
                raise ValueError("牌值被屏蔽（peek）的前缀节点表不能换序；请传 legacy_kan_order=True 取引擎顺序")
            n_d = tab["n"][i].copy()
            tot_d = int(tab["total"][i])
            if n_d[r] <= 0:
                raise ValueError("岭上牌在杠宝牌节点的未见牌里数量为 0，节点表不自洽")
            new = tab[i:j + 1][::-1].copy()   # [岭上牌行, 杠宝牌行]
            new["n"][0] = n_d
            new["total"][0] = tot_d
            new["n"][1] = n_d
            new["n"][1, r] -= 1
            new["total"][1] = tot_d - 1
            tab[i:j + 1] = new
        else:
            if d == C.NO_TILE:
                raise ValueError("牌值被屏蔽（peek）的前缀节点表不能换序；请传 legacy_kan_order=True 取引擎顺序")
            j1 = i + 1
            while j1 < n_rows and kyoku[j1] == kyoku[i]:
                j1 += 1
            tab["n"][i + 1:j1, d] += 1
            tab["total"][i + 1:j1] += 1
            drop[i] = True
    return tab[~drop] if drop.any() else tab


def node_table(nodes: np.ndarray, ga: GameArrays | None = None, legacy_kan_order: bool = False) -> np.ndarray:
    """把节点矩阵变成结构化数组。n 是随机结果发生之前的未见牌计数，p = n / total。

    杠宝牌节点的位置（2026-12-04 更正后的默认）：
      暗杠：指示牌在杠的时候就翻，节点留在杠事件处（岭上牌节点之前）；
      大明杠、加杠：指示牌在岭上牌摸完之后、打牌之前才翻，节点排在岭上牌节点之后；岭上开花和抢杠时指示牌不翻，没有这个节点。
    这样一个节点的位置不会早于决定它是否存在的那个随机结果。其余节点的顺序与数值不受影响。
    legacy_kan_order=True 给出更正前的顺序（引擎原样：所有杠的杠宝牌节点都在岭上牌节点之前），用来逐位复现旧结果。

    杠的种类（暗杠还是大明杠、加杠）节点矩阵本身分不清：replay_arrays 返回的矩阵带着 ND_KAN 列，直接传入即可；
    矩阵来自别处（例如 state_before 返回的前缀节点）时传 ga=（对应的 GameArrays）或用 legacy_kan_order=True，
    否则含杠宝牌节点时报 ValueError。"""
    tab = _engine_order_table(nodes)
    if legacy_kan_order or not (tab["kind"] == C.NK_KAN_DORA).any():
        return tab
    if ga is not None:
        kinds = _kan_kinds(nodes, ga)
    elif nodes.shape[1] > ND_KAN:
        kinds = nodes[:, ND_KAN]
    else:
        raise ValueError("节点矩阵里有杠宝牌节点，却没有杠的种类（缺 ND_KAN 列）：请传 ga=，"
                         "或用 replay_arrays 的结果，或传 legacy_kan_order=True 取引擎顺序")
    return _open_kan_dora_after_rinshan(tab, kinds)


def node_probs(table: np.ndarray) -> np.ndarray:
    """候选概率 p[37] = n[c] / 未见牌总数，形状 (节点数, 37)，float64。"""
    return table["n"].astype(np.float64) / table["total"][:, None].astype(np.float64)


def extract_nodes(ga: GameArrays, ws: Workspace | None = None, legacy_kan_order: bool = False) -> np.ndarray:
    """重放一个对局并返回随机节点结构化数组（顺序即时间顺序，杠宝牌节点的位置见 node_table）。出错则抛 ValueError。"""
    r = replay_arrays(ga, check=2, nodes=True, ws=ws)
    if r.status != 0:
        raise ValueError(f"重放出错：{[(k, e, C.ERR_NAMES.get(c, c)) for k, e, c, _ in r.errors]}")
    return node_table(r.nodes, legacy_kan_order=legacy_kan_order)


def decode_snapshot(vec: np.ndarray) -> dict:
    """把快照向量拆回各部分（测试用）。"""
    v = np.asarray(vec)
    k = 0
    z = v[k:k + (C.Z_ROWS - 1) * 37].reshape(C.Z_ROWS - 1, 37)
    k += (C.Z_ROWS - 1) * 37
    s = v[k:k + C.S_LEN]
    k += C.S_LEN
    riv = v[k:k + 4 * C.RIV_MAX].reshape(4, C.RIV_MAX)
    k += 4 * C.RIV_MAX
    mel = v[k:k + 4 * C.MEL_MAX * C.MEL_COLS].reshape(4, C.MEL_MAX, C.MEL_COLS)
    return dict(hand=z[C.Z_HAND:C.Z_HAND + 4], meld=z[C.Z_MELD:C.Z_MELD + 4], river=z[C.Z_RIVER:C.Z_RIVER + 4],
                ind=z[C.Z_IND], n=z[C.Z_N], S=s, riv=riv, mel=mel)
