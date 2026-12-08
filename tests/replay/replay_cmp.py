"""牌谱重放测试共用的小工具：样本读取，以及“内核与参考实现逐事件比对”。"""
from __future__ import annotations

import json
import pathlib

import numpy as np

import replay_ref as R
from riichiskill.replay import api
from riichiskill.replay import consts as C

DATA = pathlib.Path(__file__).resolve().parent / "data"

KIND = {"open_dora": C.NK_OPEN_DORA, "draw": C.NK_DRAW, "rinshan": C.NK_RINSHAN,
        "kan_dora": C.NK_KAN_DORA, "ura": C.NK_URA}


def sample_names() -> list[str]:
    if not DATA.exists():
        return []
    return sorted(p.stem for p in DATA.glob("*.jsonl"))


def load_sample(name: str) -> bytes:
    return (DATA / f"{name}.jsonl").read_bytes()


def manifest() -> dict:
    path = DATA / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def to_bytes(lines: list[str]) -> bytes:
    return ("\n".join(lines) + "\n").encode("utf-8")


def compare_game(data: bytes, ws=None):
    """把一个对局的原始文本同时交给内核和纯 Python 参考实现，逐事件比对状态、事件行、副露行、随机节点。
    返回 (GameArrays, 节点结构化数组)。"""
    objs = R.load_lines(data)
    ga = api.parse_bytes(data, ws)
    sg, kyokus = R.split_game(objs)
    assert ga.n_kyoku == len(kyokus), "小局数不一致"
    res = api.replay_arrays(ga, check=2, nodes=True, ws=ws)
    assert res.status == 0, f"重放出错：{res.errors}"
    table = api.node_table(res.nodes, legacy_kan_order=True)  # 参照是旧顺序（CORE-1b 之前）
    for k, ky in enumerate(kyokus):
        norm, states, ref_nodes = R.ref_kyoku_states(ky["start"], ky["events"], aka=bool(ga.aka))
        ev_rows, mel_rows = R.ref_event_rows(norm)
        assert np.array_equal(ga.kyoku_events(k), ev_rows), f"小局 {k} 事件行不一致"
        mlo, mhi = int(ga.kh[k, C.KH_MELD_LO]), int(ga.kh[k, C.KH_MELD_HI])
        assert np.array_equal(ga.meld[mlo:mhi], mel_rows), f"小局 {k} 副露行不一致"
        err, trace = api.kyoku_trace(ga, k, ws=ws)
        assert err == 0
        assert trace.shape[0] == len(norm) + 1
        for j in range(len(norm) + 1):
            R.compare_state(states[j], api.decode_snapshot(trace[j]), tag=f"小局 {k} 处理 {j} 个事件之后")
        tk = table[table["kyoku"] == k]
        assert len(tk) == len(ref_nodes), f"小局 {k} 节点数 {len(tk)} 对 {len(ref_nodes)}"
        for i, (a, b) in enumerate(zip(tk, ref_nodes)):
            tag = f"小局 {k} 第 {i} 个节点 {b['kind']}"
            assert int(a["kind"]) == KIND[b["kind"]], tag
            assert int(a["seat"]) == b["seat"], tag
            assert int(a["tile"]) == b["tile"], tag
            assert int(a["total"]) == b["total"], tag
            assert np.array_equal(a["n"], b["n"]), tag
            assert int(a["turn"]) == b["turn"], tag
            assert int(a["pstate"]) == b["pstate"], tag
            assert int(a["nreach"]) == b["nreach"], tag
    return ga, table
