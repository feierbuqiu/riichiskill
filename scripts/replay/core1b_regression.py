"""CORE-1b 第 5 步：节点表新旧顺序逐行回归核对。

对一个重放缓存的前 N 个对局（N=0 表示全部）：
  1. 重放得到引擎的节点矩阵；
  2. “改动前的 node_table”（从 ~/riichiskill/runs/core1b/orig_project 里的原文件按语法树抠出原函数，原样执行）、
     node_table(..., legacy_kan_order=True)、node_table(...)（新默认）各出一张表；
  3. 旧表与 legacy 表必须逐位相同；旧表与新表按节点身份（小局、事件下标、里宝序号、节点类别）对齐后逐行比较：
     总节点数、位置变了的节点数、消失与新增的节点数、变了内容的节点、其余节点是否逐位相同。

用法（WSL 里，riichiskill 环境）：
  python scripts/replay/core1b_regression.py --label tenhou2023 --year 2023 --games 20000
  python scripts/replay/core1b_regression.py --label ms_throne2021 --year 2021 --root ~/riichiskill/ms/replay/throne --games 0
结果写到 results/core1b/step5_<标签>.json。不写别的地方。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import time

import numpy as np

from riichiskill.replay import api
from riichiskill.replay import consts as C
from riichiskill.replay.cache import YearCache

PROJECT = pathlib.Path(__file__).resolve().parents[2]
OUT = PROJECT / "results" / "core1b"
ORIG_API = pathlib.Path(os.path.expanduser("~/riichiskill/runs/core1b/orig_project/src/riichiskill/replay/api.py"))
OTHER_FIELDS = ("kyoku", "ev", "sub", "kind", "seat", "tile", "turn", "pstate", "nreach")
OPEN_KANS = (C.EV_DAIMINKAN, C.EV_KAKAN)


def load_original_node_table(path: pathlib.Path):
    """从改动前的 api.py 里只抠出 NODE_DTYPE 与 node_table 两段，原样执行，返回原来的 node_table 函数。"""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NODE_DTYPE" for t in node.targets):
            keep.append(node)
        if isinstance(node, ast.FunctionDef) and node.name == "node_table":
            keep.append(node)
    assert len(keep) == 2, "没有在原文件里找到 NODE_DTYPE 与 node_table"
    ns = {"np": np, "C": C}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    return ns["node_table"]


def node_keys(t: np.ndarray) -> np.ndarray:
    """节点身份：(小局, 事件下标, 里宝序号, 节点类别) 压成一个整数；同一对局内唯一。"""
    return (((t["kyoku"].astype(np.int64) * 4096 + (t["ev"].astype(np.int64) + 1)) * 8
             + t["sub"].astype(np.int64)) * 8 + t["kind"].astype(np.int64))


def zero_stats() -> dict:
    keys = ["games", "engine_err_games", "legacy_vs_original_mismatch_games", "duplicate_key_games",
            "nodes_old", "nodes_new", "disappeared", "appeared",
            "kan_dora_nodes", "kan_dora_ankan", "kan_dora_open", "games_with_open_kan_dora",
            "moved_total", "moved_kan_dora", "moved_rinshan", "moved_other",
            "changed_total", "changed_kan_dora", "changed_rinshan", "changed_other_kind",
            "changed_fields_other_than_n_total", "involved_rows", "other_rows", "other_rows_identical",
            "open_kan_events", "open_kan_with_indicator_node", "open_kan_rinshan_win", "open_kan_chankan",
            "open_kan_other_no_node", "ankan_events", "ankan_with_indicator_node"]
    s = {k: 0 for k in keys}
    for nm in ("open_dora", "draw", "rinshan", "kan_dora", "ura"):
        s[f"kind_{nm}"] = 0
    return s


def classify_open_kans(ga: api.GameArrays, st: dict) -> None:
    """规范化后的事件流里，大明杠与加杠紧跟着的事件：dora = 有杠宝牌节点；岭上牌+自摸和了 = 岭上开花；和了 = 抢杠。"""
    ty = ga.ev[:, 0]
    n = len(ty)
    for p in np.flatnonzero((ty == C.EV_DAIMINKAN) | (ty == C.EV_KAKAN)).tolist():
        st["open_kan_events"] += 1
        t1 = int(ty[p + 1]) if p + 1 < n else 0
        if t1 == C.EV_DORA:
            st["open_kan_with_indicator_node"] += 1
        elif t1 == C.EV_HORA:
            st["open_kan_chankan"] += 1
        elif (t1 == C.EV_TSUMO and p + 2 < n and int(ty[p + 2]) == C.EV_HORA
              and int(ga.ev[p + 2, 1]) == int(ga.ev[p + 1, 1]) and int(ga.ev[p + 2, 3]) == int(ga.ev[p + 2, 1])):
            st["open_kan_rinshan_win"] += 1
        else:
            st["open_kan_other_no_node"] += 1
    ank = np.flatnonzero(ty == C.EV_ANKAN)
    st["ankan_events"] += len(ank)
    st["ankan_with_indicator_node"] += int(sum(1 for p in ank.tolist() if p + 1 < n and int(ty[p + 1]) == C.EV_DORA))


def compare_game(old, leg, new, kan_kind, st: dict) -> str | None:
    """逐行比较一个对局的旧表与新表，计数写进 st。返回发现的第一个意外情况的说明（没有则 None）。"""
    note = None
    st["nodes_old"] += len(old)
    st["nodes_new"] += len(new)
    for nm, kd in (("open_dora", C.NK_OPEN_DORA), ("draw", C.NK_DRAW), ("rinshan", C.NK_RINSHAN),
                   ("kan_dora", C.NK_KAN_DORA), ("ura", C.NK_URA)):
        st[f"kind_{nm}"] += int((old["kind"] == kd).sum())
    is_d = old["kind"] == C.NK_KAN_DORA
    is_open_d = np.isin(kan_kind, OPEN_KANS)
    st["kan_dora_nodes"] += int(is_d.sum())
    st["kan_dora_ankan"] += int((kan_kind == C.EV_ANKAN).sum())
    st["kan_dora_open"] += int(is_open_d.sum())
    st["games_with_open_kan_dora"] += int(is_open_d.any())
    if len(old) == 0 or len(new) == 0:
        return "节点表为空" if len(old) != len(new) or len(old) == 0 else None
    ko, kn = node_keys(old), node_keys(new)
    if np.unique(ko).size != ko.size or np.unique(kn).size != kn.size:
        st["duplicate_key_games"] += 1
        return "节点身份重复"
    common = np.intersect1d(ko, kn)
    st["disappeared"] += len(ko) - len(common)
    st["appeared"] += len(kn) - len(common)
    if len(common) != len(ko) or len(common) != len(kn):
        return "新旧节点集合不同"
    so, sn = np.argsort(ko, kind="stable"), np.argsort(kn, kind="stable")
    pos = np.empty(len(ko), np.int64)
    pos[so] = sn                                             # 旧表第 j 行对应新表第 pos[j] 行
    moved = pos != np.arange(len(ko))
    st["moved_total"] += int(moved.sum())
    st["moved_kan_dora"] += int((moved & is_d).sum())
    st["moved_rinshan"] += int((moved & (old["kind"] == C.NK_RINSHAN)).sum())
    st["moved_other"] += int((moved & ~is_d & (old["kind"] != C.NK_RINSHAN)).sum())
    ob = old.view(np.uint8).reshape(len(old), -1)
    nb = new.view(np.uint8).reshape(len(new), -1)[pos]
    changed = (ob != nb).any(axis=1)
    st["changed_total"] += int(changed.sum())
    st["changed_kan_dora"] += int((changed & is_d).sum())
    st["changed_rinshan"] += int((changed & (old["kind"] == C.NK_RINSHAN)).sum())
    st["changed_other_kind"] += int((changed & ~is_d & (old["kind"] != C.NK_RINSHAN)).sum())
    other_field = np.zeros(len(old), bool)
    for f in OTHER_FIELDS:
        other_field |= old[f] != new[f][pos]
    st["changed_fields_other_than_n_total"] += int(other_field.sum())
    # 应当被动到的行：大明杠、加杠的杠宝牌节点和它紧跟着的岭上牌节点
    d_idx = np.flatnonzero(is_open_d)
    r_idx = d_idx + 1
    if (r_idx >= len(old)).any() or (old["kind"][r_idx] != C.NK_RINSHAN).any():
        note = "大明杠、加杠的杠宝牌节点后面不是岭上牌节点"
        r_idx = r_idx[r_idx < len(old)]
    involved = np.zeros(len(old), bool)
    involved[d_idx] = True
    involved[r_idx] = True
    st["involved_rows"] += int(involved.sum())
    other = ~involved
    st["other_rows"] += int(other.sum())
    st["other_rows_identical"] += int((other & ~moved & ~changed).sum())
    if (other & (moved | changed)).any():
        note = note or "涉及行之外的节点被动了"
    if other_field.any():
        note = note or "n、total 之外的字段变了"
    return note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--root", default=None, help="缓存根目录（默认天凤缓存）")
    ap.add_argument("--games", type=int, default=0, help="只处理前 N 个对局；0 表示全部")
    ap.add_argument("--progress", type=int, default=5000)
    a = ap.parse_args()
    root = os.path.expanduser(a.root) if a.root else None
    yc = YearCache(a.year, root)
    n_games = yc.n_games if a.games <= 0 else min(a.games, yc.n_games)
    old_nt = load_original_node_table(ORIG_API)
    ws = api.default_workspace()
    st = zero_stats()
    first_notes: list = []
    t0 = time.time()
    for gi in range(n_games):
        ga = yc.game(gi)
        r = api.replay_arrays(ga, check=2, nodes=True, ws=ws)
        if r.status != 0:
            st["engine_err_games"] += 1
            continue
        st["games"] += 1
        classify_open_kans(ga, st)
        nodes = r.nodes
        old = old_nt(nodes[:, :C.ND_COLS])
        leg = api.node_table(nodes, legacy_kan_order=True)
        if old.tobytes() != leg.tobytes():
            st["legacy_vs_original_mismatch_games"] += 1
            first_notes.append((yc.game_ids[gi], "旧顺序选项与改动前的 node_table 不同"))
        new = api.node_table(nodes)
        note = compare_game(old, leg, new, nodes[:, api.ND_KAN], st)
        if note and len(first_notes) < 20:
            first_notes.append((yc.game_ids[gi], note))
        if (gi + 1) % a.progress == 0:
            print(f"[{a.label}] {gi + 1}/{n_games} 个对局，{time.time() - t0:.0f} 秒", flush=True)
    out = dict(label=a.label, year=a.year, cache_root=root or "默认（天凤缓存）", games_requested=n_games,
               seconds=round(time.time() - t0, 1), stats=st, first_notes=first_notes,
               original_node_table_from=str(ORIG_API))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"step5_{a.label}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False, indent=1))
    print("异常说明：", first_notes[:5])
    print("写入", path)


if __name__ == "__main__":
    main()
