"""SIM-1：生成一个带规则的世界，存盘，并算出两种记录口径（first / all）的逐账号明细（实验 1、2、4、8 的底表）。

用法: python 10_worlds_and_detail.py --sd 0.02 --rep 1 [--variant base|novol|ret0|quitstrong] [--accounts 10000] [--no-opp]
输出（都在 ~/riichiskill/sim/ 下，按账号的明细不进项目文件夹）:
  worlds/<id>.npz           世界（桌面数组）
  detail/<id>_first.npz     第一段在桌记录的逐账号明细
  detail/<id>_all.npz       全部对局的逐账号明细
  worlds/<id>_params.json
<id> = {sd02|sd03|sd04|sd06|sd015}_{variant}_r{rep}（档位标记见 calibrate.sd_tag；默认档 0.02）
"""
import argparse
import dataclasses
import json
import os
import pathlib
import time

import numpy as np

from riichiskill.sim import calibrate, evaluate, world

HOME = pathlib.Path(os.path.expanduser("~/riichiskill/sim"))
VARIANTS = {
    "base": {},
    "novol": dict(p_target=0.0, p_quit_prone=0.0),                    # 没有自愿停手，只有掉段出局
    "ret0": dict(p_return=0.0),                                       # 掉段出局后永不回来
    "quitstrong": dict(p_quit_prone=0.7, quit_hazard=0.10, p_target=0.2),   # 自愿停手更强
    # 升降段表的灵敏度（只改 rules.DAN_ROWS 里的数值，世界参数与种子同 base）：
    "pen50": dict(),        # 四位罚分 ×0.5（-67.5…-90）：掉段更少
    "pen150": dict(),       # 四位罚分 ×1.5（-202.5…-270）：掉段更多
    "start_hi": dict(),     # 各段起始点数 +300：掉段更少、升段更快
}
RULE_PATCH = {"pen50": ("pen", 0.5), "pen150": ("pen", 1.5), "start_hi": ("start", 300)}


def patch_rules(variant):
    """按变体名改 rules.DAN_ROWS（只在本进程内生效）。"""
    from riichiskill.sim import rules
    if variant in RULE_PATCH:
        kind, v = RULE_PATCH[variant]
        rows = []
        for dan, st, pr, pen in rules.DAN_ROWS:
            rows.append((dan, st, pr, pen * v) if kind == "pen" else (dan, st + v, pr, pen))
        rules.DAN_ROWS[:] = rows


def world_id(sd, variant, rep):
    return f"{calibrate.sd_tag(sd)}_{variant}_r{rep}"


def make_params(sd, variant, rep, accounts):
    seed = 20261204 + int(round(sd * 1000)) * 100 + rep * 7 + (0 if (variant == "base" or variant in RULE_PATCH) else 13)
    return world.WorldParams(n_accounts=accounts, rank_sd=sd, seed=seed, **VARIANTS[variant])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd", type=float, default=calibrate.DEFAULT_RANK_SD)
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--accounts", type=int, default=10_000)
    ap.add_argument("--no-opp", action="store_true")
    ap.add_argument("--uses", default="first,all")
    args = ap.parse_args()
    wid = world_id(args.sd, args.variant, args.rep)
    (HOME / "worlds").mkdir(parents=True, exist_ok=True)
    (HOME / "detail").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    patch_rules(args.variant)
    p = make_params(args.sd, args.variant, args.rep, args.accounts)
    w = world.generate_world(p)
    print(f"[{wid}] generated: {w.n_tables} tables, {int(w.n_games.sum())} account-games, {time.time() - t0:.1f}s", flush=True)
    w.save(HOME / "worlds" / f"{wid}.npz")
    (HOME / "worlds" / f"{wid}_params.json").write_text(p.to_json(), encoding="utf-8")
    for use in args.uses.split(","):
        t1 = time.time()
        det = evaluate.evaluate_world(w, use=use, with_opp=not args.no_opp)
        evaluate.save_detail(HOME / "detail" / f"{wid}_{use}.npz", det)
        print(f"[{wid}] detail {use}: {time.time() - t1:.1f}s", flush=True)
    print(f"[{wid}] done {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
