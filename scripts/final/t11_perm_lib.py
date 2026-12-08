# -*- coding: utf-8 -*-
"""T11-PERM 共用函数：论文表 11“赛前不可预测检验”各行的零分布对照。

做法（每一行都一样）：先用当时脚本自己的函数与数据构造复现论文里的 R² 与 z；
再把“赛前特征—修正项”的配对在账号之间打乱 N_DRAWS 次，每次用与观测值完全相同的折划分种子与算法重算 R² 与 z，得到零分布。

打乱方式（DESIGNS，四种都跑，只有第一种是主结果）：
  exchange_all        主结果。特征整体在全部账号之间换：账号 a 拿到账号 b 的特征，修正项 y、账号归属、局数、折划分都不动。
                      账号层特征（玉之间、王座之间，每个账号一个向量）：向量在账号之间随机排列（与 jade_final_sealed_unpred.py 同一做法）。
                      逐局特征（天凤，赛前均值、局数、段位、R 值随对局变化）：把账号的“有效行”（此前至少 20 局的各行）上的特征行整体换成另一个账号的有效行，
                      局数不等时比自己长就截成前 m_a 行、比自己短就在对方的有效行上循环；有效行掩码、y、折划分不动，所以检验的座位数与观测值相同。
  rowshuffle          交叉核对。特征不动，修正项 y 在全部（天凤：全部有效）座位之间逐局随机重排，账号层的结构全部打散。
  exchange_sizematched 敏感性（不作为零分布使用）。同 exchange_all，但只在“局数相近”的账号之间换（局数从小到大排好，每 GROUP 个账号一层，层内随机轮换，没有不动点）。
                      局数本身是运气的后果（运气差的账号很快离开），按局数配对会把“局数—修正项”的相关留在零分布里，使 z 偏向正。
  ycopy_all           只用于天凤，也不作为零分布使用（任务单里的第二种做法）。账号的 y 序列整体搬给另一个账号，比自己短就循环补足，比自己长就截断；
                      循环补足的行是同一批 y 的重复，约占一半以上，R² 的离散度被放大几十倍。
"""
from __future__ import annotations

import csv
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_TEST = os.environ.get("T11_TEST") == "1"           # 试跑：抽样次数由 T11_NDRAWS 给，结果与进度写到 RUN/test/，不碰正式文件
RUN = Path.home() / "riichiskill" / "ms" / "runs" / "t11_perm" / ("test" if _TEST else "")
OUT = (RUN / "out") if _TEST else (ROOT / "results" / "t11_perm")
PROG = (RUN / "progress_test.txt") if _TEST else (ROOT / "progress" / "T11-PERM.txt")

N_DRAWS = int(os.environ.get("T11_NDRAWS", "200")) if _TEST else 200
GROUP = 20          # matched 方式每一层的账号数
SEED_BASE = 20261208
DESIGNS = ("exchange_all", "rowshuffle", "exchange_sizematched", "ycopy_all")   # ycopy_all 只在天凤各行跑


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def note(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    PROG.parent.mkdir(parents=True, exist_ok=True)
    with open(PROG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------------------------------------
# 打乱
# ------------------------------------------------------------------------------------------------
def donors_all(n_acc: int, rng: np.random.Generator) -> np.ndarray:
    """donor[a] = 账号 a 拿到的是哪个账号的东西：全部账号之间的随机排列。"""
    return rng.permutation(n_acc)


def strata_of(n_acc: int, group: int = GROUP) -> np.ndarray:
    """排好序（按局数从小到大）的第 p 个账号属于第几层；最后一层不足 group//2 个账号时并入前一层。"""
    g = np.arange(n_acc) // group
    ng = int(g[-1]) + 1
    if ng > 1 and (n_acc - (ng - 1) * group) < max(2, group // 2):
        g[g == ng - 1] = ng - 2
    return g


def donors_matched(sizes: np.ndarray, rng: np.random.Generator, group: int = GROUP) -> np.ndarray:
    """局数相近的账号之间打乱：按局数排序后每 group 个账号一层，层内随机排成一圈，每个账号拿到圈里下一个账号的东西（无不动点）。"""
    n_acc = len(sizes)
    order = np.argsort(sizes, kind="stable")
    g = strata_of(n_acc, group)
    key = rng.random(n_acc)
    pos = np.lexsort((key, g))                      # 排序位置的一个排列：每一层内部顺序随机，层仍占原来那段下标
    last = np.flatnonzero(np.r_[g[1:] != g[:-1], True])
    first = np.r_[0, last[:-1] + 1]
    nxt = np.arange(n_acc) + 1
    nxt[last] = first
    donor_sorted = np.empty(n_acc, np.int64)
    donor_sorted[pos] = pos[nxt]
    donor = np.empty(n_acc, np.int64)
    donor[order] = order[donor_sorted]
    return donor


def draw_donors(design: str, sizes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """exchange_all / ycopy_all：全部账号之间的随机排列；exchange_sizematched：局数相近的账号之间。"""
    if design in ("exchange_all", "ycopy_all"):
        return donors_all(len(sizes), rng)
    if design == "exchange_sizematched":
        return donors_matched(sizes, rng)
    raise ValueError(design)


def donors_on_subset(n_valid: np.ndarray, rng: np.random.Generator, design: str) -> np.ndarray:
    """只在有有效行的账号（n_valid >= 1）之间换；没有有效行的账号 donor[a] = a（它们的行不被检验用到）。"""
    v = np.flatnonzero(n_valid >= 1)
    donor = np.arange(len(n_valid))
    donor[v] = v[draw_donors(design, n_valid[v], rng)]
    return donor


def block_index(off: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """逐行的取数下标：账号 a 的第 j 行取账号 donor[a] 的第 (j mod n_donor) 行（比自己长就截断，比自己短就循环）。"""
    n = np.diff(off)
    acc_of_row = np.repeat(np.arange(len(n)), n)
    j = np.arange(int(off[-1])) - off[:-1][acc_of_row]
    d = donor[acc_of_row]
    return off[:-1][d] + j % n[d]


def valid_block_index(off: np.ndarray, n_min: int, donor: np.ndarray) -> np.ndarray:
    """逐行取数下标，只动有效行（账号内第 n_min 行起，即此前至少 n_min 局）：账号 a 的第 n_min + t 行取账号 donor[a] 的第 n_min + (t mod m_donor) 行，
    m = 该账号的有效行数（donor 必须是有有效行的账号）。无效行取自己。"""
    n = np.diff(off)
    m = np.maximum(n - n_min, 0)
    acc_of_row = np.repeat(np.arange(len(n)), n)
    idx = np.arange(int(off[-1]))
    j = idx - off[:-1][acc_of_row]
    isv = j >= n_min
    a = acc_of_row[isv]
    d = donor[a]
    assert (m[d] >= 1).all()
    idx[isv] = off[:-1][d] + n_min + (j[isv] - n_min) % m[d]
    return idx


def selftest() -> None:
    rng = np.random.default_rng(1)
    sizes = np.r_[rng.integers(1, 50, 97), 400, 900, 3000]
    for _ in range(20):
        d = donors_matched(sizes, rng)
        assert sorted(d.tolist()) == list(range(len(sizes))), "matched 不是排列"
        assert not (d == np.arange(len(sizes))).any(), "matched 有不动点"
        order = np.argsort(sizes, kind="stable")
        rank = np.empty(len(sizes), np.int64)
        rank[order] = np.arange(len(sizes))
        g = strata_of(len(sizes))
        assert (g[rank] == g[rank[d]]).all(), "matched 跨层了"
        da = donors_all(len(sizes), rng)
        assert sorted(da.tolist()) == list(range(len(sizes)))
    off = np.r_[0, np.cumsum([3, 5, 2])]
    idx = block_index(off, np.array([1, 2, 0]))       # 账号 0（3 行）拿账号 1（5 行）的前 3 行；账号 1（5 行）拿账号 2（2 行）循环；账号 2（2 行）拿账号 0 的前 2 行
    assert idx.tolist() == [3, 4, 5, 8, 9, 8, 9, 8, 0, 1], idx.tolist()
    assert block_index(off, np.arange(3)).tolist() == list(range(10))
    off2 = np.r_[0, np.cumsum([4, 7, 2, 5])]            # n_min = 2：有效行数 m = 2, 5, 0, 3
    n_valid = np.maximum(np.diff(off2) - 2, 0)
    donor = np.array([1, 3, 2, 0])                       # 账号 2 没有有效行，donor[2] = 2
    idx2 = valid_block_index(off2, 2, donor)
    # 账号 0 的有效行（第 2、3 行）取账号 1 的有效行 0、1（全局行 6、7）；账号 1 的有效行 5 个取账号 3 的有效行（全局行 15、16、17）循环；账号 3 的有效行取账号 0 的有效行（全局行 2、3）循环
    assert idx2.tolist() == [0, 1, 6, 7,  4, 5, 15, 16, 17, 15, 16,  11, 12,  13, 14, 2, 3, 2], idx2.tolist()
    for _ in range(10):
        dd = donors_on_subset(n_valid, rng, "exchange_all")
        assert dd[2] == 2 and sorted(dd.tolist()) == [0, 1, 2, 3] and set(dd[[0, 1, 3]]) == {0, 1, 3}


# ------------------------------------------------------------------------------------------------
# 零分布的汇总与观测值的位置
# ------------------------------------------------------------------------------------------------
def null_summary(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q025=float(np.quantile(x, 0.025)), q975=float(np.quantile(x, 0.975)),
                min=float(x.min()), max=float(x.max()))


def position_of(obs: float, null) -> dict:
    """观测值在零分布里的位置：分位（小于的比例，相等的算一半）、两侧尾概率（含观测值本身，分母 n+1）、双侧经验 p = 2 × 较小的一侧（上限 1）、按零分布标准化的位置。"""
    null = np.asarray(null, dtype=np.float64)
    n = len(null)
    pct = float(((null < obs).sum() + 0.5 * (null == obs).sum()) / n)
    p_lo = float((1 + (null <= obs).sum()) / (n + 1))
    p_hi = float((1 + (null >= obs).sum()) / (n + 1))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    sd = float(null.std(ddof=1))
    return dict(pctile=pct, p_lower=p_lo, p_upper=p_hi, p_two=p_two, std_pos=float((obs - null.mean()) / sd) if sd > 0 else float("nan"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (float(f"{v:.7g}") if isinstance(v, float) else v) for k, v in r.items()})
