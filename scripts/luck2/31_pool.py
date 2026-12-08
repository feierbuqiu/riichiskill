"""VAL-3a 第 2 级起：抽取带完整桌面状态的训练样本池（摸牌、指示牌、配牌三类节点），每年一批文件。

用法：run.sh 31_pool.py [--years 2009-2022] [--draw-frac 0.02] [--ind-frac 0.25] [--deal-frac 0.25] [--procs 5] [--force] [--extra]
  --extra：只抽取摸牌样本的扩充（哈希值 h16 ∈ [1311, 2622) 的训练对局节点，即把摸牌样本从 2% 加倍到 4%），存到 pool_x/，
           与 pool/ 合起来是嵌套的 2 倍样本（41_train3.py --frac 2）；验证样本、指示牌与配牌样本不变。
输出：~/riichiskill/runs/luck_big/pool/（布局与字段见 src/riichiskill/luck2/pool.py）
抽样规则与 30_extract.py 相同；训练样本只含非验证集对局，验证样本只含验证集对局。每年写完一个 done_<年>.txt，已完成的年份跳过（断点续做）。
"""
import argparse
import multiprocessing as mp
import time

from riichiskill.luck2 import common as C
from riichiskill.luck2 import pool as PL


def year_task(job):
    year, df, inf, dlf, force, extra = job
    t0 = time.time()
    st = PL.write_year_extra(year, force=force) if extra else PL.write_year(year, df, inf, dlf, force)
    return year, st, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", default="2009-2022")
    ap.add_argument("--draw-frac", type=float, default=0.02)
    ap.add_argument("--ind-frac", type=float, default=0.25)
    ap.add_argument("--deal-frac", type=float, default=0.25)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.years.split("-")) if "-" in a.years else (int(a.years), int(a.years))
    years = list(range(lo, hi + 1))
    t0 = time.time()
    jobs = [(y, a.draw_frac, a.ind_frac, a.deal_frac, a.force, a.extra) for y in reversed(years)]
    with mp.get_context("fork").Pool(min(a.procs, 6)) as pool:
        for y, st, dt in pool.imap_unordered(year_task, jobs):
            C.note(f"pool {y}: {st} ({dt:.0f} s)", progress=False)
    if a.extra:
        C.note(f"31_pool --extra 完成：{years[0]}–{years[-1]}，摸牌样本扩充（h16 ∈ [1311, 2622)），用时 {time.time() - t0:.0f} 秒")
    else:
        C.note(f"31_pool 完成：{years[0]}–{years[-1]}，抽样率 摸牌 {a.draw_frac}、指示牌 {a.ind_frac}、配牌 {a.deal_frac}，用时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
