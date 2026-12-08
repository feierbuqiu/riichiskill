#!/bin/bash
# T11-PERM 重跑入口。用法：t11_perm_run.sh [th | ms | extras | synth | aux | seedavg | collect | all]（默认 all，按顺序跑）。
# 单进程，BLAS 线程 3；内存峰值：玉之间数据构造时约 3 GB，其余阶段不到 2 GB。耗时：th 约 7 分钟，ms 约 20 分钟，extras 约 15 分钟，synth 约 5 分钟，aux 约 3 分钟。结果 JSON 与抽样在 ~/riichiskill/ms/runs/t11_perm/，汇总表在 results/t11_perm/。
set -e
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export NUMBA_CACHE_DIR=$HOME/riichiskill/ms/runs/dec2/numba_cache
export PYTHONDONTWRITEBYTECODE=1      # 用 importlib 载入冻结脚本时不要在 scripts/ 下写 .pyc
PY=$HOME/miniforge3/envs/riichiskill/bin/python
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/final"
cd "$HOME"
stage="${1:-all}"
if [ "$stage" = "th" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_th.py"; fi
if [ "$stage" = "ms" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_ms.py"; fi
if [ "$stage" = "extras" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_th.py" --extras; fi
if [ "$stage" = "synth" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_synth.py"; fi
if [ "$stage" = "aux" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_sizeeffect.py"; "$PY" "$HERE/t11_perm_splitseed.py"; fi
if [ "$stage" = "seedavg" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_seedavg.py" --group all --collect; fi      # 种子平均的零分布，约 8 分钟；依赖 th、ms 两个阶段已出的主表结果
if [ "$stage" = "collect" ] || [ "$stage" = "all" ]; then "$PY" "$HERE/t11_perm_collect.py"; fi
