#!/bin/bash
# IND-4 的统一入口：v7_run.sh <脚本名（scripts/ms/ind/ 里的文件名）> [参数…]
# 每个进程的 BLAS 与 numba 线程都设为 1（任务单：进程不超过 4 个、内存不超过 5 GB）；不用显卡；日志追加到 ~/riichiskill/ms/runs/ind4/logs/<脚本名>.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=2
export CUDA_VISIBLE_DEVICES=""
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY=$HOME/miniforge3/envs/riichiskill/bin/python
LOGDIR=$HOME/riichiskill/ms/runs/ind4/logs
mkdir -p "$LOGDIR"
name="$1"; shift
tag="${V7_TAG:-}"
cd /tmp
"$PY" -I -B -u "$PROJ/scripts/ms/ind/$name" "$@" 2>&1 | tee -a "$LOGDIR/${name%.py}${tag}.log"
exit ${PIPESTATUS[0]}
