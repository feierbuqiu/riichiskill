#!/bin/bash
# MS-5 的统一启动器。用法：run.sh <脚本名.py> [参数…]
# 数值库线程数设为 1（多进程并行由脚本自己控制，合计不超过 14 个进程）；日志追加到 ~/riichiskill/ms/runs/ms5/logs/<脚本名>.log。
# Numba 编译缓存与所有临时文件放在 ~/riichiskill/ms/runs/ms5/ 之下，不落进项目文件夹。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
RUN="$HOME/riichiskill/ms/runs/ms5"
mkdir -p "$RUN/logs" "$RUN/numba_cache" "$RUN/tmp"
export NUMBA_CACHE_DIR="$RUN/numba_cache"
export TMPDIR="$RUN/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 POLARS_MAX_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export HYPOTHESIS_STORAGE_DIRECTORY="$RUN/hypo"
P="${RS_PYTHON:-$HOME/miniforge3/envs/riichiskill/bin/python}"
S="$1"; shift
cd "$ROOT"
"$P" -I -B "$ROOT/scripts/ms/luck5/$S" "$@" 2>&1 | tee -a "$RUN/logs/${S%.py}.log"
exit "${PIPESTATUS[0]}"
