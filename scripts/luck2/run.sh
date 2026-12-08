#!/bin/bash
# VAL-3a 的统一启动器。用法：run.sh <脚本名.py> [参数…]
# 数值库线程数设为 1（多进程并行由脚本自己控制，合计不超过 6 个进程）；日志追加到 ~/riichiskill/runs/luck_big/logs/<脚本名>.log。
# Numba 编译缓存与所有临时文件放在 ~/riichiskill/runs/luck_big/ 之下，不落进项目文件夹。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIG="$HOME/riichiskill/runs/luck_big"
mkdir -p "$BIG/logs" "$BIG/.numba_cache" "$BIG/tmp"
export NUMBA_CACHE_DIR="$BIG/.numba_cache"
export TMPDIR="$BIG/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 POLARS_MAX_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
P="${RS_PYTHON:-$HOME/miniforge3/envs/riichiskill/bin/python}"
S="$1"; shift
cd "$ROOT"
"$P" -I -B "$ROOT/scripts/luck2/$S" "$@" 2>&1 | tee -a "$BIG/logs/${S%.py}.log"
exit "${PIPESTATUS[0]}"
