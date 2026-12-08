#!/bin/bash
# IND-FINAL 的通用入口：final_run.sh <脚本路径（相对项目根目录）> [参数…]
# 与 v6_run.sh / v7_run.sh 同样的环境（线程都设为 1、不用显卡、python -I -B -u、cd /tmp），另设 NUMBA_CACHE_DIR；日志 ~/riichiskill/ms/runs/ind_final_state/logs/<脚本名>.log
# 用于不在 v6/v7 启动器管辖范围的脚本：scripts/checks/jade_clean_oot_exam.py、scripts/checks/audit_1207_lag.py、scripts/checks/record_average_check.py、final_90_throne_check.py 等。
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 POLARS_MAX_THREADS=2
export CUDA_VISIBLE_DEVICES=""
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$HOME/riichiskill/ms/runs/dec2/numba_cache}"
export IND3_NOPROGRESS=1 IND4_NOPROGRESS=1 IND2_NOPROGRESS=1
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY=$HOME/miniforge3/envs/riichiskill/bin/python
LOGDIR=$HOME/riichiskill/ms/runs/ind_final_state/logs
mkdir -p "$LOGDIR"
script="$1"; shift
name="$(basename "$script")"
cd /tmp
"$PY" -I -B -u "$PROJ/$script" "$@" 2>&1 | tee -a "$LOGDIR/${name%.*}.log"
exit ${PIPESTATUS[0]}
