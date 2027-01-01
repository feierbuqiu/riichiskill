#!/bin/bash
# 统一启动：run.sh <程序名> [参数…]
# D 是数据文件夹，默认 ~/riichilab：D/牌谱 放 12 月 13 日以后的日包，D/牌谱_更早 放以前的日包，D/官网每日榜 放每日榜单（2026-12-31.json 等）。中间结果写在 D/work，RiichiSkill 的程序读写都落在 D/work/home 里。
export P="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export RS="$(cd "$P/../.." && pwd)"; export D="${D:-$HOME/riichilab}"; W=$D/work; PY="${PYTHON:-python}"
export HOME=$W/${RUN_HOME:-home}; mkdir -p $W/log $W/numba $W/tmp $HOME/riichiskill "$D/论文/数据"; export NUMBA_CACHE_DIR=$W/numba TMPDIR=$W/tmp PYTHONDONTWRITEBYTECODE=1 RL_W=$W DATA4_PROGRESS=$W/log/DATA-4.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 POLARS_MAX_THREADS=2
cd $W; S="$1"; shift
exec $PY -B -X utf8 "$P/$S" "$@"
