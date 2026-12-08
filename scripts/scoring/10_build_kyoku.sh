#!/bin/bash
# CORE-2：建小局表。用法：10_build_kyoku.sh [--years 2020] [--limit 500] ...（参数原样传给 10_build_kyoku.py）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
LOGDIR=~/riichiskill/catalog/_logs
mkdir -p "$LOGDIR"
"$P" -I -B "$ROOT/scripts/scoring/10_build_kyoku.py" --db-dir ~/riichiskill/db --catalog ~/riichiskill/catalog "$@" 2>&1 | tee -a "$LOGDIR/core2_kyoku.log"
