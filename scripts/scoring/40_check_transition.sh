#!/bin/bash
# CORE-2 第四部分：小局转移函数全量核对。用法：40_check_transition.sh [--years 2020] [--procs 6]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/40_check_transition.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/transition_check_output.txt"
