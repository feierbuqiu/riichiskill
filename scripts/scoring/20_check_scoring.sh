#!/bin/bash
# CORE-2 第二部分：点数重算核对。用法：20_check_scoring.sh [--years 2020] [--procs 6]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/20_check_scoring.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/scoring_check_output.txt"
