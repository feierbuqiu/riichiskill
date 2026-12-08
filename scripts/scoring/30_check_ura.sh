#!/bin/bash
# CORE-2 第三部分：全表里宝番数核对与里宝枚举抽样核对。用法：30_check_ura.sh [--years 2020] [--procs 6] [--no-sample]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/30_check_ura.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/ura_check_output.txt"
