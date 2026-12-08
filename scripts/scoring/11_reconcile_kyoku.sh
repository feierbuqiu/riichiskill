#!/bin/bash
# CORE-2 第一部分验收：小局表与 hora、ryuukyoku、games 对账。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/11_reconcile_kyoku.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/kyoku_reconcile_output.txt"
