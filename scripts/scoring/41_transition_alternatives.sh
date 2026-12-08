#!/bin/bash
# CORE-2 第四部分补充：终局与连庄规则逐条换成备选规则后的不一致数。用法：41_transition_alternatives.sh [--procs 5] [--only no_era,bust_below_1]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/41_transition_alternatives.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/transition_alternatives_output.txt"
