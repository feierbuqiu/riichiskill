#!/bin/bash
# CORE-2 第二部分补充：每条采用的点数规则换成备选规则后会不一致的行数。用法：21_scoring_alternatives.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/21_scoring_alternatives.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/scoring_rule_alternatives_output.txt"
