#!/bin/bash
# CORE-2 第四部分补充：早期规则的证据与分界日期。用法：42_transition_era_evidence.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
OUT="$ROOT/results/scoring_checks"
mkdir -p "$OUT"
"$P" -I -B "$ROOT/scripts/scoring/42_transition_era_evidence.py" --catalog ~/riichiskill/catalog --out-dir "$OUT" "$@" 2>&1 | tee "$OUT/transition_era_evidence_output.txt"
