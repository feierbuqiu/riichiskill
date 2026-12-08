#!/bin/bash
# CORE-2：只跑本模块的测试。用法：90_run_tests.sh [pytest 参数]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
P=~/miniforge3/envs/riichiskill/bin/python
cd "$ROOT"
"$P" -I -B -m pytest tests/scoring -q -p no:cacheprovider "$@" 2>&1 | tee "$ROOT/results/scoring_checks/pytest_output.txt"
