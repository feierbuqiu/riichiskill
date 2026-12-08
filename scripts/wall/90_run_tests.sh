#!/bin/bash
# 只跑 CORE-6 自己的测试（tests/wall）。在 WSL 里执行。
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
~/miniforge3/envs/riichiskill/bin/python -m pytest tests/wall -x -q -p no:cacheprovider "$@" 2>&1 | tail -40
