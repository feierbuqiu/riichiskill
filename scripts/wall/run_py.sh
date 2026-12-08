#!/bin/bash
# 通用启动器：在 WSL 里用 riichiskill 环境运行 scripts/wall 下的一个脚本。  用法：run_py.sh <脚本名> [参数…]
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
S="$1"; shift
exec ~/miniforge3/envs/riichiskill/bin/python "scripts/wall/$S" "$@"
