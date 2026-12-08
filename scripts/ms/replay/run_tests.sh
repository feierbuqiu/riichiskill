#!/bin/bash
# MS-2 的测试：只跑 tests/ms/replay。用法：bash run_tests.sh [pytest 的其他参数]
# 工作目录在 ~/riichiskill/ms/runs/ms2（不是项目文件夹），Numba 缓存在 ~/riichiskill/ms/runs/ms2/.numba_cache，
# python 加 -I -B（隔离、不写 .pyc），pytest 加 -p no:cacheprovider（不写 .pytest_cache），所以项目文件夹里不会出现缓存或临时文件。
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export NUMBA_CACHE_DIR="$HOME/riichiskill/ms/runs/ms2/.numba_cache"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME/riichiskill/ms/runs/ms2" "$NUMBA_CACHE_DIR"
cd "$HOME/riichiskill/ms/runs/ms2" || exit 1
exec "$HOME/miniforge3/envs/riichiskill/bin/python" -I -B -m pytest -p no:cacheprovider --rootdir="$HOME/riichiskill/ms/runs/ms2" \
    "$PROJ/tests/ms/replay" "$@"
