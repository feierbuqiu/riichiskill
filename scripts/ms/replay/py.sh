#!/bin/bash
# MS-2 的运行外壳：在 WSL 里用 riichiskill 环境运行一个 Python 脚本。
# 用法：bash py.sh <脚本路径> [参数...]
#   - Python 加 -I（隔离，不吃环境变量和当前目录）和 -B（不写 .pyc，免得往项目文件夹落缓存）
#   - Numba 的编译缓存放在 ~/riichiskill/ms/runs/ms2/.numba_cache
#   - 工作目录设在 ~/riichiskill/ms/runs/ms2（不在项目文件夹，也不在数据目录）
export NUMBA_CACHE_DIR=$HOME/riichiskill/ms/runs/ms2/.numba_cache
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$NUMBA_CACHE_DIR" $HOME/riichiskill/ms/replay $HOME/riichiskill/ms/runs/ms2
cd $HOME/riichiskill/ms/runs/ms2 || exit 1
exec $HOME/miniforge3/envs/riichiskill/bin/python -I -B "$@"
