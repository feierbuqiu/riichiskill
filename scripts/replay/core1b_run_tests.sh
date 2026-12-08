#!/bin/bash
# CORE-1b 第 8 步：把 tests/ 下每个模块的测试各跑一遍（不用显卡：CUDA_VISIBLE_DEVICES 置空，需要显卡的测试自己跳过；
# 最多 3 个 pytest 进程并行；每个进程内的数值库线程数设为 1）。
# 用法：bash scripts/replay/core1b_run_tests.sh <标签> [项目根目录]
#   标签        结果写在 ~/riichiskill/runs/core1b/tests_<标签>/：每个模块一个 .log 与 .xml（junit），summary.txt 汇总
#   项目根目录  默认是本脚本所在项目；改动前的那一遍用改动前的整份拷贝（~/riichiskill/runs/core1b/orig_project），
#               此时把它的 src 放在 PYTHONPATH 最前面，保证导入的是那份拷贝里的 riichiskill
# 不往项目文件夹里写任何东西（不写 .pytest_cache，不写 .pyc；测试的临时目录在结果目录里）。
set -uo pipefail
LABEL="${1:?用法：core1b_run_tests.sh <标签> [项目根目录]}"
ROOT="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
OUT="$HOME/riichiskill/runs/core1b/tests_${LABEL}"
PY="${RS_PYTHON:-$HOME/miniforge3/envs/riichiskill/bin/python}"
mkdir -p "$OUT/tmp"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 NUMBA_NUM_THREADS=1 POLARS_MAX_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$HOME/riichiskill/runs/core1b/numba_cache}"   # Numba 的编译缓存不写进项目文件夹
mkdir -p "$NUMBA_CACHE_DIR"
export PYTHONPATH="$ROOT/src"
cd "$ROOT"
{
  echo "标签 $LABEL，项目根目录 $ROOT，开始 $(date '+%F %T')"
  "$PY" -c "import riichiskill, sys; print('riichiskill 来自', riichiskill.__file__)"
} | tee "$OUT/summary.txt"

GROUPS_ALL="${RS_GROUPS:-account arena data decision feats hand luck luck2 ms/catalog ms/decision ms/replay replay scoring sim toy value wall}"   # RS_GROUPS 可只补跑某几个模块
run_one() {
  g="$1"
  name="${g//\//_}"
  if ! find "tests/$g" -maxdepth 1 -name 'test_*.py' 2>/dev/null | grep -q .; then
    echo "$g: 没有测试文件" >> "$OUT/summary.txt"
    return 0
  fi
  t0=$(date +%s)
  timeout 5400 "$PY" -B -m pytest "tests/$g" -q -p no:cacheprovider -rfEs --tb=short --durations=5 \
      --basetemp="$OUT/tmp/$name" --junitxml="$OUT/$name.xml" > "$OUT/$name.log" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "$g: 退出码 $rc，$((t1 - t0)) 秒，$(tail -n 1 "$OUT/$name.log")" >> "$OUT/summary.txt"
}
export -f run_one
export OUT PY
printf '%s\n' $GROUPS_ALL | xargs -P 3 -I{} bash -c 'run_one {}'
echo "结束 $(date '+%F %T')" >> "$OUT/summary.txt"
rm -rf "$OUT/tmp"
cat "$OUT/summary.txt"
