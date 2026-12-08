#!/bin/bash
# 第 0 级：原样重跑 VAL-2（luck2 里的拷贝，路径换到 runs/luck_big；G 值表与里宝表读 VAL-2 的输出）。每一步都能断点续做。
# 用法：bash scripts/luck2/99_run_L0.sh   （在 WSL 里）
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
bash $R 30_extract.py --years 2009-2022 --procs 4
for S in main rep; do
  bash $R 40_train.py --level L0 --set $S --net all --epochs 4
done
for S in main rep; do
  bash $R 50_apply.py --level L0 --set $S --pass val --workers 4
  bash $R 50_apply.py --level L0 --set $S --pass eval --null-twin --workers 4
done
for S in main rep; do
  bash $R 60_stats.py --level L0 --set $S
done
bash $R 70_export.py --level L0 --set both
