#!/bin/bash
# VAL-3a 第 1 级：特征不变（VAL-2 的 ctx 80 + 12 类候选），三个网络加宽加深，带学习率衰减与提前停止训练；之后评价、统计、导出、账号级检验。
# 前提：30_extract.py 已产出 samples/（第 0 级链已做）。
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
for S in main rep; do
  bash $R 40_train.py --level L1 --set $S --net all --cfg draw=1024x6,ind=512x4,deal=512x4 --sched plateau \
       --max-epochs 40 --patience 3 --lr 1e-3 --batch 8192
done
for S in main rep; do
  bash $R 50_apply.py --level L1 --set $S --pass val --workers 4 --half
  bash $R 50_apply.py --level L1 --set $S --pass eval --null-twin --workers 4 --half
done
for S in main rep; do bash $R 60_stats.py --level L1 --set $S; done
bash $R 70_export.py --level L1 --set both
bash $R 80_account.py --level L1
