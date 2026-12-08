#!/bin/bash
# VAL-3a 第 3 级：在第 2 级的候选之上，节点状态向量加入整个桌面（四家手牌计数、副露、牌河、立直巡目、点数、宝牌指示牌……共 888 维）与
# 依赖牌河的候选特征；指示牌、配牌网络沿用第 1 级；类别分支同第 2 级（第 1 级摸牌网络，冻结）。
# 参数：STEPS=train|apply|stats（默认全做），SETS="main rep"。
# 注意：本脚本的 apply 与 stats 步是全量评价（评价期两年全部对局 + 零假设孪生，1 至 2.5 小时一级），实际没有用；第 3 级的评价是 99_run_sub.sh（评价期第一个年份的前 60,000 个对局），训练步（STEPS=train）照常使用。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/luck2/recipe.sh
R=scripts/luck2/run.sh
SIZE=${SIZE:-medium}
SETS=${SETS:-"main rep"}
STEPS=${STEPS:-"train apply stats"}
NETS="$HOME/riichiskill/runs/luck_big/nets"
if [[ " $STEPS " == *" train "* ]]; then
  for S in $SETS; do
    [ -f "$NETS/L3/$S/draw.pt" ] || bash $R 41_train3.py --level L3 --set $S --net draw --size $SIZE $(recipe_warm $S)
  done
fi
if [[ " $STEPS " == *" apply "* ]]; then
  for S in $SETS; do
    bash $R 51_apply3.py --level L3 --set $S --pass val --fallback-level L1 --workers 2 --node-batch 8192
    bash $R 51_apply3.py --level L3 --set $S --pass eval --fallback-level L1 --null-twin --workers 2 --node-batch 8192
  done
fi
if [[ " $STEPS " == *" stats "* ]]; then
  for S in $SETS; do bash $R 60_stats.py --level L3 --set $S; done
  bash $R 70_export.py --level L3 --set both
  bash $R 80_account.py --level L3
fi
