#!/bin/bash
# VAL-3a 第 2 级：摸牌项的候选由 12 类改成 37 种牌（每种牌各自的精确特征，按未见枚数精确加权求期望）；节点状态向量仍只用 ctx 的 80 个；
# 指示牌、配牌网络沿用第 1 级。网络 CandNet3 中档（躯干 768×3，候选头 256×2）+ 冻结的类别分支（第 1 级的摸牌网络 1024×6，热启动，见 recipe.sh）。
# 参数：STEPS=train|apply|stats（默认全做），SETS="main rep"。
# 注意：本脚本的 apply 与 stats 步是全量评价（评价期两年全部对局 + 零假设孪生，1 至 2.5 小时一级），实际没有用；第 2 级的评价是 99_run_sub.sh（评价期第一个年份的前 60,000 个对局），训练步（STEPS=train）照常使用。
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
    [ -f "$NETS/L2/$S/draw.pt" ] || bash $R 41_train3.py --level L2 --set $S --net draw --size $SIZE $(recipe_warm $S)
  done
fi
if [[ " $STEPS " == *" apply "* ]]; then
  for S in $SETS; do
    bash $R 51_apply3.py --level L2 --set $S --pass val --fallback-level L1 --workers 2 --node-batch 8192
    bash $R 51_apply3.py --level L2 --set $S --pass eval --fallback-level L1 --null-twin --workers 2 --node-batch 8192
  done
fi
if [[ " $STEPS " == *" stats "* ]]; then
  for S in $SETS; do bash $R 60_stats.py --level L2 --set $S; done
  bash $R 70_export.py --level L2 --set both
  bash $R 80_account.py --level L2
fi
