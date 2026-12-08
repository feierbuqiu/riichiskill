#!/bin/bash
# VAL-3a 第 4 级的第一次训练（配方 A，只做 main）：指示牌与配牌网络用第 3 级的输入与更大的网络
# （指示牌：CandNet3 中档，输入为整个桌面，84 万参数；配牌：DealNet3，嵌入 192、宽 768、4 块，545 万参数）；学习率 1e-3，权重衰减 0.01，dropout 0.1，提前停止等待 3 轮。
# 结果（验证对局 2009–2022 年，β=1 的方差比，见 results/luck_big/summary/val_nodes_main.csv）：指示牌 0.99809（第 1 级的网络 0.99447），配牌 0.97070（第 1 级 0.96974）：
# 两个新网络都不如第 1 级的网络；配牌网络在第 6、7 轮出现损失尖峰后早停，所以配牌网络按配方 B（学习率 3e-4、参数滑动平均 0.999、等待 5 轮）重训，见 99_run_L4F.sh；
# 指示牌网络在第 10 轮后过拟合（训练损失继续下降、验证上升），没有再训练，L4F 与 L5 的指示牌项用第 1 级的网络（按验证集挑选）。
# 第 4 级的评价是 99_run_L4F.sh（全量，摸牌项取第 1 级）与 99_run_sub.sh（子集，摸牌项取第 3 级）。
# 参数：SETS="main"。
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
SETS=${SETS:-"main"}
NETS="$HOME/riichiskill/runs/luck_big/nets"
for S in $SETS; do
  if [ ! -f "$NETS/L4/$S/ind.pt" ] || [ ! -f "$NETS/L4/$S/deal_recipeA.pt" -a ! -f "$NETS/L4/$S/deal.pt" ]; then
    bash $R 41_train3.py --level L4 --set $S --net ind,deal --ind-size medium --deal-spec 192x768x4 --max-epochs 30 --patience 3 --lr 1e-3 --wd 0.01 --drop 0.1
  fi
done
