#!/bin/bash
# VAL-3a 第 4 级的全量评价（L4F）：
#   配牌项   第 4 级的配牌网络（DealNet3：嵌入 192、宽 768、4 块，输入为四家手牌特征 + ctx，545 万参数；配方 B = 学习率 3e-4、参数滑动平均 0.999、等待 5 轮），
#            只算配牌节点（用时很短），在评价期全部对局与验证对局上评价；
#   指示牌项 第 1 级的指示牌网络：第 4 级的指示牌网络（CandNet3 中档，输入整个桌面，84 万参数，配方 A）在验证对局上的方差比 0.99809，不如第 1 级的 0.99447
#            （68_val_nodes.py，results/luck_big/summary/val_nodes_main.csv），所以按验证集挑选第 1 级的网络；
#   摸牌项   第 1 级的评价结果（L1_<集合>_val / eval，类别网络 12 类）。
#   三项用 53_merge.py（三路合并）合成 L4F_<集合>_*，再做检验、导出、账号级。
# 为什么摸牌项取第 1 级：第 2、3 级的候选头在验证样本上只多出 0.13% / 0.20% 的 gain（见 progress/VAL-3a.txt），而候选头网络的评价推断比类别网络慢约 6 倍
# （两年全部对局 + 零假设孪生要 1 至 2.5 小时一级），所以带候选头的第 2、3、4 级只在评价期第一个年份的前 60,000 个对局上评价（99_run_sub.sh）；
# 全量评价的第 4 级用第 1 级的摸牌网络，第 5 级（99_run_L5.sh）把摸牌网络换成数据加倍的类别网络。
# 配牌网络一个批次的激活 = 节点数 × 24 种分配 × 768，节点批 8192 时每个工作线程要 0.6 GB 以上，显存上限 2 GB 时溢出，所以评价用节点批 2048、2 个工作线程。
# 参数：STEPS=train|apply|stats（默认全做），SETS="main rep"。
# main 的配牌网络当初以 --out-level L4d 训练（配方 B），做完后放进 nets/L4/main/（配方 A 的网络留在 deal_recipeA.pt）；这里的 train 步直接训练到 nets/L4/<集合>/。
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
SETS=${SETS:-"main rep"}
STEPS=${STEPS:-"train apply stats"}
NETS="$HOME/riichiskill/runs/luck_big/nets"
if [[ " $STEPS " == *" train "* ]]; then
  for S in $SETS; do
    if [ ! -f "$NETS/L4/$S/deal.pt" ]; then
      bash $R 41_train3.py --level L4 --set $S --net deal --deal-spec 192x768x4 --max-epochs 40 --patience 5 --lr-patience 1 --lr 3e-4 --wd 0.01 --drop 0.1 --ema 0.999
    fi
  done
fi
if [[ " $STEPS " == *" apply "* ]]; then
  for S in $SETS; do
    # 51_apply3.py 要从第 4 级的网络目录读入 draw.pt（读入但不用）：放第 3 级的拷贝，没有就放第 1 级类别网络的拷贝
    mkdir -p "$NETS/L4/$S"
    if [ -f "$NETS/L3/$S/draw.pt" ]; then cp -f "$NETS/L3/$S/draw.pt" "$NETS/L4/$S/draw.pt"; cp -f "$NETS/L3/$S/draw_curve.json" "$NETS/L4/$S/draw_curve.json";
    else cp -f "$NETS/L1cls/$S/draw.pt" "$NETS/L4/$S/draw.pt"; fi
    bash $R 51_apply3.py --level L4 --set $S --pass val --tag L4dn_${S}_val --cats deal --fallback-level L1 --draw-state L3 --workers 2 --node-batch 2048
    bash $R 51_apply3.py --level L4 --set $S --pass eval --tag L4dn_${S}_eval --cats deal --fallback-level L1 --draw-state L3 --null-twin --workers 2 --node-batch 2048
    bash $R 53_merge.py --draw-tag L1_${S}_val --nodes-tag L4dn_${S}_val --ind-tag L1_${S}_val --out-tag L4F_${S}_val --set $S --pass val
    bash $R 53_merge.py --draw-tag L1_${S}_eval --nodes-tag L4dn_${S}_eval --ind-tag L1_${S}_eval --out-tag L4F_${S}_eval --set $S --pass eval
  done
fi
if [[ " $STEPS " == *" stats "* ]]; then
  for S in $SETS; do
    bash $R 60_stats.py --level L4F --set $S
    bash $R 70_export.py --level L4F --set $S
  done
  bash $R 80_account.py --level L4F --sets ${SETS// /,}
fi
