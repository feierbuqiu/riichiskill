#!/bin/bash
# VAL-3a 第 5 级（只做 main）：一项改进 = 摸牌网络的训练数据加倍（摸牌样本从 2% 加倍到 4%，pool + pool_x，约 3,730 万个样本）。
# 摸牌网络是类别分支（VAL-2 式 12 类网络，1024×6，与第 1 级同一规格）；学习曲线的数据量系列（12.5% / 25% / 50% / 100%）显示每加倍一次，摸牌项的
# 验证 gain 约增加 4%，所以最有希望的一项是把数据再加倍（理由与数字见 progress/VAL-3a.txt 与学习曲线表）。
# 配牌项、指示牌项取验证集上方差比最小的网络（68_val_nodes.py，验证对局 2009–2022 年，β=1，见 results/luck_big/summary/val_nodes_main.csv）：
# 配牌项 = 第 4 级的配牌网络（配方 B，验证 0.96775，第 1 级的网络 0.96974）→ L4dn_main；指示牌项 = 第 1 级的网络（0.99447，第 4 级的 0.99809）→ L1_main。
# 评价结果取自 <L5_DEAL_TAG>_<val|eval> 与 <L5_IND_TAG>_<val|eval>，与摸牌项用 53_merge.py 合成（三路合并）。
# 步骤：STEPS=pool|train|applyd|merge|stats（默认 train applyd merge stats；pool 在 pool_x 还没有时才需要；applyd = 只评价摸牌项）。
# 训练配方 L5_RECIPE 默认与第 1 级及学习曲线相同（均方误差、验证 mse 选模型）；L5_EXTRA 可加参数（例如 --loss direct --select gain）。
# 环境变量：L5_DEAL_TAG（默认 L4dn_main）、L5_IND_TAG（默认 L1_main）。
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
STEPS=${STEPS:-"train applyd merge stats"}
NETS="$HOME/riichiskill/runs/luck_big/nets"
S=main
L5_RECIPE=${L5_RECIPE:-"--select mse --wd 1e-5 --drop 0 --ema 0 --max-epochs 40 --patience 3 --lr-patience 1 --lr 1e-3 --batch 8192"}
L5_EXTRA=${L5_EXTRA:-""}
L5_DEAL_TAG=${L5_DEAL_TAG:-L4dn_main}
L5_IND_TAG=${L5_IND_TAG:-L1_main}
if [[ " $STEPS " == *" pool "* ]]; then
  bash $R 31_pool.py --extra --procs 2
fi
if [[ " $STEPS " == *" train "* ]]; then
  if [ ! -f "$NETS/L5cb/main/draw_curve.json" ]; then
    RS_GPU_FRACTION=${RS_GPU_FRACTION:-0.4} bash $R 41_train3.py --level L2 --out-level L5cb --set main --net draw --cls-only --cls-width 1024 --cls-depth 6 --frac 2 $L5_RECIPE $L5_EXTRA
  fi
fi
if [[ " $STEPS " == *" applyd "* ]]; then
  bash $R 51_apply3.py --level L5cb --set $S --pass val --cats draw --tag L5d_${S}_val --fallback-level L1 --draw-state L2 --workers 3 --node-batch 8192
  bash $R 51_apply3.py --level L5cb --set $S --pass eval --cats draw --tag L5d_${S}_eval --fallback-level L1 --draw-state L2 --null-twin --workers 3 --node-batch 8192
fi
if [[ " $STEPS " == *" merge "* ]]; then
  for P in val eval; do
    bash $R 53_merge.py --draw-tag L5d_${S}_$P --nodes-tag ${L5_DEAL_TAG}_$P --ind-tag ${L5_IND_TAG}_$P --out-tag L5_${S}_$P --set $S --pass $P
  done
fi
if [[ " $STEPS " == *" stats "* ]]; then
  bash $R 60_stats.py --level L5 --set main
  bash $R 70_export.py --level L5 --set main
  bash $R 80_account.py --level L5 --sets main
fi
