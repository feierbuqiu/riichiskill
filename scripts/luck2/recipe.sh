#!/bin/bash
# VAL-3a 第 2、3 级及其后各级共用的摸牌网络训练配方（由 25% 数据的试验与第 2 级 main 的从头训练定下，见 progress/VAL-3a.txt）。
# 被 99_run_L2.sh、99_run_L3.sh、99_run_LC.sh、99_run_plants.sh 引用；环境变量 RECIPE_COMMON 可整体覆盖共同部分。
#   --select gain      用验证样本上摸牌项的方差缩减量（β = 1）做提前停止与学习率衰减；
#   --wd 0.01 --drop 0.1   权重衰减与残差块里的 dropout；
#   --ema 0.999        参数的指数滑动平均（验证、选模型、保存的都是滑动平均后的参数）；
#   --max-epochs / --patience / --lr-patience   轮数上限与提前停止、学习率减半的等待轮数（热启动的头两轮不计入等待；头在 25% 数据的试验里 6 轮都没有改善，
#                       所以上限 8 轮、等待 2 轮，以节省显卡时间）。
# 类别分支（VAL-2 式的 12 类网络）用同一集合的第 1 级摸牌网络（1024×6）初始化并冻结（热启动）：整个网络在训练前就等于第 1 级的摸牌网络，
# 训练只更新候选头，所以第 2 级起的每个网络都不会比第 1 级差（训练前的起点也算最佳模型的候选）。
# 第 2 级 main 从头训练的类别分支（512×4）只到验证 gain 9.76e-4，低于第 1 级的 1.0017e-3（见 progress/VAL-3a.txt），所以不再从头训练类别分支。
RECIPE_COMMON=${RECIPE_COMMON:-"--select gain --wd 0.01 --drop 0.1 --ema 0.999 --max-epochs 8 --patience 2 --lr-patience 1 --lr 1e-3 --batch 8192"}
# recipe_warm <集合> [cb 目录]：热启动配方；cb 目录默认 L1（nets/L1/<集合>/draw.pt）；学习曲线用别的类别分支时给 nets 下的相对路径（如 LCcb_d250/main/cb.pt）
recipe_warm() {
  local cb=${2:-L1/$1/draw.pt}
  echo "$RECIPE_COMMON --cls-width 1024 --cls-depth 6 --cls-init $cb --cls-freeze"
}
