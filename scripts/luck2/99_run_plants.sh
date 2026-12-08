#!/bin/bash
# VAL-3a 植入错误对照（最终模型，main 评价期 2023 年前 20000 个对局）：
#   plant_none    同一批对局上的正常结果；
#   plant_badcnt  他家手牌当作未见牌（期望的权重里加上他家手牌）；
#   plant_sign    摸牌项符号取反；
#   plant_leak    摸牌网络看到下一次摸牌的信息（另训一个 draw_leak.pt：类别网络版，即 VAL-2 的做法——12 类网络，512×4，训练样本取 25%，
#                 类别分支的输入多 5 个“下一次摸牌”的特征；41_train3.py --cls-only --leak，训出的 nets/<LV>leak/main/draw_leak.pt 拷到 nets/<LV>/main/）。
#                 先试过“冻结的类别分支 + 候选头”版本（保存为 nets/L5/main/draw_leak_head.pt）：候选头只学到状态层面的平移，评价时没有报警，结果表见 results/luck_big/L5/plants_*_main_headleak.csv。
# 用法：LV=L5 FB=L4 STEPS="train apply" bash 99_run_plants.sh
#   LV = 最终模型所在的级（nets/<LV>/main/ 里要有 draw.pt；ind.pt、deal.pt 在那里没有时取自 FB 级）；摸牌网络的状态向量固定用 L3（类别网络不看它）；STEPS 默认全做。
#   最终模型含 DealNet3 配牌网络，评价用 2 个工作线程、节点批 2048（显存上限 2 GB 内）。
#   LV=L5 时 nets/L5/main/draw.pt 是 L5cb 的拷贝（见 progress/VAL-3a.txt）。
#   apply 步骤已存在的 corr/<LV>_plant_<名字>_2023.npz 会被跳过（断点续跑）；换了 draw_leak.pt 之后要先把旧的 plant_leak 结果文件移走。
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
LV=${LV:-L4}
FB=${FB:-}
STEPS=${STEPS:-"train apply"}
NETS="$HOME/riichiskill/runs/luck_big/nets"
if [[ " $STEPS " == *" train "* ]]; then
  if [ ! -f "$NETS/$LV/main/draw_leak.pt" ]; then
    bash $R 41_train3.py --level L2 --out-level ${LV}leak --set main --net draw --cls-only --leak --cls-width 512 --cls-depth 4 \
        --frac 0.25 --select mse --wd 1e-5 --drop 0 --ema 0 --max-epochs 40 --patience 3 --lr-patience 1 --lr 1e-3 --batch 8192
    mkdir -p "$NETS/$LV/main"
    cp "$NETS/${LV}leak/main/draw_leak.pt" "$NETS/$LV/main/draw_leak.pt"
    cp "$NETS/${LV}leak/main/draw_leak_curve.json" "$NETS/$LV/main/draw_leak_curve.json"
  fi
fi
if [[ " $STEPS " == *" apply "* ]]; then
  for P in none badcnt sign leak; do
    bash $R 51_apply3.py --level $LV --set main --pass eval --years 2023 --subset ${RS_PLANT_GAMES:-20000} --plant $P --tag ${LV}_plant_$P --draw-state L3 ${FB:+--fallback-level $FB} --workers ${PLANT_WORKERS:-2} --node-batch ${PLANT_NODE_BATCH:-2048}
  done
  bash $R 60_stats.py --level $LV --set main --plants --skip-main
fi
