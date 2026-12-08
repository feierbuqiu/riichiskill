#!/bin/bash
# VAL-3a 学习曲线（main）。摸牌网络 = 类别分支（VAL-2 式 12 类网络）+ 候选头；候选头在第 2、3 级的实测里几乎没有增益（见 progress/VAL-3a.txt），
# 所以曲线主体是类别分支本身（--cls-only，配方同第 1 级），再加几行带候选头的对照：
#   数据量  12.5% / 25% / 50% / 100% / 200%（类别分支 1024×6）：LCcb_d125、LCcb_d250、LCcb_d500；100% 是第 1 级的摸牌网络（L1cls）；200% 是第 5 级的 L5cb；
#   规模    类别分支 256×3 / 512×4 / 1024×6（可训练参数 15.8 万 / 84 万 / 535 万），两个数据量：25%（LCcb_s256、LCcb_s512、LCcb_d250）与 100%（LCcb_f256、LCcb_f512、L1cls）；
#           25% 数据上最大的网络最差（过拟合），所以 100% 数据的一组才是外推“参数量乘 4”的依据；
#   对照行  LC_h250 = 25% 数据的类别分支 + 候选头（中档，第 3 级的输入）；L2s = 第 2 级 main 从头训练的网络（类别分支 512×4 与候选头一起训练）。
#           第 2、3 级的网络（nets/L2、nets/L3）的子集评价在 99_run_sub.sh。
# 评价：全部在 main 评价期 2023 年的同一批对局上（前 SUBSET 局），β = 1，用 62_lc_stats.py 汇总、外推。
# 前提：L1（main）已训练；apply 步可分几次调用（网络还没有的跳过，结果已有的年份跳过）；对照行里的 L3、L2s 已训练。参数：STEPS=traincb|trainhead|apply|stats（默认 traincb trainhead apply stats；
# traincb = 类别分支 5 个网络，trainhead = 候选头对照行 LC_h250；“train”等于 traincb + trainhead）。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/luck2/recipe.sh
R=scripts/luck2/run.sh
SUBSET=${SUBSET:-60000}
STEPS=${STEPS:-"traincb trainhead apply stats"}
[[ " $STEPS " == *" train "* ]] && STEPS="traincb trainhead ${STEPS//train/}"
NETS="$HOME/riichiskill/runs/luck_big/nets"
CB_RECIPE="--select mse --wd 1e-5 --drop 0 --ema 0 --max-epochs 40 --patience 3 --lr-patience 1 --lr 1e-3 --batch 8192"
cbtrain() {   # cbtrain <标签> <数据量比例> <宽度> <层数>：只训练类别分支（配方同第 1 级）
  if [ ! -f "$NETS/$1/main/draw_curve.json" ]; then
    RS_GPU_FRACTION=${RS_GPU_FRACTION:-0.33} bash $R 41_train3.py --level L2 --out-level "$1" --set main --net draw --cls-only --cls-width "$3" --cls-depth "$4" \
        --frac "$2" $CB_RECIPE
  fi
}
headtrain() {   # headtrain <标签> <规模> <数据量比例> <类别分支标签>：冻结的类别分支 + 候选头
  if [ ! -f "$NETS/$1/main/draw_curve.json" ]; then
    RS_GPU_FRACTION=${RS_GPU_FRACTION:-0.33} bash $R 41_train3.py --level L3 --out-level "$1" --set main --net draw --size "$2" --frac "$3" \
        $(recipe_warm main "$4/main/cb.pt")
  fi
}
apply1() {   # apply1 <网络标签> <状态向量 L2|L3>：在 SUBSET 局上评价，结果标签 LC_<网络标签>；网络还没有就跳过（可以分几次调用）
  if [ ! -f "$NETS/$1/main/draw.pt" ]; then echo "apply1: $1 的网络还没有，跳过"; return 0; fi
  bash $R 51_apply3.py --level "$1" --set main --pass eval --years 2023 --subset $SUBSET --tag "LC_$1_main_eval" --fallback-level L1 --draw-state "$2" \
      --workers ${LC_WORKERS:-3} --node-batch 8192
}
if [[ " $STEPS " == *" traincb "* ]]; then
  [ -f "$NETS/L1cls/main/draw.pt" ] || bash $R 54_wrap_cls.py --src L1 --dst L1cls --sets main,rep
  cbtrain LCcb_d250 0.25 1024 6
  cbtrain LCcb_d125 0.125 1024 6
  cbtrain LCcb_s256 0.25 256 3
  cbtrain LCcb_s512 0.25 512 4
  cbtrain LCcb_d500 0.5 1024 6
  cbtrain LCcb_f256 1.0 256 3
  cbtrain LCcb_f512 1.0 512 4
fi
if [[ " $STEPS " == *" trainhead "* ]]; then
  headtrain LC_h250 medium 0.25 LCcb_d250
fi
if [[ " $STEPS " == *" apply "* ]]; then
  for T in LCcb_d125 LCcb_d250 LCcb_d500 LCcb_s256 LCcb_s512 LCcb_f256 LCcb_f512 L1cls; do apply1 $T L2; done
  apply1 LC_h250 L3
  apply1 L2s L2
  [ -f "$NETS/L5cb/main/draw.pt" ] && apply1 L5cb L2
fi
if [[ " $STEPS " == *" stats "* ]]; then
  DT="LCcb_d125:LC_LCcb_d125,LCcb_d250:LC_LCcb_d250,LCcb_d500:LC_LCcb_d500,L1cls:LC_L1cls"
  [ -f "$HOME/riichiskill/runs/luck_big/corr/LC_L5cb_main_eval_2023.npz" ] && DT="$DT,L5cb:LC_L5cb"
  bash $R 62_lc_stats.py --set main --data-tags "$DT" --size-tags LCcb_s256:LC_LCcb_s256,LCcb_s512:LC_LCcb_s512,LCcb_d250:LC_LCcb_d250 \
      --size100-tags LCcb_f256:LC_LCcb_f256,LCcb_f512:LC_LCcb_f512,L1cls:LC_L1cls \
      --extra-tags LC_h250:LC_LC_h250,L2s:LC_L2s,L2:LC_L2,L3:LC_L3 --years 2023
fi
