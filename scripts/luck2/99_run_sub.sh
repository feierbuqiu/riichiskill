#!/bin/bash
# VAL-3a 第 2、3、4 级的“子集版”评价（候选头网络的评价推断比类别网络慢约 6 倍，两年全部对局 + 零假设孪生要 1 至 2.5 小时一级，所以只在评价期第一个年份的前
# 60,000 个对局上评价；基线是同一批对局上的 L1cls（第 1 级的类别网络按 37 种牌精确求期望，修正项与第 1 级相同到 fp16 误差）。
#   标签：验证通道 <级>_<集合>_val（验证年份见 VAL_YEARS，只用来拟合 β）；评价通道 LC_<级>_<集合>_eval（含零假设孪生）；第 4 级 = 第 3 级的摸牌项 + 第 4 级的配牌项（指示牌项取第 1 级的网络）。
#   统计：60_stats.py --prefix LC_ --eval-years <年> --val-years <年>（结果写在 results/luck_big/<级>/，subset_<集合>.json 说明范围），70_export.py --prefix LC_。
# 第 4 级的配牌网络（DealNet3）一个批次的激活 = 节点数 × 24 种分配 × 768，节点批 8192 时每个工作线程要 0.6 GB 以上，显存上限 2 GB 时曾经溢出，所以第 4 级的评价用节点批 2048、2 个工作线程。
# 用法：LEVELS="L2 L3 L4" SETS="main rep" STEPS="val eval stats" bash 99_run_sub.sh
#   LEVELS 里的 L1cls 只做基线的评价与统计（验证通道取第 1 级的 L1_<集合>_val）；STEPS 默认 val eval stats；每一步都跳过已有的结果文件，可断点续跑。
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
NETS="$HOME/riichiskill/runs/luck_big/nets"
LEVELS=${LEVELS:-"L2 L3 L4"}
SETS=${SETS:-"main rep"}
STEPS=${STEPS:-"val eval stats"}
SUBSET=${SUBSET:-60000}
W=${SUB_WORKERS:-3}
declare -A EY=([main]=2023 [rep]=2021)
declare -A VY=([main]=2020-2022 [rep]=2018-2020)
declare -A VYL=([main]=2020,2021,2022 [rep]=2018,2019,2020)
has() { [[ " $STEPS " == *" $1 "* ]]; }
for S in $SETS; do
  ey=${EY[$S]}
  vy=${VY[$S]}
  vyl=${VYL[$S]}
  for L in $LEVELS; do
    case $L in
      L1cls)
        if has eval; then
          bash $R 51_apply3.py --level L1cls --set $S --pass eval --years $ey --subset $SUBSET --tag LC_L1cls_${S}_eval --null-twin --fallback-level L1 --draw-state L2 --workers $W --node-batch 8192
        fi
        if has stats; then
          bash $R 60_stats.py --level L1cls --set $S --prefix LC_ --eval-years $ey --val-years $vy --val-tag L1_${S}_val
          bash $R 70_export.py --level L1cls --set $S --prefix LC_ --years $ey
        fi
        ;;
      L2|L3)
        if [ ! -f "$NETS/$L/$S/draw.pt" ]; then echo "$L $S：没有 draw.pt，跳过"; continue; fi
        DS=$([ $L = L2 ] && echo L2 || echo L3)
        if has val; then
          bash $R 51_apply3.py --level $L --set $S --pass val --years $vy --tag ${L}_${S}_val --fallback-level L1 --draw-state $DS --workers $W --node-batch 8192
        fi
        if has eval; then
          bash $R 51_apply3.py --level $L --set $S --pass eval --years $ey --subset $SUBSET --tag LC_${L}_${S}_eval --null-twin --fallback-level L1 --draw-state $DS --workers $W --node-batch 8192
        fi
        if has stats; then
          bash $R 60_stats.py --level $L --set $S --prefix LC_ --eval-years $ey --val-years $vy
          bash $R 70_export.py --level $L --set $S --prefix LC_ --years $ey
        fi
        ;;
      L4)
        # 第 4 级 = 第 3 级的摸牌项 + 第 4 级的配牌网络（配方 B，只算配牌节点）+ 第 1 级的指示牌网络（验证对局上第 4 级的指示牌网络不如第 1 级的，见 progress/VAL-3a.txt）
        if [ ! -f "$NETS/L4/$S/deal.pt" ] || [ ! -f "$NETS/L3/$S/draw.pt" ]; then echo "L4 $S：缺网络，跳过"; continue; fi
        cp -f "$NETS/L3/$S/draw.pt" "$NETS/L4/$S/draw.pt"
        cp -f "$NETS/L3/$S/draw_curve.json" "$NETS/L4/$S/draw_curve.json"
        if has val; then
          bash $R 51_apply3.py --level L4 --set $S --pass val --years $vy --tag L4dn_${S}_val --cats deal --fallback-level L1 --draw-state L3 --workers 2 --node-batch 2048
          bash $R 53_merge.py --draw-tag L3_${S}_val --nodes-tag L4dn_${S}_val --ind-tag L3_${S}_val --out-tag L4_${S}_val --set $S --pass val --years $vyl
        fi
        if has eval; then
          bash $R 51_apply3.py --level L4 --set $S --pass eval --years $ey --subset $SUBSET --tag LC_L4dn_${S}_eval --cats deal --fallback-level L1 --draw-state L3 --null-twin --workers 2 --node-batch 2048
          bash $R 53_merge.py --draw-tag LC_L3_${S}_eval --nodes-tag LC_L4dn_${S}_eval --ind-tag LC_L3_${S}_eval --out-tag LC_L4_${S}_eval --set $S --pass eval --years $ey
        fi
        if has stats; then
          bash $R 60_stats.py --level L4 --set $S --prefix LC_ --eval-years $ey --val-years $vy
          bash $R 70_export.py --level L4 --set $S --prefix LC_ --years $ey
        fi
        ;;
      *) echo "未知的级别 $L" ;;
    esac
  done
done
