#!/bin/bash
# VAL-3a 评价（推断、统计、导出、账号级检验）的顺序；实际执行时各步由会话里的小链脚本按这个依赖关系启动（每步用 gate.sh 的 gated 限制同时在显卡上的进程数 ≤ 3），
# 每一步产出的文件已存在就跳过，可以断点续跑。训练的顺序见 98_train_chain.sh。
#
#   第 0 级        99_run_L0.sh                    VAL-2 的原样重跑（main、rep，全量，含零假设孪生）。
#   第 1 级        99_run_L1.sh                    三个网络加宽加深（类别网络 12 类），全量评价、检验、导出、账号级。
#   第 1 级基线    99_run_sub.sh  LEVELS=L1cls     第 1 级的摸牌网络包成 37 种牌的形式（54_wrap_cls.py），在子集上评价；与第 2、3、4 级同一批对局。
#   第 2、3、4 级  99_run_sub.sh  LEVELS="L2 L3 L4"  评价期第一个年份（main 2023、rep 2021）的前 60,000 个对局（候选头网络的推断比类别网络慢约 6 倍）；
#                                                   验证对局只用来拟合 β。
#   第 4 级全量    99_run_L4F.sh                   第 4 级的指示牌与配牌网络在评价期全部对局上评价，摸牌项取第 1 级；检验、导出、账号级。
#   第 5 级        99_run_L5.sh   STEPS="train applyd merge stats"  第 5 级（main）：摸牌网络数据加倍（L5cb）；指示牌与配牌取验证集上最好的网络（53_merge.py 三路合成）。
#   植入错误       99_run_plants.sh STEPS="train apply"  最终模型上的四种植入（none / badcnt / sign / leak），main 2023 年前 20,000 个对局；
#                  leak 用类别网络版的 draw_leak.pt（41_train3.py --cls-only --leak，训练步骤见 99_run_plants.sh）。
#   学习曲线       99_run_LC.sh   STEPS="apply stats"  各点在 main 2023 年前 60,000 个对局上评价，62_lc_stats.py 汇总、外推。
#   汇总           63_paired.py（相邻两级的配对差）、64_val_gain.py（验证样本上各摸牌网络的 gain）、65_apply_stats.py（评价推断用时）、
#                  66_timing.sh（显卡空闲时的推断速度）、90_summary.py（交回报告用的表）。
# 删除：各级的 corr/*_val_*.npz 在统计、导出、账号级做完后可以删除（评价推断的用时记录在 65_apply_stats.py 的输出里）。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/luck2/gate.sh
export RS_GPU_FRACTION=${RS_GPU_FRACTION:-0.25}

bash scripts/luck2/99_run_L0.sh
bash scripts/luck2/99_run_L1.sh
LEVELS="L1cls L2 L3 L4" SETS="main rep" STEPS="val eval stats" SUB_WORKERS=3 gated bash scripts/luck2/99_run_sub.sh
SETS="main rep" STEPS="train apply stats" gated bash scripts/luck2/99_run_L4F.sh
STEPS="applyd merge stats" gated bash scripts/luck2/99_run_L5.sh
LV=L5 STEPS=apply gated bash scripts/luck2/99_run_plants.sh
STEPS="apply stats" LC_WORKERS=3 gated bash scripts/luck2/99_run_LC.sh
bash scripts/luck2/run.sh 65_apply_stats.py --levels L0,L1,L1cls,L2,L3,L4,L4F,L5
bash scripts/luck2/run.sh 90_summary.py --levels L0,L1,L1cls,L2,L3,L4,L4F,L5
