#!/bin/bash
# VAL-3a 显卡训练的顺序（实际执行时各步由会话里的小链脚本按这个依赖关系启动，每步都用 gated（gate.sh）限制同时在显卡上的进程数 ≤ 3，
# 每个训练进程各设显存上限 RS_GPU_FRACTION）。每一步都是“网络文件已存在就跳过”，可以断点续跑。
#
#   0. 第 0、1 级（99_run_L0.sh、99_run_L1.sh）：40_train.py，VAL-2 式 12 类网络（第 1 级加宽加深、学习率衰减 + 提前停止）。
#   1. 摸牌样本池：31_pool.py（pool），31_pool.py --extra（pool_x，第 5 级的数据加倍）。
#   2. 第 2、3 级的候选头（main）：99_run_L2.sh / 99_run_L3.sh 的 train 步（冻结第 1 级类别分支 + 候选头，配方见 recipe.sh）。
#   3. 学习曲线（main）：99_run_LC.sh 的 traincb 步（类别分支 12.5% / 25% / 50% 数据、25% 数据的 256×3 与 512×4、100% 数据的 256×3 与 512×4）
#      与 trainhead 步（25% 数据的候选头对照 LC_h250）。
#   4. 第 5 级（main）：99_run_L5.sh 的 train 步（类别分支 1024×6，2 倍数据，约 3,730 万个样本）。
#   5. 第 4 级的指示牌与配牌网络（两个集合）：99_run_L4F.sh 的 train 步（与 99_run_L4.sh 的 train 步相同）。
#   6. （没有执行）rep 的第 2、3 级候选头：99_run_L2.sh / 99_run_L3.sh 的 train 步。rep 的第 2 级头训到第 2 轮时验证 gain 9.711e-4（起点 9.707e-4），与 main 上 +0.13% 同量级；
#      为把显卡训练用时控制在 8 小时内，rep 只做第 0、1、4 级（第 4 级全量 = 第 1 级的摸牌与指示牌网络 + 第 4 级的配牌网络）。
#   7. 泄漏网络（植入错误对照，类别网络版 512×4、25% 数据）：99_run_plants.sh 的 train 步。
# 台账（各进程的轮次用时之和 / 并集）由会话里的 ledger 脚本从 logs/40_train.log、41_train3.log 的 epoch 行统计，数字写在 progress/VAL-3a.txt 与交回报告里。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/luck2/gate.sh
export RS_GPU_FRACTION=${RS_GPU_FRACTION:-0.25}
R=scripts/luck2/run.sh

bash scripts/luck2/99_run_L1.sh                                        # 第 0 级（99_run_L0.sh）先做过；这里的 L1 含评价，只列出训练部分的依赖
bash $R 31_pool.py
STEPS=pool bash scripts/luck2/99_run_L5.sh                             # pool_x

SETS=main STEPS=train gated bash scripts/luck2/99_run_L2.sh
SETS=main STEPS=train gated bash scripts/luck2/99_run_L3.sh
STEPS="traincb trainhead" gated bash scripts/luck2/99_run_LC.sh
STEPS=train gated bash scripts/luck2/99_run_L5.sh
STEPS=train gated bash scripts/luck2/99_run_L4F.sh
LV=L5 STEPS=train gated bash scripts/luck2/99_run_plants.sh
