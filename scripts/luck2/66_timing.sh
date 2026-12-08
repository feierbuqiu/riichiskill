#!/bin/bash
# VAL-3a 评价推断速度（显卡没有别的任务时测）：同一批对局（main 评价期 2023 年的前 3,000 个对局，约 150 万个摸牌节点），各级的评价网络依次评价，
# 3 个工作线程（与正式评价相同）；每个网络只测一次，结果标签 TIME_<名字>_main_eval，用时与节点数从结果文件里读，写成 results/luck_big/summary/timing.csv。
# 用法：bash 66_timing.sh   （跑完后删掉 TIME_ 开头的结果文件）
set -euo pipefail
cd "$(dirname "$0")/../.."
R=scripts/luck2/run.sh
N=${TIMING_GAMES:-3000}
W=3
bash $R 50_apply.py --level L0 --set main --pass eval --years 2023 --subset $N --tag TIME_L0_main_eval --workers $W
bash $R 50_apply.py --level L1 --set main --pass eval --years 2023 --subset $N --tag TIME_L1_main_eval --workers $W --half
bash $R 51_apply3.py --level L1cls --set main --pass eval --years 2023 --subset $N --tag TIME_L1cls_main_eval --fallback-level L1 --draw-state L2 --workers $W --node-batch 8192
bash $R 51_apply3.py --level L5cb --set main --pass eval --years 2023 --subset $N --tag TIME_L5cb_main_eval --fallback-level L1 --draw-state L2 --workers $W --node-batch 8192 || true
bash $R 51_apply3.py --level L2 --set main --pass eval --years 2023 --subset $N --tag TIME_L2_main_eval --fallback-level L1 --draw-state L2 --workers $W --node-batch 8192
bash $R 51_apply3.py --level L3 --set main --pass eval --years 2023 --subset $N --tag TIME_L3_main_eval --fallback-level L1 --draw-state L3 --workers $W --node-batch 8192
bash $R 51_apply3.py --level L4 --set main --pass eval --years 2023 --subset $N --tag TIME_L4d_main_eval --cats deal --fallback-level L1 --draw-state L3 --workers 2 --node-batch 2048 || true
bash $R 66_timing_collect.py
