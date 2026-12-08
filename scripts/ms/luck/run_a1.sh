#!/bin/bash
# MS-4 第二步全量（A1）：交叉拟合的微调网络（FT2，折 f 上训练的三个网络）+ 素点头（PTS1，挂在同一折的微调躯干上）
# 用在另一折的对局上；两折的分片并起来导出 A1_<房间>_<年份>.parquet（含 <类>_pts 列），再做方差比、检验、完整得分、与第一步的比较、账号层。
# 可从断点续跑：已有的分片、导出表、网络文件都会跳过（--force 才重做）。用法：bash scripts/ms/luck/run_a1.sh [阶段…]
# 阶段：heads apply export stats score account；缺省全做。
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN="$HOME/riichiskill/ms/runs/ms4"
run() { bash "$HERE/run.sh" "$@"; }
STAGES="${*:-heads apply export stats score account}"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has heads; then
  for F in 0 1; do
    if [ ! -f "$RUN/nets/PTS1/f$F/deal_pts.pt" ]; then
      run 41_ptshead.py --tag PTS1 --fold $F --body FT2 || exit 1
    fi
  done
fi
if has apply; then
  for F in 0 1; do
    G=$((1 - F))                                  # 折 F 上训练的网络用在折 G 的对局上
    N="$RUN/nets/FT2/f$F"
    run 10_apply.py --tag A1f$F --only-fold $G --null-twin --draw-path "$N/draw.pt" --ind-path "$N/ind.pt" --deal-path "$N/deal.pt" \
        --pts-dir "$RUN/nets/PTS1/f$F" || exit 1
  done
fi
if has export; then
  run 20_export.py --tag A1 --apply-tags A1f0,A1f1 --ura-tag U1 || exit 1
fi
if has stats; then
  run 30_stats.py --tag A1 --ura-tag U1 --apply-tags A1f0,A1f1 || exit 1
  run 32_checks.py --suffix A1 || exit 1
fi
if has score; then
  run 34_fullscore.py --tag A1 || exit 1
  run 35_compare.py --new A1 --base A0 || exit 1
fi
if has account; then
  run 50_account.py --tag A1 || exit 1
fi
