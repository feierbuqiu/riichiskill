#!/bin/bash
# MS-5 第一步的植入错误三与四（A 通道，交叉拟合）。可断点续跑（已有分片跳过）。
#   P3：他家手牌当作未见牌（只算摸牌节点；王座之间 2022 年每折 60000 个对局）
#   P4：开杠之后的节点照算（旧格式：内核看不到杠宝牌指示牌；只算开杠之后的摸牌节点；A 通道全部对局）
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for F in 0 1; do
  bash "$HERE/run.sh" 10_apply.py --channel A --tag P3 --fold-job $F --rooms throne:2022 --max-games 60000 --shard 30000 --plant badcnt --node-batch 8192 --workers 6 || exit 1
done
for F in 0 1; do
  bash "$HERE/run.sh" 10_apply.py --channel A --tag P4 --fold-job $F --mask-dora --only-after-kan --shard 40000 --workers 10 || exit 1
done
