#!/bin/bash
# MS-5 第一步的植入错误三与四，第二轮：加上零假设孪生与节点格子检验（--with-cells），覆盖第一轮的 P3、P4 分片（--force）。线程数取 3，与 B 通道的全量运行同时跑。
#   P3：他家手牌当作未见牌（只算摸牌节点；王座之间 2022 年每折 60000 个对局）
#   P4：开杠之后的节点照算（旧格式：内核看不到杠宝牌指示牌；只算开杠之后的摸牌节点；格子也取这些节点）
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${PLANT_WORKERS:-3}"
for F in 0 1; do
  bash "$HERE/run.sh" 10_apply.py --channel A --tag P3 --fold-job $F --rooms throne:2022 --max-games 60000 --shard 30000 --plant badcnt --with-cells --node-batch 8192 --workers $W --force || exit 1
done
for F in 0 1; do
  bash "$HERE/run.sh" 10_apply.py --channel A --tag P4 --fold-job $F --mask-dora --only-after-kan --with-cells --shard 40000 --workers $W --force || exit 1
done
