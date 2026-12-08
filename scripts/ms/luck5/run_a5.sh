#!/bin/bash
# MS-5 第一步：A 通道（王座之间 2019–2024、玉之间 A 2019–2020）装作旧格式的全量运行（交叉拟合：折 F 的网络评价折 1 − F 的对局）。
# 可从断点续跑（已有分片跳过）。用法：bash scripts/ms/luck5/run_a5.sh
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for F in 0 1; do
  bash "$HERE/run.sh" 10_apply.py --channel A --tag A5 --fold-job $F --shard 20000 --workers 6 || exit 1
done
