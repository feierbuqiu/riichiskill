#!/bin/bash
# MS-5 第二步：B 通道（玉之间旧格式，2019–2024 共 2,268,544 个保留对局）全量。可断点续跑（已有分片跳过）。
# 先做第一档（负责人指定的 4 个账号与至少 201 个半庄的账号参与的对局），再第二档，最后其余。
# 折号为 G 的对局用折 1 − G 上训练的网络（与 A 通道同一规则；B 的对局两折的网络都没见过）。
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
for T in ${TIERS:-p1 p2 p3}; do
  bash "$HERE/run.sh" 10_apply.py --channel B --tag B5 --tier $T --net-fold both --years 2019-2024 --shard 40000 --workers 6 || exit 1
done
