#!/bin/bash
# MS-4 植入错误对照：雀魂 throne 2023 年前 60,000 个保留对局（三个 20,000 的分片）（与 A0 的第 0–2 分片同一批对局），同一条流水线算
#   P_norm（正常）、P_badcnt（他家手牌当作未见牌）、P_sign（摸牌项符号取反）、P_leak（摸牌网络看到下一次摸牌），
# 然后导出、汇总统计与检验（结果写到 results/ms4/plants/）。里宝项不受这三种植入影响，取 U0 的里宝文件。
# 用法：bash scripts/ms/luck/run_plants.sh [标签 ...]（缺省四个都做；已有的分片文件会跳过）
set -u
cd "$(dirname "$0")/../../.."
R="bash scripts/ms/luck/run.sh"
TAGS="${*:-P_norm P_badcnt P_sign P_leak}"
for tag in $TAGS; do
  case "$tag" in
    P_norm)   plant=none;   twin="--null-twin";;
    P_badcnt) plant=badcnt; twin="";;
    P_sign)   plant=sign;   twin="";;
    P_leak)   plant=leak;   twin="";;
    *) echo "未知标签 $tag"; exit 2;;
  esac
  $R 10_apply.py --tag "$tag" --rooms throne:2023 --max-games 60000 --shard 20000 --plant "$plant" $twin || exit 1
  $R 20_export.py --tag "$tag" --ura-tag U0 --rooms throne:2023 --max-games 60000 --force || exit 1
  $R 30_stats.py --tag "$tag" --ura-tag U0 --rooms throne:2023 --out-sub plants || exit 1
  $R 32_checks.py --suffix "$tag" --sub plants --quiet || exit 1
done
