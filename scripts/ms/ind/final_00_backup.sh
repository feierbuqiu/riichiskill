#!/bin/bash
# IND-FINAL 第 0 步：改写任何玉之间文件之前的完整备份与王座之间校验和基线。
#   WSL 一侧：~/riichiskill/ms/runs/{ind1,ind3,ind4}（全部，含两个房间；约 1.3 GB）→ ~/riichiskill/ms/runs/backup_pre_final_<YYYYMMDD_HHMM>/
#             备份前对原件逐文件算 SHA-256（MANIFEST_SHA256_before.txt），复制后在备份里核对一遍，再写 DONE.txt。
#             这份清单同时是“王座之间产物逐字节不变”的基线（见 final_90_throne_check.py）。
#   项目一侧：results/{ind1,ind2,ind3,ind4,sealed_ms} 与全部会被改的代码（src/riichiskill/ms/ind、scripts/ms/ind、scripts/checks、tests/ms/ind）
#             → results/ind_backup_trunc/
# 已有带 DONE.txt 的备份时不重做、不覆盖（需要重做请先手工处理）。
# 用法：bash scripts/ms/ind/final_00_backup.sh
set -euo pipefail
RUNS="$HOME/riichiskill/ms/runs"
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXIST=$(ls -d "$RUNS"/backup_pre_final_*/DONE.txt 2>/dev/null | head -1 || true)
if [ -n "$EXIST" ]; then
  echo "[backup] 已有完整备份：$(dirname "$EXIST")，保持不动"
  exit 0
fi
T=$(date +%Y%m%d_%H%M)
BK="$RUNS/backup_pre_final_$T"
mkdir -p "$BK"
echo "[backup] 目标 $BK"
cd "$RUNS"
find ind1 ind3 ind4 -type f -print0 | sort -z | xargs -0 sha256sum > "$BK/MANIFEST_SHA256_before.txt"
echo "[backup] 原件校验和已算：$(wc -l < "$BK/MANIFEST_SHA256_before.txt") 个文件"
cp -a ind1 ind3 ind4 "$BK/"
(cd "$BK" && sha256sum -c --quiet MANIFEST_SHA256_before.txt) && echo "[backup] 备份与原件逐文件校验和一致"
du -sh "$BK" | tee "$BK/SIZE.txt"
date "+%Y-%m-%d %H:%M:%S" > "$BK/DONE.txt"

# 项目一侧
PB="$PROJ/results/ind_backup_trunc"
if [ ! -f "$PB/DONE.txt" ]; then
  mkdir -p "$PB/results" "$PB/code_orig/src/riichiskill/ms" "$PB/code_orig/scripts/ms" "$PB/code_orig/scripts" "$PB/code_orig/tests/ms"
  for d in ind1 ind2 ind3 ind4 sealed_ms; do cp -a "$PROJ/results/$d" "$PB/results/"; done
  cp -a "$PROJ/src/riichiskill/ms/ind" "$PB/code_orig/src/riichiskill/ms/"
  cp -a "$PROJ/scripts/ms/ind" "$PB/code_orig/scripts/ms/"
  cp -a "$PROJ/scripts/checks" "$PB/code_orig/scripts/"
  cp -a "$PROJ/tests/ms/ind" "$PB/code_orig/tests/ms/"
  find "$PB" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  (cd "$PB" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$BK/MANIFEST_SHA256_project_backup.txt"
  date "+%Y-%m-%d %H:%M:%S" > "$PB/DONE.txt"
  echo "[backup] 项目一侧备份完成：$PB"
fi
echo "[backup] 完成 $(date '+%H:%M:%S')"
