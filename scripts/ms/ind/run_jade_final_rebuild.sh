#!/bin/bash
# IND-FINAL 第 3 步：玉之间个人推断管线在终局成绩口径的新表上重跑（顺序同 run_jade_clean_rebuild.sh 的 14 步，另加 co_e4 重建）。
# 前提（已由 final_00_backup.sh、final_10_build_table.py、final_20_s2.py 完成）：
#   备份 backup_pre_final_<时间>/（含 DONE.txt）；新表 ind1/jade_games.parquet 与全部对齐数组已换上；ind1/s2_jade_final.json 已写。
# 只重算玉之间：每个脚本都带 jade 参数（v6_50、v7_60、v7_70 本来就合并写两个房间的文件，王座之间的部分由 final_90_throne_check.py 逐项核对不变）。
# 随机数种子是各脚本里原来写死的种子，不改。不写 progress/IND-3.txt、IND-4.txt（IND3_NOPROGRESS、IND4_NOPROGRESS）；日志 ind3|ind4/logs/<脚本名>_final.log。
# 断点续跑：每步完成后写 ~/riichiskill/ms/runs/ind_final_state/<序号>.done；FROM=<序号> 从该步起重跑。
# 用法：bash scripts/ms/ind/run_jade_final_rebuild.sh        （全部）    FROM=5 bash scripts/ms/ind/run_jade_final_rebuild.sh   （从第 5 步起）
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RUNS="$HOME/riichiskill/ms/runs"
STATE="$RUNS/ind_final_state"
FROM="${FROM:-1}"
export V6_TAG=_final V7_TAG=_final IND3_NOPROGRESS=1 IND4_NOPROGRESS=1
mkdir -p "$STATE"
cd "$PROJ"

stamp() { date "+%Y-%m-%d %H:%M:%S"; }
note() { echo "$(stamp) $*" | tee -a "$PROJ/progress/IND-FINAL.txt"; }

if ! ls "$RUNS"/backup_pre_final_*/DONE.txt >/dev/null 2>&1; then
  echo "没有 backup_pre_final_*/DONE.txt，先跑 final_00_backup.sh" >&2
  exit 2
fi

# 旧的（截断口径的）玉之间缓存：备份里已有完整原件（逐文件校验和核对过）；留着会被“已有则跳过”的步骤读到，所以先清掉（同 prepare_jade_clean.py 的做法）
if [ "$FROM" -le 1 ] && [ ! -f "$STATE/00_stale_removed.done" ]; then
  for f in "$RUNS"/ind3/pop/pop_jade_main.json "$RUNS"/ind3/pop/pop_jade_low.json "$RUNS"/ind3/pop/pop_jade_high.json "$RUNS"/ind3/pop/tech_jade.json \
           "$RUNS"/ind4/step3/summary_vmode_jade.json; do
    [ -f "$f" ] && rm -f "$f"
  done
  for d in syn syn_ext step1 step2; do
    for f in "$RUNS"/ind4/$d/*jade*; do [ -f "$f" ] && rm -f "$f"; done
  done
  touch "$STATE/00_stale_removed.done"
  note "[final-chain] 旧的截断口径玉之间缓存已清（备份里有原件）"
fi

step() {  # step <序号> <v6|v7> <脚本> [参数…]
  local n="$1" kind="$2" script="$3"; shift 3
  if [ "$n" -lt "$FROM" ] || [ -f "$STATE/$(printf %02d "$n").done" ]; then
    echo "[skip] 第 $n 步 $script（已完成或 FROM=$FROM）"
    return 0
  fi
  note "[final-chain] 第 $n 步开始：$script $*"
  local t0=$SECONDS
  bash "$PROJ/scripts/ms/ind/${kind}_run.sh" "$script" "$@"
  touch "$STATE/$(printf %02d "$n").done"
  note "[final-chain] 第 $n 步完成：$script（$((SECONDS - t0)) 秒）"
}

step 1  v6 v6_20_population.py jade --force
step 2  v6 final_11_build_co.py
step 3  v6 v6_33_tech_pop.py jade
step 4  v6 v6_50_build_params.py
step 5  v7 v7_30_beta.py jade
step 6  v7 v7_31_build_syn.py jade --force
step 7  v7 v7_31b_build_tech.py jade --force
step 8  v7 v7_32_test_split.py jade
step 9  v7 v7_33_test_forward.py jade
step 10 v7 v7_35_step1_summary.py jade
step 11 v7 v7_40_next_level.py jade
step 12 v7 v7_41_next_summary.py jade
step 13 v7 v7_50_step3_vd_prior.py jade
step 14 v7 v7_60_build_params.py
step 15 v7 v7_70_tables.py
note "[final-chain] 全部 15 步完成"
