#!/bin/bash
# VAL-3a 的显卡并发闸门：同一时间最多 MAXG（默认 3）个显卡进程（训练 41_train3 / 评价 51_apply3、50_apply）。
# 为什么要有闸门：同一块 8 GB 显卡上总显存（含 Windows 一侧占用）超过约 6.7 GB 时，所有进程会慢到约 1/1000（显卡利用率 100% 而功率只有 67 W，
# 见 progress/VAL-3a.txt 07:50 的记录）；3 个进程各带 RS_GPU_FRACTION 上限时总显存保持在 6 GB 以下。
# 用法：source scripts/luck2/gate.sh; gated bash scripts/luck2/run.sh 41_train3.py ...
#   gated 先拿到文件锁，等显卡进程数 < MAXG 后启动命令，再等 75 秒让新进程出现在计数里，然后放锁，最后等该命令结束并返回它的退出码。
MAXG=${MAXG:-3}
GATE_LOCK="$HOME/riichiskill/runs/luck_big/tmp/gpu_gate.lock"
mkdir -p "$(dirname "$GATE_LOCK")"
gpu_count() { pgrep -fc 'scripts/luck2/(41_train3|51_apply3|50_apply)\.py' || true; }
gated() {
  (
    flock 9
    while [ "$(gpu_count)" -ge "$MAXG" ]; do sleep 20; done
    "$@" &
    pid=$!
    sleep 75
    flock -u 9
    wait $pid
  ) 9>"$GATE_LOCK"
}
