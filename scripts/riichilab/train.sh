#!/bin/bash
# 训练：摸牌网络（中号）全程练；同时依次练配牌、指示牌、摸牌网络（大号）。一共约一小时。
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_training.sh"; W="${D:-$HOME/riichilab}/work/train"; L=$W/log; mkdir -p $L; N=$W/riichiskill/runs/luck_big/nets; t0=$(date +%s); el() { echo "[$(( ($(date +%s)-t0)/60 )) 分] $*"; }
export RS_GPU_FRACTION=0.40
bash $T 44_练_训练.py 41_train3.py --level L2 --out-level BA --set main --net draw --cls-only --cls-width 512 --cls-depth 4 --frac 1.0 --select mse --wd 0.01 --drop 0.1 --ema 0.999 --max-epochs 60 --patience 5 --lr-patience 1 --lr 1e-3 --batch 8192 --max-seconds 3400 > $L/A.txt 2>&1 & PA=$!
(
  bash $T 44_练_训练.py 41_train3.py --level L4 --out-level BD --set main --net deal --deal-spec 192x768x4 --max-epochs 40 --patience 5 --lr-patience 1 --lr 3e-4 --wd 0.01 --drop 0.1 --ema 0.999 --max-seconds 900 > $L/D.txt 2>&1
  bash $T 44_练_训练.py 30_extract.py --years 2009-2019 --draw-frac 0.0005 --ind-frac 1.0 --deal-frac 0.01 --procs 6 > $L/X.txt 2>&1
  bash $T 44_练_训练.py 40_train.py --level L1 --set main --net ind --cfg draw=1024x6,ind=512x4,deal=512x4 --sched plateau --max-epochs 40 --patience 3 --lr 1e-3 --batch 8192 > $L/I.txt 2>&1
  left=$(( 3400 - ($(date +%s)-t0) )); [ $left -gt 600 ] && bash $T 44_练_训练.py 41_train3.py --level L2 --out-level BB --set main --net draw --cls-only --cls-width 1024 --cls-depth 6 --frac 1.0 --select mse --wd 0.01 --drop 0.1 --ema 0.999 --max-epochs 60 --patience 5 --lr-patience 1 --lr 1e-3 --batch 8192 --seed 1 --max-seconds $left > $L/B.txt 2>&1
) & PC=$!
wait $PA; el 摸牌（中号）练完; wait $PC; el 其余练完; for f in A D X I B; do echo "## $f"; tail -n 1 $L/$f.txt | cut -c1-300; done; ls -la $N/*/main/*.pt 2>/dev/null | awk '{print $5,$9}'
