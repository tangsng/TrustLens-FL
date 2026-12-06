#!/bin/bash
# Chain the sensitivity suite after the main suite: wait until no 'suite main' process is
# alive, then launch both sens shards (one per GPU). Detached with setsid by the caller.
set -u
cd ~/projects/trustlens_fl
while pgrep -f "suite main" > /dev/null; do sleep 60; done
echo "main finished at $(date); launching sens"
CUDA_VISIBLE_DEVICES=0 nohup setsid python3 scripts/run_all.py --suite sens --shard 0/2 --out ~/runs/trustlens_results > ~/runs/trustlens_sens_s0.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=1 nohup setsid python3 scripts/run_all.py --suite sens --shard 1/2 --out ~/runs/trustlens_results > ~/runs/trustlens_sens_s1.log 2>&1 < /dev/null &
echo "sens launched at $(date)"
