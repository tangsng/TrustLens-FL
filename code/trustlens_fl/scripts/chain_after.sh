#!/bin/bash
# chain_after.sh -- wait until no run_all process of suite <wait-for> is alive, then launch
# the given shards of suite <launch> (one per GPU, in order).
#   bash chain_after.sh <wait-for-suite> <launch-suite> <shard> [<shard> ...]
#   e.g. bash chain_after.sh main seeds5 0/4 2/4      (after `main` ends, run seeds5)
#   e.g. bash chain_after.sh sens seeds5 1/4 3/4      (after `sens` ends, run seeds5)
# NOTE: the wait pattern is assembled inside the script ("suite <name>") so that the watcher's
# own command line never contains it -- otherwise pgrep -f would match the watcher itself.
set -u
cd ~/projects/trustlens_fl
WAIT="suite ${1:?wait-for-suite}"; SUITE="${2:?launch-suite}"; shift 2
while pgrep -f -- "$WAIT" > /dev/null; do sleep 30; done
gpu=0
for shard in "$@"; do
  CUDA_VISIBLE_DEVICES=$gpu nohup setsid python3 scripts/run_all.py --suite "$SUITE" --shard "$shard" --out ~/runs/trustlens_results \
    > ~/runs/trustlens_${SUITE}_sh${shard%/*}of${shard#*/}.log 2>&1 < /dev/null &
  gpu=$((gpu+1))
done
echo "launched $SUITE shards $* at $(date)"
