#!/bin/bash
# 10-round validation: learning sanity + detection sanity after the smoke-test fixes.
set -u
cd ~/projects/trustlens_fl
OUT=~/runs/trustlens_validate
rm -rf "$OUT"; mkdir -p "$OUT"
for spec in "none fedavg" "sign_flip trustlens" "label_flip trustlens" "dba trustlens" "sign_flip fedavg" "label_flip fedavg" "dba fedavg"; do
  set -- $spec
  python3 scripts/run_experiment.py --dataset cifar10 --attack "$1" --method "$2" --seed 42 --rounds 10 --tag v10 --out "$OUT" 2>&1 | grep -E "round|DONE"
done
echo VALIDATE_FINISHED
