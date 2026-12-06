#!/bin/bash
# All-methods sanity check under the strengthened DBA (5 rounds each).
set -u
cd ~/projects/trustlens_fl
OUT=~/runs/trustlens_validate2
rm -rf "$OUT"; mkdir -p "$OUT"
for m in fedavg fedprox krum multikrum median trimmedmean fltrust trustlens; do
  python3 scripts/run_experiment.py --dataset cifar10 --attack dba --method "$m" --seed 42 --rounds 5 --tag v5 --out "$OUT" 2>&1 | grep -E "DONE|Error|Traceback" 
done
python3 scripts/run_experiment.py --dataset cifar10 --attack dba --method fedavg --seed 42 --rounds 15 --tag v15 --out "$OUT" 2>&1 | grep -E "round|DONE"
python3 scripts/run_experiment.py --dataset fmnist --attack sign_flip --method trustlens --seed 42 --rounds 3 --tag v3 --out "$OUT" 2>&1 | grep -E "DONE|Error|Traceback"
echo VALIDATE2_FINISHED
