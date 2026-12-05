#!/bin/bash
# STAGE 31 B2: ResNet-18 baseline, 5 seeds, sequential
cd "$(dirname "$0")/.."
for s in 42 11 22 33 55; do
  if [ -f results_v2/stage31/B2/seed_$s/evaluation_results.json ]; then continue; fi
  echo "=== B2 seed $s $(date)"
  venv/Scripts/python.exe code_v2/stage31_run.py --arm B2 --seed $s 2>&1 | grep -v -i "warn"
done
echo "=== B2 DONE $(date)"
