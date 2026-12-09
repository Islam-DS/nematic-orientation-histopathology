#!/bin/sh
# Stage 29: all arms x seeds, sequential (single GPU). Logs to results_v2/stage29_context/logs/.
cd "$(dirname "$0")"
LOG=../results_v2/stage29_context/logs
mkdir -p $LOG
for arm in C3 C4 C1 C2; do
  for seed in 42 11 22; do
    if [ -f ../results_v2/stage29_context/$arm/seed_$seed/evaluation_results.json ]; then
      echo "skip $arm $seed (done)"; continue
    fi
    echo "=== $arm seed $seed start $(date +%H:%M:%S)"
    PYTHONUNBUFFERED=1 ${PY:-python} stage29_run.py --arm $arm --seed $seed > $LOG/${arm}_seed$seed.log 2>&1
    echo "=== $arm seed $seed end $(date +%H:%M:%S) exit $?"
    tail -8 $LOG/${arm}_seed$seed.log | grep -v -i warn
  done
done
echo ALL_DONE
