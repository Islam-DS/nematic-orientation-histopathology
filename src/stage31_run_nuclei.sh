#!/bin/bash
# STAGE 31 N: all nuclei arms and seeds, sequential (protocol: N1 x5, N2 x3, N3 x3)
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
for s in 42 11 22 33 55; do $PY code_v2/stage31_run_nuclei.py --arm N1 --seed $s > results_v2/stage31/N_pannuke/log_N1_$s.txt 2>&1; echo "N1 $s done $(date +%T)"; done
for arm in N2 N3; do for s in 42 11 22; do $PY code_v2/stage31_run_nuclei.py --arm $arm --seed $s > results_v2/stage31/N_pannuke/log_${arm}_$s.txt 2>&1; echo "$arm $s done $(date +%T)"; done; done
