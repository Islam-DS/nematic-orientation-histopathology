#!/bin/bash
# STAGE 32: build quarter-scale cache, then E1 (DIL x3), E2 (Q4 x3), E3 (QO x5), sequential
cd "$(dirname "$0")/.."
PY=venv/Scripts/python.exe
L=results_v2/stage32
[ -f results_v2/stage29_context/cache_scale0.25/testB.npz ] || $PY code_v2/stage29_build_scaled_cache.py --scale 0.25 > $L/log_cache_q4.txt 2>&1
for s in 42 11 22; do $PY code_v2/stage32_run.py --arm DIL --seed $s > $L/log_DIL_$s.txt 2>&1; echo "DIL $s $(date +%T)"; done
for s in 42 11 22; do $PY code_v2/stage32_run.py --arm Q4 --seed $s > $L/log_Q4_$s.txt 2>&1; echo "Q4 $s $(date +%T)"; done
for s in 42 11 22 33 55; do $PY code_v2/stage32_run.py --arm QO --seed $s > $L/log_QO_$s.txt 2>&1; echo "QO $s $(date +%T)"; done
