#!/bin/bash
# STAGE 30: all training runs, sequential (one GPU, limited RAM). Skips runs that already have results.
cd "/g/MDPI Symmetry"
PY=venv/Scripts/python.exe
run29() { f=results_v2/stage29_context/$1/seed_$2/evaluation_results.json; [ -f $f ] && return; echo "=== S29 $1 seed $2 $(date)"; $PY code_v2/stage29_run.py --arm $1 --seed $2 2>&1 | grep -v -i warn | tail -8; }
run30() { f=results_v2/stage30/$1/seed_$2/evaluation_results.json; [ -f $f ] && return; echo "=== S30 $1 seed $2 $(date)"; $PY code_v2/stage30_run.py --arm $1 --seed $2 2>&1 | grep -v -i warn | tail -8; }
for s in 42 11 22 33 55; do run30 A2 $s; run30 A1 $s; done
for s in 33 55; do for a in C3 C4 C2 C1; do run29 $a $s; done; done
for s in 42 11 22 33 55; do run30 PD $s; done
for s in 42 11 22; do for a in R1 R2 R4; do run30 $a $s; done; done
echo "=== ALL DONE $(date)"
