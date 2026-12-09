#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/p4b"
root="${O6_DATA:?set O6_DATA to the O6 experiment directory}"/runs
out="$root/${1:?fresh-output-name}"
test ! -e "$out"
dexenv/bin/python p4a4_b/refine.py "$root/p4a3_b_01" "$out" | tee "$out.log"
