#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=7 PYTHONPATH="$PWD/p4b"
root="${O6_DATA:?set O6_DATA to the O6 experiment directory}"/runs
for mode in refined raw; do
 dexenv/bin/python p4a4_b/record.py "$root/p4a3_b_01" "$root/$1" "$2" "$mode"
done
