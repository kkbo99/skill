#!/usr/bin/env bash
set -eu
export O6_GPU=7
source ./bodex_env.sh
export PYTHONPATH="$O6_WORK/warp-compat:$PYTHONPATH"
root="${O6_DATA:?set O6_DATA to the O6 experiment directory}"/runs
out="$root/${1:?new-directory}"
mkdir "$out"
cd BODex
python -u ../p4a3_b/run.py "$out" "$root/p4a2_b_01" > "$out/experiment.log" 2>&1
cd ..
dexenv/bin/python p4b/validate.py "$out" > "$out/physics.json"
