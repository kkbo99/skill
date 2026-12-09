#!/usr/bin/env bash
set -eu
export O6_GPU=7
source ./bodex_env.sh
export PYTHONPATH="$O6_WORK/warp-compat:$PYTHONPATH"
export OUT="${O6_DATA:?set O6_DATA to the O6 experiment directory}"/runs/${1:?new-directory}
mkdir "$OUT"
cd BODex
python -u ../p4a2_b/capture.py -c sim_shadow/fc.yml -w 1 -f "$OUT" > "$OUT/capture.log" 2>&1
test -f "$OUT/qp4.npz"
