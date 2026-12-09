#!/usr/bin/env bash
set -eu
export O6_GPU=7
source ./bodex_env.sh
export PYTHONPATH="$O6_WORK/warp-compat:$PYTHONPATH"
out="${O6_DATA:?set O6_DATA to the O6 experiment directory}"/runs/${1:?new subdirectory name}
mkdir "$out"
cd BODex
python -u ../p4b/trace.py -c sim_shadow/fc.yml -w 1 -f "$out" > "$out/trace.log" 2>&1
