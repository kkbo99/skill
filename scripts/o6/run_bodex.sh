#!/usr/bin/env bash
set -eu
source ./bodex_env.sh
data="${O6_DATA:?set O6_DATA to the O6 experiment directory}"
cd BODex
mkdir -p src/curobo/content/assets/object
target=src/curobo/content/assets/object/DGN_2k
if [[ ! -e "$target" ]]; then ln -s "$data/datasets/DGN_2k" "$target"; fi
[[ "$(realpath "$target")" = "$(realpath "$data/datasets/DGN_2k")" ]] || exit 2
dest="$data/runs/bodex"
if [[ "${1:-}" == compat ]]; then
    export PYTHONPATH="$O6_WORK/warp-compat:$PYTHONPATH"
    python -c 'import warp; assert warp.__version__ == "1.11.0"'
    dest="${dest}_compat"
fi
[[ ! -e "$dest" ]] || { echo "Output already exists"; exit 1; }
python example_grasp/plan_batch_env.py -c sim_shadow/fc.yml -w 1 -f "$dest"
test "$(find "$dest" -name '*.npy' | wc -l)" = 4
