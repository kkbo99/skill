#!/usr/bin/env bash
# Run from the isolated workspace. Expects verified DGN_2k bottle subset.
set -euo pipefail
data="${O6_DATA:?set O6_DATA to the O6 experiment directory}"
export CUDA_VISIBLE_DEVICES="${O6_GPU:?set one GPU index}" MUJOCO_GL=disable
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PATH="$PWD/dexenv/bin:$PATH"
exp=${1:-scales}
[[ "$exp" =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
mkdir -p "$data/runs/templates" "$data/runs/dexonomy"
cd Dexonomy
if [[ ! -e output ]]; then ln -s "$data/runs/dexonomy" output; fi
if [[ ! -e assets/hand/shadow/init_tmpl ]]; then ln -s "$data/runs/templates" assets/hand/shadow/init_tmpl; fi
if [[ ! -e third_party/mujoco_menagerie/shadow_hand ]]; then
    ln -s "$(realpath ../menagerie/shadow_hand)" third_party/mujoco_menagerie/shadow_hand
fi
[[ ! -e output/${exp}_shadow ]] || { echo 'Use a fresh experiment name'; exit 1; }
dexrun op=tmpl n_worker=2
dexrun op=init 'tmpl_name=[1_Large_Diameter]' 'init_gpu=[0]' n_worker=2 \
    op.object.batch_size=1 op.object.n_cfg=4 op.epoch=1 \
    "op.object.cfg_path=$data/datasets/DGN_2k/scene_cfg/**/floating/*.npy" exp_name="$exp"
for op in grasp eval; do
    dexrun "op=$op" n_worker=2 exp_name="$exp"
done
test "$(find "output/${exp}_shadow/init_data" -name '*.npy' | wc -l)" = 40
test -s "output/${exp}_shadow/log/eval_0/path_log.txt"
