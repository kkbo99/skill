#!/usr/bin/env bash
set -euo pipefail
# Run in a new directory, e.g. third_party. No vendor code is executed.
fetch() {
    local repo=$1 sha=$2 name=${1##*/}
    [[ ! -e "$name" ]] || { echo "Already exists: $name"; return 1; }
    git init -q "$name"
    git -C "$name" remote add origin "https://github.com/$repo.git"
    git -C "$name" fetch --depth=1 origin "$sha"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$name" checkout --detach FETCH_HEAD
    [[ "$(git -C "$name" rev-parse HEAD)" = "$sha" ]]
}
fetch linker-bot/linkerhand-python-sdk 0cc0585b97214b2cc4a9a5afcc84aee9f414e0e8
fetch JYChen18/Dexonomy d561ff9df8545deef7a3f9e7cfb4045ef66f6913
fetch JYChen18/BODex 06b9a3c90870d33bde9d6c665d4ed2819471407e
git clone --no-checkout --filter=blob:none --depth=1 --sparse https://github.com/google-deepmind/mujoco_menagerie.git menagerie
git -C menagerie fetch --depth=1 origin bf04290ac7911fa7a39339c7e507792fd464c438
git -C menagerie sparse-checkout set shadow_hand
git -C menagerie checkout --detach FETCH_HEAD
