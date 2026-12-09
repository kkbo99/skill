#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mounts=()
for dir in pytest.ini dexdemo tests config planning_service scripts docs/evidence/p4r/b; do
  if [[ -e "$dir" ]]; then mounts+=(-v "$PWD/$dir:/app/$dir:ro"); fi
done
cmd='python -m pytest -q -p no:cacheprovider'
if [[ ${1:-} == demo ]]; then cmd+=' && python -m dexdemo mock-demo --scripted'; fi
docker run --rm --network none --cap-drop ALL -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "${mounts[@]}" "dexterous-demo:${DEXDEMO_TAG:-v0.2}" exec bash -ec "$cmd"
