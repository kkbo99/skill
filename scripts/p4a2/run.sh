#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=.venv-o6/bin/python
if [[ ! -x "$py" ]]; then
    uv venv --python 3.11 .venv-o6
    uv pip sync --python "$py" docs/evidence/o6/requirements.lock
fi
if [[ ! -f assets/linker-sim-assets/hands/o6/o6_right.xml ]]; then
    "$py" scripts/fetch_o6.py
fi
command -v ffmpeg >/dev/null
export P4A2_OUT="${P4A2_OUT:-$(mktemp -d /tmp/o6-a2.XXXXXX)}"
mkdir -p "$P4A2_OUT"
echo "$P4A2_OUT"
"$py" -m scripts.p4a2.suite | tee "$P4A2_OUT/run.log"
"$py" -m scripts.p4a2.video | tee "$P4A2_OUT/video.log"
"$py" -m scripts.p4a2.export | tee -a "$P4A2_OUT/video.log"
"$py" -m pytest -q tests/test_p4a2.py | tee "$P4A2_OUT/tests.log"
