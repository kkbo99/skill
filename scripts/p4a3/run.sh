#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=.venv-o6/bin/python
export A3_OUT="${A3_OUT:-$(mktemp -d /tmp/o6-a3.XXXXXX)}"
mkdir -p "$A3_OUT"
echo "$A3_OUT"
"$py" -m scripts.p4a3.freeze
"$py" -m scripts.p4a3.camera > "$A3_OUT/rgb.log"
"$py" -m scripts.p4a3.suite > "$A3_OUT/benchmark.log"
"$py" -m scripts.p4a3.check | tee "$A3_OUT/check.log"
"$py" -m scripts.p4a3.ablation
"$py" -m scripts.p4a3.video | tee "$A3_OUT/video.log"
