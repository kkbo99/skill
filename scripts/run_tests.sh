#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --network none --cap-drop ALL -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "dexterous-demo:${DEXDEMO_TAG:-v0.2}" exec python -m pytest -q -p no:cacheprovider "$@"
