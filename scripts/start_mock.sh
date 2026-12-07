#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Real GPT by default; --scripted uses the offline stand-in (not GPT). Other arguments are the task.
mkdir -p logs
if [ "${1:-}" = --scripted ]; then
  exec docker run --rm --network none --cap-drop ALL -v "$PWD/logs:/logs" "dexterous-demo:${DEXDEMO_TAG:-v0.2}" mock-demo "$@"
fi
docker compose up -d --force-recreate control-mock
trap "docker compose rm -sf control-mock >/dev/null" EXIT
sleep 3
docker compose run --rm agent-mock run "$@"
