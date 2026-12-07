#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Starts the real control process, then runs one task. Motion still needs levels 1-9 accepted
# and a current level 10 authorisation from scripts/calibrate_hand.sh.
[ $# -ge 1 ] || { echo "usage: $0 \"task\""; exit 2; }
read -r -p "REAL ROBOT. Area clear and hardware e-stop within reach? Type YES: " ok
[ "$ok" = YES ] || exit 1
mkdir -p logs
docker compose --profile real up -d --force-recreate control-real
trap "docker compose --profile real rm -sf control-real >/dev/null" EXIT
sleep 4
docker compose run --rm agent-real run "$@"
