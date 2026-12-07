#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Human-only: status | read | record-pose NAME | joint NAME DELTA | hold | cycle N | skill NAME [k=v] | pick LABEL
#             accept LEVEL NOTE | authorize LEVEL [--minutes M] | revoke
# Stop control-real before commands that move the hand. See HARDWARE_INTEGRATION.md.
docker compose run --rm operator operator "${@:-status}"
