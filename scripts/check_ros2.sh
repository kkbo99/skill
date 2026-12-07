#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Read-only. Uses host networking, so run it on the Linux machine connected to the robot.
docker compose run --rm operator check-ros2 "$@"
