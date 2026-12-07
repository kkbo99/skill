#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# ROS_DISTRO=humble|jazzy  PLATFORM=linux/amd64|linux/arm64
docker build ${PLATFORM:+--platform "$PLATFORM"} --build-arg ROS_DISTRO="${ROS_DISTRO:-jazzy}" \
  -f docker/Dockerfile -t "dexterous-demo:${DEXDEMO_TAG:-v0.2}" .
