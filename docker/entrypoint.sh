#!/bin/bash
# dexdemo subcommands by name; anything after "exec" runs as is.
source "/opt/ros/$ROS_DISTRO/setup.bash"
export PYTHONPATH="/app:$PYTHONPATH"
if [ "$1" = exec ]; then shift; exec "$@"; fi
exec python -m dexdemo "$@"
