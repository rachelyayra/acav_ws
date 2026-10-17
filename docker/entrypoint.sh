#!/bin/bash
set -e

source "/opt/ros/${ROS_DISTRO}/setup.bash"

# Source your workspace once it has been built
if [ -f /ws/install/setup.bash ]; then
    source /acav_ws/install/setup.bash
fi

exec "$@"