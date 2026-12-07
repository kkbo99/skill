# Build for the robot's own ROS 2 release and CPU: ROS_DISTRO=humble|jazzy scripts/build.sh
ARG ROS_DISTRO=jazzy
FROM ros:${ROS_DISTRO}-ros-base
ARG ROS_DISTRO
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-venv python3-numpy python3-opencv python3-yaml \
      ros-${ROS_DISTRO}-tf2-ros ros-${ROS_DISTRO}-control-msgs ros-${ROS_DISTRO}-moveit-msgs \
      ros-${ROS_DISTRO}-controller-manager-msgs ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements.txt /tmp/requirements.txt
# System numpy stays in place: rclpy's message code is compiled against it.
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt \
    && /opt/venv/bin/python -c "import numpy; assert numpy.__file__.startswith('/usr/lib'), numpy.__file__"
WORKDIR /app
COPY dexdemo dexdemo
COPY planning_service planning_service
COPY config config
# Fail the build on stale pose widths or invalid joint mappings. Config is the only source of dimensions.
RUN /opt/venv/bin/python -c "from dexdemo.config import Config; from dexdemo.adapters.mock import MockRobotAdapter; c=Config('config/mock'); MockRobotAdapter(c); assert c.dimensions()['hand_dof']==Config('config/real').dimensions()['hand_dof']; print(c.dimensions())"
COPY tests tests
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && (id -u 1000 >/dev/null 2>&1 || useradd -m -u 1000 app) \
    && mkdir -p /var/lib/dexdemo /run/dexdemo /run/dexdemo-auth /logs && chown 1000:1000 /var/lib/dexdemo /run/dexdemo /run/dexdemo-auth /logs \
    && chmod 700 /run/dexdemo-auth
ENV PATH=/opt/venv/bin:$PATH HOME=/tmp ROS_LOG_DIR=/tmp/ros PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    DEXDEMO_CONFIG=/app/config/mock DEXDEMO_LOGS=/logs
USER 1000
ENTRYPOINT ["/entrypoint.sh"]
CMD ["mock-demo", "--scripted"]
