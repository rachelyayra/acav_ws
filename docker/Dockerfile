FROM ros:jazzy-ros-base

ARG ROS_DISTRO=jazzy
ARG USERNAME=dev
ARG UID=1000
ARG GID=1000
ENV DEBIAN_FRONTEND=noninteractive

# System and ROS packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl sudo \
        python3-pip python3-venv python3-colcon-common-extensions python3-vcstool \
        ros-${ROS_DISTRO}-rosbag2-storage-mcap \
        ros-${ROS_DISTRO}-robot-localization \
        ros-${ROS_DISTRO}-tf2-tools \
        ros-${ROS_DISTRO}-rviz2 \
        ros-${ROS_DISTRO}-rqt \
        ros-${ROS_DISTRO}-rqt-graph \
        ros-${ROS_DISTRO}-foxglove-bridge\
    && rm -rf /var/lib/apt/lists/*

# evo in its own venv (keeps ROS's system Python untouched)
RUN python3 -m venv /opt/evo-venv \
    && /opt/evo-venv/bin/pip install --no-cache-dir evo \
    && ln -s /opt/evo-venv/bin/evo* /usr/local/bin/

# Dependencies declared by packages in src/ (needs root)
WORKDIR /acav_ws
COPY src/ src/
RUN apt-get update \
    && rosdep update \
    && rosdep install --from-paths src --ignore-src -r -y \
    && rm -rf /var/lib/apt/lists/*

# Non-root user matching the host UID/GID
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && groupadd --gid ${GID} ${USERNAME} \
    && useradd --uid ${UID} --gid ${GID} -m -s /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && chown -R ${USERNAME}:${USERNAME} /acav_ws

COPY docker/entrypoint.sh /entrypoint.sh

USER ${USERNAME}

# Shell setup lives in its own file to avoid nested-quote problems
COPY --chown=${USERNAME}:${USERNAME} docker/bashrc.extra /tmp/bashrc.extra
RUN rosdep update \
    && cat /tmp/bashrc.extra >> ~/.bashrc \
    && rm /tmp/bashrc.extra

WORKDIR /acav_ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]