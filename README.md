# acav_ws

ROS 2 **Jazzy** workspace (Docker) for state estimation, sensor fusion and control, working from rosbags recorded in CARLA.

## Requirements

- Linux with Docker Engine and the Docker Compose plugin
- Optional, for RViz/rqt windows: an X11 desktop session

## Quick start

```bash
git clone git@github.com:rachelyayra/acav_ws.git
cd acav_ws

# Only if your user ID is not 1000 (check with: id -u && id -g)
printf "UID=%s\nGID=%s\n" "$(id -u)" "$(id -g)" > .env

xhost +local:docker        # once per login session, for GUI windows
docker compose build
docker compose up -d
docker compose exec acav_ws bash
```

Run the last command again in another host terminal for an extra shell. Stop everything with `docker compose down`.

## Build the workspace (inside the container)

```bash
cd /acav_ws
colcon build --symlink-install
source install/setup.bash
```

Build a single package: `colcon build --symlink-install --packages-select <package>`

## Layout

```
docker/              Dockerfile, entrypoint, shell setup
docker-compose.yml   run settings (mounts, host networking, X11)
src/                 ROS 2 packages (one owner per package)
data/                rosbags (not in git, see data/README.md)
results/             evo outputs and plots (not in git)
scripts/             helper scripts
docs/                interface docs (topics, frames, rates)
```

## Conventions

- `ROS_DOMAIN_ID` is 42 by default. Change it in `docker-compose.yml` if you share a network with others.
- Work on a feature branch and open a pull request. `main` must always build.
- Each package declares its dependencies in `package.xml`. After adding one, run
  `rosdep install --from-paths src --ignore-src -r -y` in the container, then `docker compose build` so it is baked into the image.
- Do not commit `build/`, `install/`, `log/`, `.env` or bags.

## Useful commands

```bash
ros2 bag info data/<bag>
ros2 bag play data/<bag> --clock     # run nodes with use_sim_time:=true
evo_ape tum gt.txt est.txt           # trajectory error against ground truth
docker compose build --no-cache      # full rebuild if something is odd
```