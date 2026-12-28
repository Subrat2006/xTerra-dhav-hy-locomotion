#!/usr/bin/env bash
# Run ON the pod: launch an experiment's train.sh (written by scripts/experiment.py) from the pod's repo path.
#
#   bash scripts/runpod/train_experiment.sh analysis/experiments/<date>_<name>
#
# experiment.py writes train.sh with your machine's absolute repo path in its `cd` line.
# This runs a copy with that line pointed at the pod's repo; the experiment folder and
# train.sh themselves are not modified, so the same folder still trains locally.
# Training runs in the FOREGROUND by default, so its output streams to this terminal.
# Start it inside tmux so it survives an SSH disconnect:  tmux new -s train
# (detach: Ctrl+B then D; reattach: tmux attach -t train). BACKGROUND=1 runs it with
# nohup instead and prints the stdout log path. Extra env vars (e.g. NUM_ENVS) cannot override train.sh's values: set
# them when creating the experiment (experiment.py new ... --envs 4096).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP="${1:?usage: train_experiment.sh analysis/experiments/<date>_<name>}"
[[ -f "$REPO/$EXP/train.sh" ]] || { echo "no train.sh in $EXP"; exit 1; }

# train.py sets MUJOCO_GL=egl. apt packages live on the container disk, which a pod stop/start wipes
# (only /workspace survives), so reinstall the EGL/GL libraries setup_pod.sh added if they are gone.
if ! ldconfig -p | grep -q libEGL.so.1; then
  echo "libEGL missing (pod restarted?): installing libegl1 libgl1"
  apt-get update -qq && apt-get install -y -qq libegl1 libgl1 >/dev/null
fi

if [[ -n "${BACKGROUND:-}" ]]; then unset FOREGROUND; else export FOREGROUND=1; fi
sed "s#^cd .*#cd \"$REPO\"#" "$REPO/$EXP/train.sh" | bash
