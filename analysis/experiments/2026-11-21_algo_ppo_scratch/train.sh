#!/usr/bin/env bash
# Launch training for experiment algo_ppo_scratch (written by scripts/experiment.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=1500 RUN_NAME=algo_ppo_scratch_20261121_151829 \
  scripts/train_hs_dhav1w.sh --training_stage robust --seed 41 --save_interval 100 "$@"
