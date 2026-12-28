#!/usr/bin/env bash
# Launch training for experiment ft_6_sweep_stand (written by scripts/experiment.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=150 RUN_NAME=ft_6_sweep_stand_20261130_040739 \
  scripts/train_hs_dhav1w.sh --training_stage agile --seed 41 --warm_start logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt --warm_start_keep_cap --save_interval 25 --reward_weight sprint_pair=1.0 --reward_weight swing_height=-0.5 --reward_weight sprint_sweep=1.67 --reward_param sprint_sweep.max_push=2.5 --reward_param wheel_placement.free_z=0.04 "$@"
