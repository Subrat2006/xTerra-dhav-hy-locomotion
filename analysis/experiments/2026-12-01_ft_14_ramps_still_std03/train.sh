#!/usr/bin/env bash
# Launch training for experiment ft_14_ramps_still_std03 (written by scripts/experiment.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=150 RUN_NAME=ft_14_ramps_still_std03_20261201_200708 \
  scripts/train_hs_dhav1w.sh --training_stage agile --seed 41 --warm_start logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt --warm_start_keep_cap --save_interval 25 --reward_param wheel_placement.free_z=0.04 --reward_weight mean_tracking=-1.0 --ramp_fraction 0.15 --reward_weight no_command_motion=-0.02 --max_std 0.3 --entropy_coef 0 "$@"
