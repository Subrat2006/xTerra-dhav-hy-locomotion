#!/usr/bin/env bash
# Launch training for experiment spd_2d_air_peak_012 (written by scripts/experiment.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=150 RUN_NAME=spd_2d_air_peak_012_20261125_221540 \
  scripts/train_hs_dhav1w.sh --training_stage agile --seed 41 --warm_start logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-15_17-30-03_polish_dr_check_20261113_212134/model_75.pt --warm_start_keep_cap --save_interval 25 --reward_param sprint_lift.good_air_s=0.12 "$@"
