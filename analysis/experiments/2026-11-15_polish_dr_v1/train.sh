#!/usr/bin/env bash
# Launch training for experiment polish_dr_v1 (written by scripts/experiment.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=4096 MAX_ITER=1000 RUN_NAME=polish_dr_v1_20261115_184450 \
  scripts/train_hs_dhav1w.sh --training_stage polish_dr --seed 41 --warm_start logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1600.pt --warm_start_keep_cap --save_interval 50 "$@"
