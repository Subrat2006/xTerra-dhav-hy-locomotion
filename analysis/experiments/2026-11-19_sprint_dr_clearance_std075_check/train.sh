#!/usr/bin/env bash
# Launch training for experiment sprint_dr_clearance_std075_check (written by scripts/experiment.py).
set -euo pipefail
echo "Superseded on 2026-11-20, not run: the training code changed, so its baseline twin is no longer a fair partner. Use 2026-11-20_newppo_control_s41 and 2026-11-20_newppo_clearance_s41."; exit 1
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=150 RUN_NAME=sprint_dr_clearance_std075_check_20261119_222933 \
  scripts/train_hs_dhav1w.sh --training_stage sprint_dr --seed 41 --warm_start logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1998.pt --warm_start_keep_cap --save_interval 25 --entropy_coef 0 --max_std 0.75 --reward_weight torque_headroom=0 --reward_weight axle_clearance=-10 "$@"
