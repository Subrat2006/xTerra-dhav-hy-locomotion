#!/usr/bin/env bash
# Launch training for experiment ft_30_slow_wheel_pull03 (written by scripts/experiment.py).
set -euo pipefail
cd "$(dirname "$0")/../../.."
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1 PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=500 RUN_NAME=ft_30_slow_wheel_pull03_20261203_171001 \
  scripts/train_hs_dhav1w.sh --training_stage agile --seed 41 --warm_start logs/him_rsl_rl/mjlab/highspeed/phase1/2026-12-02_20-13-24_ts_16_split6_side1_20261203_012623/model_999.pt --warm_start_keep_cap --save_interval 100 --reward_param wheel_placement.free_z=0.04 --ramp_fraction 0.15 --reward_weight no_command_motion=-0.02 --reward_weight mean_tracking=-2.0 --reward_param mean_tracking.vx_scale=0.25 --reward_weight forward_wobble=-2.0 --reward_weight fast_pay=4.0 --anchor_coef 0.3 --distill_from logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-23_10-40-58_agile_v1_20261123_023751/model_150.pt --fast_from 6.0 --fast_speed 4.0 --fast_teacher logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1998.pt --fast_off torque_headroom --max_std 0.25 --entropy_coef 0 --omni_vy 0.2 1.0 --wheel_top_speed 33 35 --wheel_top_speed_fall 300 "$@"
