#!/usr/bin/env bash
# Train the DHAV-1W high-speed policy from scratch, tensorboard-only logging.
#
#   scripts/train_hs_dhav1w.sh                  # background, nohup
#   FOREGROUND=1 scripts/train_hs_dhav1w.sh     # watch it
#   NUM_ENVS=1024 MAX_ITER=25000 scripts/train_hs_dhav1w.sh
#   scripts/train_hs_dhav1w.sh --seed 7         # extra args pass through
#   scripts/train_hs_dhav1w.sh --viz            # live MuJoCo window (foreground)
#   scripts/train_hs_dhav1w.sh --viz --viz_env 3  # open that window on env 3
#   scripts/train_hs_dhav1w.sh --watch          # same as FOREGROUND=1 ... --viz
#
# Task: xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1. The forward command cap
# starts at 0.5 m/s and rises as survival and tracking improve. Field training
# can reach a 6 m/s command. The rolling and robust presets can reach 5 m/s.
#
# ROLLING tops out at WHEEL_MAX_SPEED 40 rad/s x r 0.086 m = 3.44 m/s, where
# the wheel's available torque exactly cancels its own losses. That caps the
# WHEELS, not the robot: the legs can propel it too, so faster than 3.44 m/s
# is a legs problem, not an impossible one. (45 rad/s is the no-load
# intercept, not a reachable wheel speed.)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# --watch: run in the foreground with the live MuJoCo window.
PASS=()
for arg in "$@"; do
  if [[ "$arg" == "--watch" ]]; then FOREGROUND=1; PASS+=(--viz); else PASS+=("$arg"); fi
done
set -- "${PASS[@]}"

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1}"
DEVICE="${DEVICE:-cuda:0}"
# 1536 sits at ~89% of the laptop RTX 3060's 6 GB with terrain + the full
# sensor set; 2048 OOMs in warp's graph creation. warp and torch contend for
# the same memory, so an OOM here is intermittent rather than deterministic --
# drop to 1024 if it bites.
NUM_ENVS="${NUM_ENVS:-1536}"
# From scratch, not warm-started: the speed curriculum still has to walk x from
# 1.0 to 3.0, so this needs far more than phase1's inherited 5000.
MAX_ITER="${MAX_ITER:-20000}"
RUN_NAME="${RUN_NAME:-hs_scratch_$(date +%Y%m%d_%H%M%S)}"
EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/highspeed}"

# warp and torch fight over the same ~6 GB; expandable segments reduce
# fragmentation-driven OOMs.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

BACKEND_SEG="${EXPERIMENT%%/*}"
[[ "$EXPERIMENT" == */* ]] || BACKEND_SEG=mjlab
ROBOT_SEG="${EXPERIMENT##*/}"; ROBOT_SEG="${ROBOT_SEG%%_*}"
# Same rule as scripts/mjlab/train.py: the variant if it is phaseN, else the
# 4th dash-separated token of the task id (HighSpeed for ...-HighSpeed-Dhav1w-Field).
IFS=- read -ra TOKS <<< "$TASK"
ENV_SEG="${TOKS[-1],,}"
[[ "$ENV_SEG" =~ ^phase[0-9]+$ ]] || ENV_SEG="${TOKS[3],,}"
LOG_DIR="$REPO/logs/him_rsl_rl/$BACKEND_SEG/$ROBOT_SEG/$ENV_SEG"
if [[ -n "${XTERRA_LOG_BUCKET:-}" ]]; then
  LOG_DIR="$REPO/logs/him_rsl_rl/$BACKEND_SEG/$ROBOT_SEG/$XTERRA_LOG_BUCKET"
fi
mkdir -p "$LOG_DIR"
STDOUT="$LOG_DIR/${RUN_NAME}.stdout.log"

# Keep alternate task IDs on their own preset. Explicit CLI flags below win.
STAGE_ARGS=()
if [[ "$TASK" == "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1" ]]; then
  STAGE_ARGS=(--training_stage field)
fi

ARGS=(
  scripts/mjlab/train.py
  "${STAGE_ARGS[@]}"
  --task "$TASK"
  --num_envs "$NUM_ENVS"
  --device "$DEVICE"
  --max_iterations "$MAX_ITER"
  --experiment_name "$EXPERIMENT"
  --run_name "$RUN_NAME"
  # Parity mode defaults the logger to wandb, which has no API key here and
  # crashes after the checkpoint loads, leaving an empty run dir.
  --logger tensorboard
  --headless
  "$@"
)

echo "[hs] task      : $TASK"
echo "[hs] envs      : $NUM_ENVS on $DEVICE"
echo "[hs] iterations: $MAX_ITER  (additional iterations when resuming)"
echo "[hs] run        : $EXPERIMENT/$RUN_NAME"
echo "[hs] stdout    : $STDOUT"
echo "[hs] tensorboard: tensorboard --logdir $LOG_DIR"

if [[ -n "${FOREGROUND:-}" || " $* " == *" --viz "* ]]; then
  exec "$PY" "${ARGS[@]}"
fi

# No tmux on this box; setsid detaches so the run survives the shell closing.
nohup setsid "$PY" "${ARGS[@]}" >"$STDOUT" 2>&1 &
echo "[hs] pid       : $!"
echo "[hs] follow    : tail -f $STDOUT"
