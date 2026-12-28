#!/usr/bin/env bash
# Watch a DHAV-1W high-speed policy run in mjlab's training environment.
#
#   scripts/play_hs_dhav1w.sh <checkpoint.pt>                   # MuJoCo window
#   scripts/play_hs_dhav1w.sh <checkpoint.pt> --viewer viser    # browser view
#   scripts/play_hs_dhav1w.sh <checkpoint.pt> --num-envs 8      # extra args pass through
#
# This is for looking only and writes no metrics; use eval_hs_dhav1w.sh for those.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint.pt> [extra play args...]" >&2
  exit 2
fi
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }
# Resolve against the caller's directory before moving to the repo root.
CKPT="$(realpath -- "$CKPT")"
cd "$REPO"

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1}"

# The passive viewer can close itself after a few seconds under Wayland.
export PYGLFW_LIBRARY_VARIANT=x11
unset WAYLAND_DISPLAY

exec "$PY" scripts/mjlab/play.py "$TASK" --checkpoint-file "$CKPT" --num-envs 4 "$@"
