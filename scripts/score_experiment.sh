#!/usr/bin/env bash
# Score one experiment's training run with the standard tools: analyze, scorecard, realistic
# evaluation (days 101-105 for every checkpoint, days 106-115 for the last three), gate box, and for
# the last three checkpoints a flat-plane dash and the speed split (cot_probe).
# CPU only, about 50 min. Usage (any directory):
#   bash scripts/score_experiment.sh analysis/experiments/<date>_<name>
#   QUICK=1 bash scripts/score_experiment.sh ...   # last three checkpoints, no analyze: about 20 min
#   EVERY=250 bash scripts/score_experiment.sh ...  # a long run: checkpoints at multiples of 250, plus the last three
#   LAST_N=1 QUICK=1 bash scripts/score_experiment.sh ...  # first look at many runs: only the last checkpoint, about 10 min
# JOBS sets the parallel rollouts (default 14, sized for a 16-core machine).
set -euo pipefail
cd "$(dirname "$0")/.."
E="${1:?usage: score_experiment.sh analysis/experiments/<date>_<name>}"; E="${E%/}"
PY=.venv/bin/python
# One BLAS thread per rollout worker: on a pod, 83 workers x 64 OpenBLAS threads hit the thread limit (2026-11-20).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# No home paths in files that get shared; on EXIT so a failed step still gets scrubbed.
trap 'sed -i "s#$PWD/##g; s#$HOME#~#g" "$E"/*.log "$E"/*.csv 2>/dev/null || true' EXIT
RUN_NAME=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['run_name'])" "$E/experiment.json")
R=$(ls -d logs/him_rsl_rl/mjlab/highspeed/phase1/*_"$RUN_NAME" 2>/dev/null | tail -1 || true)
# Scoring a run that was never pulled silently scored nothing on 2026-11-19.
[[ -n "$R" ]] && ls "$R"/model_*.pt >/dev/null 2>&1 || { echo "no checkpoints for $RUN_NAME: did the run finish, and was it pulled?"; exit 1; }
JOBS="${JOBS:-14}"
ALL=$(ls "$R"/model_*.pt | sort -V)
LAST=$(echo "$ALL" | tail -"${LAST_N:-3}")
EVERY="${EVERY:-25}"
if [[ -n "${QUICK:-}" ]]; then ALL=$LAST; else
  ALL=$({ echo "$ALL" | awk -v n="$EVERY" '{ i = $0; sub(/.*model_/, "", i); sub(/[.]pt$/, "", i); if (i % n == 0) print }'; echo "$LAST"; } | sort -Vu)
fi
echo "scoring $R ($(echo "$ALL" | wc -l) checkpoints)"
if [[ -z "${QUICK:-}" ]]; then   # analyze already runs the scorecard on these checkpoints
  $PY scripts/experiment.py analyze "$E" --every "$EVERY" --top-cmd 8 --jobs "$JOBS" > "$E/analyze.log" 2>&1
else
  $PY scripts/scorecard_dhav1w.py $ALL --top-cmd 8 --jobs "$JOBS" --csv "$E/scorecard.csv" > "$E/scorecard.log" 2>&1
fi
$PY scripts/eval_realworld.py $ALL --out "$E/realworld.csv" --jobs "$JOBS" > "$E/realworld.log" 2>&1
$PY scripts/eval_realworld.py $LAST --seeds $(seq 106 115) --out "$E/realworld_days106-115.csv" --jobs "$JOBS" > "$E/realworld_days106-115.log" 2>&1
$PY analysis/experiments/2026-11-17_leaderboard_proxy/gate_box.py $ALL --out "$PWD/$E/gate_box.csv" > "$E/gate_box.log" 2>&1
# Flat-plane dash on the last three: the realistic 100 m time that can tell fast from slow (see eval_realworld.py).
$PY scripts/eval_realworld.py $LAST --ground plane --trials dash_steered@6 --out "$E/realworld_plane.csv" --jobs "$JOBS" > "$E/realworld_plane.log" 2>&1
# Speed split and energy on the flat scene for the last three, with the official and the bench-measured leg motors.
$PY analysis/experiments/2026-11-25_cot_speed_probe/cot_probe.py $LAST --bench-motor --out "$E/cot.csv" --jobs "$JOBS" > "$E/cot.log" 2>&1
echo "done: $E (summary.md, scorecard.csv, realworld_summary.csv, realworld_days106-115_summary.csv, gate_box.csv, realworld_plane_summary.csv, cot.csv)"
