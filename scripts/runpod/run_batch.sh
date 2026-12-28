#!/usr/bin/env bash
# Train a list of experiment folders one after another, or score the ones that have finished.
# Runs on the pod or on your own machine, from any directory.
#
#   bash scripts/runpod/run_batch.sh train analysis/experiments/2026-11-25_spd_* analysis/experiments/2026-11-25_keep_*
#   bash scripts/runpod/run_batch.sh score analysis/experiments/2026-11-25_spd_* analysis/experiments/2026-11-25_keep_*
#
# train: one run at a time, in the foreground, output in logs/batch_<folder>.log. A folder whose run
#        already has its last checkpoint is skipped, so the same command continues a batch after a
#        pod restart. A failed run is reported and the batch goes on.
# score: QUICK scoring (scripts/score_experiment.sh, last three checkpoints, about 25 min each at
#        JOBS=14) of every folder that has finished training and has no cot.csv yet. Run it again
#        later for the rest; it never scores a folder twice. JOBS = CPU cores you really have.
#        LAST_N=1 in front scores only the last checkpoint (about 10 min each); for all three later,
#        delete the folder's cot.csv and run score again.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
MODE="${1:?usage: run_batch.sh train|score EXPERIMENT_FOLDER...}"; shift
[[ "$MODE" == train || "$MODE" == score ]] || { echo "first argument must be train or score"; exit 1; }
PY=.venv/bin/python

finished() {   # does the run of experiment folder $1 have its last checkpoint?
  local name iters run
  read -r name iters < <($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['run_name'], d['iterations'])" "$1/experiment.json")
  run=$(ls -d logs/him_rsl_rl/mjlab/highspeed/phase1/*_"$name" 2>/dev/null | tail -1)
  [[ -n "$run" && -f "$run/model_$((iters - 1)).pt" ]]
}

for E in "$@"; do
  E="${E%/}"
  [[ -f "$E/experiment.json" ]] || { echo "skip $E: not an experiment folder"; continue; }
  if [[ "$MODE" == train ]]; then
    if finished "$E"; then echo "skip $E: already trained"; continue; fi
    echo "$(date +%H:%M) training $E"
    bash scripts/runpod/train_experiment.sh "$E" > "logs/batch_$(basename "$E").log" 2>&1 \
      || echo "FAILED: $E (see logs/batch_$(basename "$E").log)"
  else
    if [[ -f "$E/cot.csv" ]]; then echo "skip $E: already scored"; continue; fi
    if ! finished "$E"; then echo "skip $E: training not finished"; continue; fi
    echo "$(date +%H:%M) scoring $E"
    QUICK=1 bash scripts/score_experiment.sh "$E" || echo "FAILED scoring: $E (see the .log files in it)"
  fi
done
echo "$(date +%H:%M) batch $MODE pass done"
