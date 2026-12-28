#!/usr/bin/env bash
# Score a list of checkpoints on the current test suites (scorecard stability_v4, realistic test days 101-115,
# gate box) into ONE folder, then rank them with one number (scripts/rank_models.py). Never writes into the
# checkpoints' own experiment folders, and skips what this folder already has: add a line to models.txt and rerun.
#   bash scripts/score_models.sh analysis/experiments/<folder>    # reads <folder>/models.txt, one checkpoint per line
# CPU only, about 6 min per checkpoint. JOBS = parallel rollouts (default 14, for 16 real cores; not $(nproc) on a pod).
set -euo pipefail
cd "$(dirname "$0")/.."
F="${1:?usage: score_models.sh analysis/experiments/<folder>}"; F="${F%/}"
PY=.venv/bin/python
JOBS="${JOBS:-14}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per rollout worker
mkdir -p "$F/realworld" "$F/gate_box" "$F/logs"
# No home paths in shared files; on EXIT so a failed step still gets scrubbed.
scrub() { find "$F" \( -name '*.log' -o -name '*.csv' \) -exec sed -i "s#$PWD/##g; s#$HOME#~#g" {} +; }
trap scrub EXIT
mapfile -t CKPTS < <(grep -v '^[[:space:]]*\(#\|$\)' "$F/models.txt")
for ck in "${CKPTS[@]}"; do [[ -f "$ck" ]] || { echo "missing checkpoint: $ck"; exit 1; }; done
name() { local run; run=$(basename "$(dirname "$1")"); echo "${run#*_*_}__$(basename "$1" .pt)"; }   # run name without its date

SC=()
for ck in "${CKPTS[@]}"; do grep -qF "$ck," "$F/scorecard.csv" 2>/dev/null || SC+=("$ck"); done
if (( ${#SC[@]} )); then
  echo "scorecard: ${#SC[@]} checkpoints"
  $PY scripts/scorecard_dhav1w.py "${SC[@]}" --top-cmd 8 --jobs "$JOBS" --csv "$F/scorecard.csv" >> "$F/logs/scorecard.log" 2>&1
fi
for ck in "${CKPTS[@]}"; do
  n=$(name "$ck")
  if [[ ! -s "$F/realworld/$n.csv" ]]; then
    echo "realistic days 101-115: $n"
    $PY scripts/eval_realworld.py "$ck" --seeds $(seq 101 115) --out "$F/realworld/$n.csv" --jobs "$JOBS" > "$F/logs/$n.realworld.log" 2>&1
  fi
  if [[ ! -s "$F/gate_box/$n.csv" ]]; then
    echo "gate box: $n"
    $PY analysis/experiments/2026-11-17_leaderboard_proxy/gate_box.py "$ck" --out "$PWD/$F/gate_box/$n.csv" > "$F/logs/$n.gate_box.log" 2>&1
  fi
done
$PY scripts/rank_models.py "$F"
