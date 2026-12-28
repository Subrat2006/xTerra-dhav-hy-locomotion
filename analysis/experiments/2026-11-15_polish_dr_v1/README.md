<!-- Experiment record: goal, changes, command and results for polish_dr_v1. -->
# Experiment: polish_dr_v1

Created 2026-11-15T18:44:50. Run name `polish_dr_v1_20261115_184450`.

## Goal
Full-length polish_dr run (polish + motor strength, kp/kd error, latency on all joints, slower turf, leg friction, torque_headroom -0.5) from model_1600 at 4096 envs.

## What we are testing and why
polish_dr_check model_75 is the best model so far (0 falls in 105 realistic rollouts, 26.2 s, impacts 4.25 BW), but it came from 75 iterations at 1024 envs and its neighbours swung (field dashes 6-18/24). A full run at 4x the batch should give a stable policy at least as robust, and a better choice of checkpoint. Known limit going in: knee speed saturation (calf saturated 52% of steps at 6 m/s, diagnose_saturation.py) is not addressed by this stage, so torque saturation is not expected to drop much; that fix is a separate run.

## How we judge it
Judge on eval_realworld over days 101-115 (all 7 trials, 105 rollouts) for the best checkpoint (every 50 iterations), against polish_dr_check model_75 (0 falls/105, steered 27/30, median 100 m about 26.2 s, impacts 4.25 BW, torque sat 13.8%). PASS: falls <= 1/105, steered >= 27/30, median 100 m <= 26.2 s, impacts <= 4.5 BW, flat top speed >= 5.0 m/s, field dashes >= 18/24. PARTIAL: as reliable as model_75 but not faster, or faster but more falls. FAIL: best checkpoint worse than model_75 on both falls and 100 m time. Also compared with polish_v1 at matching iterations: polish_dr_v1 should have fewer falls on eval_realworld.

## What changed
Same stage as 2026-11-13_polish_dr_check; 4096 envs instead of 1024, 1000 iterations instead of 150, checkpoints every 50 (--save_interval 50). Identical to polish_v1 except --training_stage polish_dr.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `polish_dr`), 4096 envs, 1000 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1600.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1600.pt`.

## Command
```bash
bash analysis/experiments/2026-11-15_polish_dr_v1/train.sh            # background, log to file
bash analysis/experiments/2026-11-15_polish_dr_v1/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-15_polish_dr_v1
```

## Results
<!-- results:start -->
Not analysed yet.
<!-- results:end -->

## Conclusions
Fill in after the analysis, in plain words:
- **What happened:** the result against "How we judge it", with the numbers.
- **What it means:** why it happened, and what is still unverified.
- **Next step:** what to try next.
