<!-- Experiment record: goal, changes, command and results for ft_9_stand_straight. -->
# Experiment: ft_9_stand_straight

Created 2026-11-30T04:34:51. Run name `ft_9_stand_straight_20261130_043451`.

## Goal
On the plain recipe of ft_0_control: do a tighter folded-leg allowance and a charge on the sideways speed and yaw rate kept on average give an upright launch and a straight line under forward-only requests, without losing speed?

## What we are testing and why
Measured on ft_0_control (2026-11-30_accel_stance_drift_probe, 10 kg): launching to 4-6 m/s the rear legs fold 12-15 cm, the body drops to 0.33-0.35 m and tilts 9-11 deg; under a forward-only request the robot turns up to 24 deg and ends up to 3 m beside its line in 8 s, worst at a 3 m/s request. The fold is free up to 8 cm (wheel_placement.free_z); with 4 cm ft_4 launched at 5-6 deg with the rear legs 8 cm folded and lost no top speed. The drift is free because the yaw and sideways tracking rewards score single steps, and the trot's own yaw wobble (0.15-0.25 rad/s RMS) is wider than the yaw kernel; mean_tracking (new, 2026-11-30) charges the error of the 1 s mean instead. No pair pay, swing charge or sweep change: this is ft_0 plus the two fixes (team decision 2026-11-30).

## How we judge it
Against ft_0_control (same seed), last three checkpoints, 10 kg. PASS: launch to 5 m/s (accel_drift.py) with peak tilt 7 deg or less, body not under 0.36 m and the loaded rear wheels lifted 0.09 m or less; under forward-only requests of 1 to 6 m/s the heading turns 3 deg or less in the 8 s run in every case, with and without payload; best speed of the request ladder with 10 kg not more than 0.15 m/s under the control's 5.11-5.17; body at 0.38 m or higher at a 2 m/s request; sideways at 1.0 m/s 0.85 or more and turning at 1.5 rad/s 1.15 or more; realistic falls not more than the control's 10-11 of 105; clean gate box. PARTIAL: one of launch and drift fixed. FAIL: more than 0.3 m/s lost, or side-steps or turns lost. One seed.

## What changed
ft_0_control plus --reward_param wheel_placement.free_z=0.04 --reward_weight mean_tracking=-1.0 (new reward term, sideways and yaw axes).

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## The set, and how to run it
Three runs on the plain recipe of `2026-11-29_ft_0_control` (team decision 2026-11-30: improve that one), from agile_wide_v1 model_1500, 150 iterations, 1024 robots, seed 41, official motors. The control is ft_0 itself: the code change of 2026-11-30 adds one reward term at weight 0 to the agile stage and leaves its recipe as it was.

| Run | Added to the control | Question |
|---|---|---|
| `ft_9_stand_straight` (this one) | `wheel_placement.free_z=0.04`, `mean_tracking=-1.0` | Upright launch and a straight line under forward-only requests, at the control's speed? |
| `ft_10_stand_straight_vx` | ft_9 + `mean_tracking.vx_scale=0.5` | Does the overrun of 2-4 m/s requests go? |
| `ft_11_stand_straight_clear` | ft_9 + `axle_clearance=-10`, `axle_clearance.min_dist=0.36` | Do the wheel-to-wheel contacts go, without a speed loss? |

On the laptop with limits: training about 15 min per run (GPU about 3.9 GB, 4 CPU cores); scoring about 40 min per run at 8 jobs, no GPU.
```bash
taskset -c 0-3 bash scripts/runpod/run_batch.sh train analysis/experiments/2026-11-30_ft_{9,10,11}_*
taskset -c 0-7 env JOBS=8 bash scripts/runpod/run_batch.sh score analysis/experiments/2026-11-30_ft_{9,10,11}_*
.venv/bin/python scripts/batch_table.py analysis/experiments/2026-11-29_ft_0_control analysis/experiments/2026-11-29_ft_4_* analysis/experiments/2026-11-30_ft_{9,10,11}_*
# launch stance and drift under forward-only requests, last three checkpoints of each run (about 4 min, 6 cores)
P=logs/him_rsl_rl/mjlab/highspeed/phase1; taskset -c 0-5 env OMP_NUM_THREADS=1 .venv/bin/python analysis/experiments/2026-11-30_accel_stance_drift_probe/accel_drift.py $(for E in analysis/experiments/2026-11-30_ft_{9,10,11}_*; do ls $P/*_$(basename $E | cut -d_ -f2-)_2*/model_{100,125,149}.pt; done) 2>/dev/null > analysis/experiments/2026-11-30_accel_stance_drift_probe/accel_drift_ft9_11.txt
# body height at 1 and 2 m/s with 10 kg, saved in each folder (about 1 min)
for E in analysis/experiments/2026-11-30_ft_{9,10,11}_*; do R=$(ls -d logs/him_rsl_rl/mjlab/highspeed/phase1/*_$(basename $E | cut -d_ -f2-)_2* | tail -1); PAYLOADS="10" SPEEDS="1 2" OMP_NUM_THREADS=1 taskset -c 0-7 .venv/bin/python analysis/experiments/2026-11-29_rear_crouch_probe/stance_trace.py $(ls $R/model_*.pt | sort -V | tail -3) 2>/dev/null | grep "kg vx" > $E/stance_10kg.txt; cut -c1-64 $E/stance_10kg.txt; done
# wheel gap, stroke window and knee speed of each last checkpoint (about 1 min)
P=logs/him_rsl_rl/mjlab/highspeed/phase1; taskset -c 0-5 env OMP_NUM_THREADS=1 .venv/bin/python analysis/experiments/2026-11-29_gait_room_probe/gait_room.py $(for E in analysis/experiments/2026-11-30_ft_{9,10,11}_*; do ls $P/*_$(basename $E | cut -d_ -f2-)_2*/model_149.pt; done) --cmds 2 6 2>/dev/null > analysis/experiments/2026-11-29_gait_room_probe/gait_room_ft9_11_10kg.txt
```
All new options were started once together for three iterations (`2026-11-30_ft_10_stand_straight_vx/launch_check.log`).

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt`.

## Command
```bash
bash analysis/experiments/2026-11-30_ft_9_stand_straight/train.sh            # background, log to file
bash analysis/experiments/2026-11-30_ft_9_stand_straight/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-30_ft_9_stand_straight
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
