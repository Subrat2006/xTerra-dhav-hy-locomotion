<!-- Experiment record: goal, changes, command and results for ft_6_sweep_stand. -->
# Experiment: ft_6_sweep_stand

Created 2026-11-30T04:07:39. Run name `ft_6_sweep_stand_20261130_040739`.

> **On hold (2026-11-30), not trained.** We chose to improve the plain recipe of ft_0_control instead of ft_5's. The set that replaces this one is `2026-11-30_ft_9_stand_straight`, `ft_10_stand_straight_vx` and `ft_11_stand_straight_clear`; the wheel-gap test of ft_7 is ft_11 there. This folder's command still works if the ft_5 recipe is wanted later.

## Goal
Do the two changes that helped in the second fine-tune set work together: the longer sweep pay (ft_5: fewest falls at the control's speed) and the tighter folded-leg allowance (ft_4: body back up at 1-2 m/s)?

## What we are testing and why
ft_5_pair_swing_sweep had 3-5 realistic falls of 105 at 4.96-5.03 m/s with 10 kg (control: 10-11 falls at 5.06-5.10) but rolls at a 2 m/s request with the body at 0.35-0.37 m. ft_4_pair_swing_stand rolls at 0.38-0.40 m with half the start tilt and no speed lost, with 7-14 falls. Each is one change on ft_3; this run has both. It is the candidate recipe for a longer run. The pair pay and the swing charge are kept only because ft_5 has them; ft_3 showed they barely change the gait.

## How we judge it
Against ft_5_pair_swing_sweep and ft_4_pair_swing_stand, last three checkpoints. PASS: body at 0.38 m or higher at a 2 m/s request with 10 kg in all three (stance_10kg.txt); best speed of the request ladder with 10 kg (cot.csv) 5.0 m/s or more; 2 or fewer realistic falls of 105 in each; sideways at 1.0 m/s 0.85 or more and turning at 1.5 rad/s 1.15 or more; clean gate box. PARTIAL: 3-5 falls (ft_5's level) with the rest passed. FAIL: more than 5 falls in any checkpoint, or the body under 0.36 m, or the ladder speed under 4.8 m/s. Read the fall counts with ft_8_sweep_stand_s42 (this run with another seed): a difference smaller than the one between the two seeds is not shown.

## What changed
ft_5_pair_swing_sweep plus --reward_param wheel_placement.free_z=0.04 (the one change of ft_4).

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## The third set, and how to run it
Three runs from agile_wide_v1 model_1500, 150 iterations, 1024 robots, official motors only. The training code has not changed since `2026-11-29_ft_0_control` and the second set ran, so their numbers compare.

| Run | Recipe | Question |
|---|---|---|
| `ft_6_sweep_stand` (this one) | ft_5 + `wheel_placement.free_z=0.04` | Do the fewest falls (ft_5) and the upright stance (ft_4) come together? |
| `ft_7_sweep_stand_clear` | ft_6 + `axle_clearance=-10`, `axle_clearance.min_dist=0.36` | Do the wheel-to-wheel contacts go, without a speed loss? |
| `ft_8_sweep_stand_s42` | ft_6 with seed 42 | How much do falls and speed move between two seeds? |

On the laptop with limits: training about 15 min per run (GPU about 3.9 GB, 4 CPU cores); scoring about 40 min per run at 8 jobs, no GPU.
```bash
taskset -c 0-3 bash scripts/runpod/run_batch.sh train analysis/experiments/2026-11-30_ft_[678]_*
taskset -c 0-7 env JOBS=8 bash scripts/runpod/run_batch.sh score analysis/experiments/2026-11-30_ft_[678]_*
.venv/bin/python scripts/batch_table.py analysis/experiments/2026-11-29_ft_0_control analysis/experiments/2026-11-29_ft_[45]_* analysis/experiments/2026-11-30_ft_[678]_*
# body height at 1 and 2 m/s with 10 kg, saved in each folder (about 1 min)
for E in analysis/experiments/2026-11-30_ft_[678]_*; do R=$(ls -d logs/him_rsl_rl/mjlab/highspeed/phase1/*_$(basename $E | cut -d_ -f2-)_2* | tail -1); PAYLOADS="10" SPEEDS="1 2" OMP_NUM_THREADS=1 taskset -c 0-7 .venv/bin/python analysis/experiments/2026-11-29_rear_crouch_probe/stance_trace.py $(ls $R/model_*.pt | sort -V | tail -3) 2>/dev/null | grep "kg vx" > $E/stance_10kg.txt; cut -c1-64 $E/stance_10kg.txt; done
# wheel gap, stroke window and knee speed of each last checkpoint (about 1 min)
P=logs/him_rsl_rl/mjlab/highspeed/phase1; taskset -c 0-5 env OMP_NUM_THREADS=1 .venv/bin/python analysis/experiments/2026-11-29_gait_room_probe/gait_room.py $(for E in analysis/experiments/2026-11-30_ft_[678]_*; do ls $P/*_$(basename $E | cut -d_ -f2-)_2*/model_149.pt; done) --cmds 2 6 2>/dev/null > analysis/experiments/2026-11-29_gait_room_probe/gait_room_ft678_10kg.txt
```
The starting checkpoint itself is scored by `2026-11-30_base_model_1500_score` (about 10 min, CPU), so the falls of these runs can be read against the falls they started with.

The new options were started once together for three iterations (`2026-11-30_ft_7_sweep_stand_clear/launch_check.log`).

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt`.

## Command
```bash
bash analysis/experiments/2026-11-30_ft_6_sweep_stand/train.sh            # background, log to file
bash analysis/experiments/2026-11-30_ft_6_sweep_stand/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-30_ft_6_sweep_stand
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
