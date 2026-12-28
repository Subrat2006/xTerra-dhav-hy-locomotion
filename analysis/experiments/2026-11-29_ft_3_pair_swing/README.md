<!-- Experiment record: goal, changes, command and results for ft_3_pair_swing. -->
# Experiment: ft_3_pair_swing

Created 2026-11-29T22:35:14. Run name `ft_3_pair_swing_20261129_223514`.

## Goal
Do the pay for a diagonal wheel pair on the ground and the charge on high swing lift keep ft_2's stability without its speed loss when every robot stays on the official motors?

## What we are testing and why
ft_2 had 0-1 realistic falls of 105 against the control's 10-11, but 4.4 m/s with 10 kg against 5.1. ft_1, which differs from the control only by the measured motors, lost the same speed (4.0-4.7 m/s), so the loss probably came from the motor option and not from the two rewards. This run is ft_2 without the motor option. The control keeps its speed on the measured motors without having trained on them (5.09-5.13 m/s against 5.06-5.10), so training on the official curve does not cost the hardware dash in simulation.

## How we judge it
Against ft_0_control (same code and seed) and ft_2, last three checkpoints. PASS: 2 or fewer realistic falls of 105 in each, top speed with 10 kg not more than 0.2 m/s under the control's (4.86 m/s or more on the scorecard), clean gate box. PARTIAL: falls as low, speed between ft_2's and that line. FAIL: more than 2 falls. Also read: pair share and ground share at top speed (cot.csv), plane dash finishes, body height at 2 m/s (stance_10kg.txt). One seed.

## What changed
ft_0_control plus --reward_weight sprint_pair=1.0 --reward_weight swing_height=-0.5, which is ft_2 without --bench_motor_fraction.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## The follow-up set, and how to run it
Three runs from agile_wide_v1 model_1500, 150 iterations, 1024 robots, seed 41, official motors only. The control is `2026-11-29_ft_0_control` (same code, same seed; the training code has not changed since it ran).

| Run | Added to the control | Question |
|---|---|---|
| `ft_3_pair_swing` (this one) | `sprint_pair=1.0`, `swing_height=-0.5` | Stability of ft_2 without its speed loss? |
| `ft_4_pair_swing_stand` | ft_3 + `wheel_placement.free_z=0.04` | Body back up at 1-2 m/s? |
| `ft_5_pair_swing_sweep` | ft_3 + `sprint_sweep=1.67`, `sprint_sweep.max_push=2.5` | More speed with the wheels on the ground? |

On the laptop with limits: training about 15 min per run (GPU about 3.9 GB, 4 CPU cores); scoring took about 40 min per run at 8 jobs for the first set and uses no GPU.
```bash
taskset -c 0-3 bash scripts/runpod/run_batch.sh train analysis/experiments/2026-11-29_ft_[345]_*
taskset -c 0-7 env JOBS=8 bash scripts/runpod/run_batch.sh score analysis/experiments/2026-11-29_ft_[345]_*
.venv/bin/python scripts/batch_table.py analysis/experiments/2026-11-29_ft_0_control analysis/experiments/2026-11-29_ft_2_bench_pair_swing analysis/experiments/2026-11-29_ft_[345]_*
# body height at 1 and 2 m/s with 10 kg, saved in each folder (about 1 min)
for E in analysis/experiments/2026-11-29_ft_[345]_*; do R=$(ls -d logs/him_rsl_rl/mjlab/highspeed/phase1/*_$(basename $E | cut -d_ -f2-)_2* | tail -1); PAYLOADS="10" SPEEDS="1 2" OMP_NUM_THREADS=1 taskset -c 0-7 .venv/bin/python analysis/experiments/2026-11-29_rear_crouch_probe/stance_trace.py $(ls $R/model_*.pt | sort -V | tail -3) 2>/dev/null | grep "kg vx" > $E/stance_10kg.txt; cut -c1-64 $E/stance_10kg.txt; done
# wheel gap, stroke window and knee speed of each last checkpoint (about 1 min)
P=logs/him_rsl_rl/mjlab/highspeed/phase1; taskset -c 0-5 env OMP_NUM_THREADS=1 .venv/bin/python analysis/experiments/2026-11-29_gait_room_probe/gait_room.py $(for E in analysis/experiments/2026-11-29_ft_[345]_*; do ls $P/*_$(basename $E | cut -d_ -f2-)_2*/model_149.pt; done) --cmds 2 6 2>/dev/null > analysis/experiments/2026-11-29_gait_room_probe/gait_room_ft345_10kg.txt
```
The new options were started once together for three iterations (`2026-11-29_ft_5_pair_swing_sweep/launch_check.log`).

## Results of the set (2026-11-30, trained and scored on the laptop)
QUICK scoring; values are for model_100 / model_125 / model_149, with 10 kg unless noted. The control is `2026-11-29_ft_0_control`.

| | ft_0_control | ft_3_pair_swing | ft_4_pair_swing_stand | ft_5_pair_swing_sweep |
|---|---|---|---|---|
| Top speed, scorecard (8 m/s request) [m/s] | 5.09 / 5.10 / 5.06 | 4.86 / 4.97 / 5.06 | 4.85 / 4.94 / 4.75 | 4.99 / 4.96 / 5.03 |
| Top speed without payload [m/s] | 5.60 / 5.08 / 5.48 | 5.29 / 5.39 / 5.15 | 5.29 / 5.33 / 4.93 | 5.47 / 5.46 / 5.54 |
| Best speed of the request ladder, official motors [m/s] | 5.17 / 5.11 / 5.12 | 4.97 / 5.09 / 5.07 | 5.11 / 5.14 / 5.03 | 5.05 / 5.09 / 5.15 |
| Best speed of the ladder, measured motors [m/s] | 5.09 / 5.11 / 5.13 | 4.97 / 5.04 / 5.20 | 5.05 / 5.33 / 5.07 | 5.05 / 5.07 / 5.12 |
| Realistic falls of 105 | 11 / 10 / 10 | 16 / 9 / 30 | 7 / 13 / 14 | 5 / 3 / 4 |
| Steered dashes finished of 30 | 27 / 27 / 26 | 26 / 28 / 21 | 28 / 26 / 26 | 24 / 29 / 29 |
| Pushes survived of 15 | 13 / 12 / 13 | 12 / 14 / 11 | 14 / 14 / 13 | 12 / 15 / 13 |
| Joystick course completed of 15 | 11 / 12 / 12 | 9 / 9 / 7 | 12 / 8 / 10 | 10 / 12 / 11 |
| Gate box failures of 42 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Plane dash: 100 m time [s] | 20.3 / 19.2 / 20.2 | 20.1 / 20.2 / 20.2 | 18.8 / 18.8 / 18.5 | 19.0 / 17.9 / 18.7 |
| Plane dash: finished of 5 | 1 / 2 / 1 | 1 / 1 / 1 | 2 / 2 / 3 | 2 / 3 / 2 |
| Plane dash: stop distance [m] | 9.7 / 12.5 / 9.7 | 10.0 / 14.5 / 14.1 | 12.8 / 13.4 / 10.9 | 17.4 / 17.0 / 13.7 |
| Diagonal pair down at top speed (share of time) | 0.35 / 0.37 / 0.37 | 0.40 / 0.39 / 0.37 | 0.40 / 0.36 / 0.43 | 0.35 / 0.37 / 0.39 |
| Leg sweep at top speed [m/s] | 1.91 / 1.93 / 1.88 | 1.73 / 1.79 / 1.83 | 1.74 / 1.77 / 1.59 | 1.83 / 1.79 / 1.83 |
| Swing lift [m] | 0.066 / 0.065 / 0.064 | 0.060 / 0.058 / 0.059 | 0.062 / 0.062 / 0.057 | 0.057 / 0.056 / 0.054 |
| Cost of transport at a 5 m/s request | 0.52 / 0.52 / 0.50 | 0.51 / 0.52 / 0.53 | 0.48 / 0.48 / 0.49 | 0.49 / 0.48 / 0.48 |
| Cost of transport at 3 m/s | 0.363 / 0.362 / 0.366 | 0.366 / 0.379 / 0.352 | 0.367 / 0.361 / 0.360 | 0.349 / 0.353 / 0.354 |
| Body height at a 1 m/s request [m] | 0.40 / 0.40 / 0.40 | 0.39 / 0.38 / 0.41 | 0.42 / 0.41 / 0.41 | 0.39 / 0.39 / 0.38 |
| Body height at a 2 m/s request [m] (mark 0.38) | 0.39 / 0.36 / 0.36 | 0.36 / 0.34 / 0.37 | 0.38 / 0.38 / 0.40 | 0.37 / 0.37 / 0.35 |
| Speed at a 2 m/s request [m/s] | 2.22 / 2.43 / 2.30 | 2.26 / 2.30 / 2.31 | 2.45 / 2.49 / 2.35 | 2.31 / 2.33 / 2.29 |
| Tilt in the 0-3-0 m/s step [deg] | 9.1 / 10.4 / 9.4 | 6.8 / 10.7 / 11.0 | 5.0 / 4.0 / 5.2 | 8.5 / 9.0 / 9.4 |
| Sideways at a 1.0 m/s request [m/s] | 0.94 / 0.93 / 0.93 | 0.89 / 0.93 / 0.94 | 0.89 / 0.88 / 0.91 | 0.89 / 0.88 / 0.89 |
| Turn on the spot at 1.5 rad/s [rad/s] | 1.22 / 1.24 / 1.24 | 1.23 / 1.25 / 1.27 | 1.20 / 1.24 / 1.21 | 1.28 / 1.25 / 1.23 |
| Smallest gap between the wheels of one side at top speed, model_149 [m] | 0.158 | 0.125 | 0.154 | 0.149 |

- **No run passes: none has 2 or fewer realistic falls.** ft_5 is the best of the set (3-5 falls at the control's speed), ft_4 fixes the stance, ft_3 shows the pair pay and the swing charge do almost nothing on the official motors.
- **Speed did not move.** All four runs on the official motors reach 5.0-5.2 m/s on the request ladder, with the same sweep (1.6-1.9 m/s), the same ground time and the knees at 0.89-0.99 of their no-load speed (`gait_room_ft345_10kg.txt`). Flags alone do not get past the knee's speed limit.
- **Every early end is again the front and rear wheel of one side touching:** 101 on the default ground and 16 on the plane in these three runs; with the first set 171 and 29, 167 of the 200 on the right side. No robot tipped over, and no other body pair touched.
- **The fall counts jump between neighbouring checkpoints** (ft_3: 16, 9, 30; ft_4: 7, 13, 14), so with one seed a difference of a factor of two between runs is not shown. ft_5's three checkpoints agree with each other (5, 3, 4), as the control's do (11, 10, 10).
- **Where the wheels meet** (flat probe, 6 m/s request): the front wheel reaches 0.13-0.16 m behind its default place while the rear wheel of the same side lands 0.06-0.10 m ahead of its own. The gap is the 0.365 m of the default stance minus those two reaches.
- **Braking from full speed is weak in all four** (plane stop 10-17 m) and weakest in ft_5; its model_100 did not stop in time in 8 of 105 default-ground trials (the other checkpoints: none).

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt`.

## Command
```bash
bash analysis/experiments/2026-11-29_ft_3_pair_swing/train.sh            # background, log to file
bash analysis/experiments/2026-11-29_ft_3_pair_swing/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-29_ft_3_pair_swing
```

## Results
<!-- results:start -->
The table of the set is above, "Results of the set" (QUICK scoring of the last three checkpoints; `experiment.py analyze` was not run). Stance lines: `stance_10kg.txt`. Wheel gap and knee speed of model_149: `2026-11-29_gait_room_probe/gait_room_ft345_10kg.txt`.
<!-- results:end -->

## Conclusions
**FAIL (2026-11-30): the speed is kept, the stability is not.**
- **What happened, against the marks:**
  - falls: 16, 9 and 30 of 105 (mark 2; control 10-11, ft_2 0-1). Not passed.
  - top speed with 10 kg 4.86-5.06 m/s on the scorecard and 4.97-5.09 on the request ladder (control 5.06-5.10 and 5.11-5.17). Inside the 0.2 m/s allowed.
  - gate box clean; scorecard pushes 4/4.
- **What it means:**
  - ft_2's speed loss came from the measured-motor option, as read on 2026-11-29: without the option the speed is back.
  - ft_2's stability came from that option too, not from the two rewards. On the official motors the pair pay and the swing charge barely change the gait: a diagonal pair is down 0.37-0.40 of the time (control 0.35-0.37; ft_1, which had the motor option and no pair pay, 0.50-0.55), the swing lift is 0.5 cm lower, the cost of transport is the same.
  - The gap between the wheels of one side is smaller than the control's (0.125 m against 0.158 m at top speed, one rollout), which fits the higher fall count. Whether the two rewards cause that or it is run-to-run spread is not shown: one seed, and the three checkpoints differ by a factor of three.
- **Next step:** the two rewards stay in the recipe only because ft_5, the best run, has them; they are not shown to help. `2026-11-30_ft_6_sweep_stand` combines ft_5 and ft_4, `ft_7_sweep_stand_clear` adds a charge on the wheel gap, `ft_8_sweep_stand_s42` repeats ft_6 with another seed.
