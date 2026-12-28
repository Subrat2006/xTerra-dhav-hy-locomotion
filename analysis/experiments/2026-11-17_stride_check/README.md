<!-- Experiment record: goal, changes, command and results for stride_check. -->
# Experiment: stride_check

Created 2026-11-17T18:09:59. Run name `stride_check_20261117_180959`.

## Goal
Short check of the new stride stage: does moving the wheel-overspeed charge from 39 to 43 rad/s let sprint_v2 model_1998 run faster, with falls, self-collisions, cost of transport and yaw tracking unchanged?

## What we are testing and why
Body speed over a grounded wheel is rim speed plus backward leg sweep. model_1998 stops near 6.1 m/s in training because the pay for speed (about 1.6 per m/s) is cancelled by two steep charges: knee speed and wheels above 39 rad/s (2026-11-17_speed_barrier). The wheel charge is ours; the motor keeps positive torque up to 45 rad/s. If that charge is one of the two walls, starting it at 43 rad/s should add up to 0.35 m/s of rim speed within 150 iterations without asking more of the knee.

## How we judge it
Scored against model_1998 with the same tools. PASS: a checkpoint with top speed at 10 kg >= 5.90 m/s (model_1998: 5.63) and no-payload speed >= 6.80 m/s (6.50), 0 falls and 0 self-contacts in the 36-rollout command box, CoT at 3 m/s <= 0.35 (0.32), yaw error <= 0.58 (0.53), pushes 4/4. FAIL: speed gain under 0.15 m/s, or any fall or self-contact in the box.

## What changed
New stage stride = sprint with wheel_speed_limit charged from 43 rad/s on the 45 rad/s no-load speed (was 39 on 40). Nothing else changes. Payload stays 9-11 kg in every episode.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `stride`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1998.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `submission/final.pt`.

## Command
```bash
bash analysis/experiments/2026-11-17_stride_check/train.sh            # background, log to file
bash analysis/experiments/2026-11-17_stride_check/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-17_stride_check
```

## Results
<!-- results:start -->
Run folder: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-17_18-10-09_stride_check_20261117_180959`. Analysed 2026-11-17 18:36.

### Scorecard (flat ground, fixed tests)

| model | payload | top_speed | top_speed_empty | cruise_err | cot | accel_s | brake_s | peak_accel | peak_brake | step_tilt_deg | yaw_err | lat_err | push_ok | terrain_ok | falls | vel_viol_pct | pos_viol_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_final | 10.00 | 1.32 | nan | 0.06 | 0.36 | 1.74 | 0.64 | 3.86 | 6.04 | 7.51 | 0.49 | 0.50 | 4/4 | 2/2 | 1.00 | 0.00 | 0.00 |
| model_50 | 10.00 | 5.61 | 6.49 | 0.36 | 0.33 | 2.26 | 0.92 | 4.13 | 3.37 | 31.80 | 0.49 | 0.50 | 2/4 | 2/2 | 2.00 | 0.57 | 6.63 |
| model_100 | 10.00 | 5.64 | 6.75 | 0.37 | 0.33 | 8.00 | 1.26 | 3.47 | 3.23 | 29.72 | 0.61 | 0.50 | 4/4 | 2/2 | 0.00 | 0.11 | 3.43 |
| model_149 | 10.00 | 5.87 | 6.78 | 0.35 | 0.33 | 8.00 | 0.92 | 3.92 | 3.11 | 27.97 | 0.58 | 0.50 | 4/4 | 2/2 | 0.00 | 0.48 | 3.54 |

Lower is better except top_speed, top_speed_empty (no payload, 8 m/s request) and push_ok/terrain_ok. peak_accel/peak_brake/step_tilt_deg measure the 0->3->0 m/s step.

### Field validation (10 kg load, CPU MuJoCo, seeds 7301 7302)

| model | 100 m dashes finished | short trials finished | outcomes |
|---|---|---|---|
| baseline_final | 0/24 | 6/6 | left_lane 12, self_collision 9, finished 6, tilt 2, trunk_contact 1 |
| model_50 | 8/24 | 0/6 | left_lane 13, finished 8, self_collision 5, trunk_contact 4 |
| model_100 | 5/24 | 3/6 | left_lane 19, finished 8, trunk_contact 2, self_collision 1 |
| model_149 | 6/24 | 3/6 | left_lane 18, finished 9, trunk_contact 3 |

Per 100 m dash (finish time, or failure and distance, per seed):

| trial@request | baseline_final | model_50 | model_100 | model_149 |
|---|---|---|---|---|
| grass_dash@3 | self_collision 15m / self_collision 13m | left_lane 25m / left_lane 21m | left_lane 21m / left_lane 22m | left_lane 58m / left_lane 54m |
| grass_dash@4 | left_lane 19m / left_lane 21m | 28.3s / 28.3s | 28.6s / left_lane 63m | 27.9s / left_lane 80m |
| grass_dash@5 | self_collision 2m / self_collision 2m | 22.5s / 22.4s | 22.4s / left_lane 98m | 22.7s / left_lane 89m |
| grass_dash_damp@3 | self_collision 7m / left_lane 17m | left_lane 28m / left_lane 27m | left_lane 34m / left_lane 31m | 36.9s / left_lane 98m |
| grass_dash_damp@4 | left_lane 21m / left_lane 22m | 28.6s / 29.0s | 29.2s / 29.3s | left_lane 91m / left_lane 53m |
| grass_dash_damp@5 | self_collision 2m / self_collision 2m | 22.6s / 22.6s | 22.6s / left_lane 54m | left_lane 82m / 23.1s |
| marble_dash@3 | left_lane 22m / left_lane 19m | self_collision 9m / self_collision 10m | left_lane 15m / left_lane 16m | left_lane 17m / left_lane 21m |
| marble_dash@4 | left_lane 24m / left_lane 27m | left_lane 58m / left_lane 56m | left_lane 51m / left_lane 55m | left_lane 73m / left_lane 69m |
| marble_dash@5 | self_collision 1m / self_collision 1m | left_lane 65m / left_lane 67m | left_lane 58m / left_lane 65m | 22.6s / 22.6s |
| marble_low_battery@3 | left_lane 18m / left_lane 17m | left_lane 28m / left_lane 29m | left_lane 20m / left_lane 23m | left_lane 29m / left_lane 32m |
| marble_low_battery@4 | left_lane 12m / trunk_contact 4m | trunk_contact 5m / trunk_contact 6m | left_lane 43m / left_lane 41m | trunk_contact 10m / trunk_contact 10m |
| marble_low_battery@5 | tilt 6m / tilt 6m | left_lane 92m / trunk_contact 7m | left_lane 37m / left_lane 35m | trunk_contact 13m / left_lane 22m |

### Training curves (mean of the 50 iterations up to each checkpoint)

| iteration | speed_cap | cap_survival | at_cap_rmse | terrain_level | reward | episode_steps | value_loss | falls | trunk_hits | self_contacts | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 4.2 | 0.2408 | 0.0701 | 0.8637 | 72.4084 | 722.6022 | 0.8721 | 0.0271 | 0.0036 | 0.1586 | 1.409 |
| 100 | 4.2 | 0.8566 | 0.2785 | 2.6147 | 87.467 | 898.535 | 0.979 | 0.0449 | 0.01 | 0.174 | 1.3705 |
| 149 | 4.2 | 0.8486 | 0.3066 | 4.2894 | 81.23 | 906.024 | 0.9626 | 0.034 | 0.0255 | 0.1361 | 1.4074 |
<!-- results:end -->

## Conclusions
Scorecard at an 8 m/s request for every checkpoint (`scorecard.csv`; model_1998 is the starting point):

| checkpoint | top speed, 10 kg | speed, no payload | CoT at 3 m/s | yaw error at 2 m/s | pushes | falls | tilt in 0-3-0 step | joint position violations |
|---|---|---|---|---|---|---|---|---|
| sprint_v2 model_1998 | 5.63 | 6.53 | 0.32 | 0.53 | 4/4 | 0 | 24.9 deg | 2.61% |
| model_25 | 5.60 | 6.46 | 0.35 | 0.58 | 4/4 | 0 | 29.2 | 2.97% |
| model_50 | 5.61 | 6.49 | 0.33 | 0.49 | 2/4 | 2 | 31.8 | 6.63% |
| model_75 | 5.74 | 6.45 | 0.34 | 0.58 | 4/4 | 0 | 30.2 | 4.61% |
| model_100 | 5.64 | 6.75 | 0.33 | 0.61 | 4/4 | 0 | 29.7 | 3.43% |
| model_125 | 5.71 | 6.74 | 0.34 | 0.68 | 4/4 | 0 | 31.7 | 3.54% |
| model_149 | **5.87** | **6.78** | 0.33 | 0.58 | 4/4 | 0 | 28.0 | 3.54% |

Command box (`gate_box.csv`, 42 rollouts per checkpoint, with and without payload, requests up to 12 m/s): model_100, model_125 and model_149 each had 0 falls and 0 self-contacts.

- **What happened:** PARTIAL.
  - Speed rose in 150 iterations: 5.63 to 5.87 m/s with 10 kg and 6.53 to 6.78 m/s without payload (model_149). Both are just under the pass marks of 5.90 and 6.80, and both were still rising at the last checkpoint.
  - The other pass marks hold for model_149: CoT 0.33, yaw error 0.58, pushes 4/4, no fall, and no fall or self-contact in the command box.
  - Three things got worse: tilt in the speed step (24.9 to 28.0 degrees), joint position limits (2.61% to 3.54% of the time), and model_50 fell in two push tests.
  - 100 m field dashes without steering: model_149 finished 6 of 24 (model_1998: 2 of 24), with no self-collision but 3 trunk contacts on low-battery marble. Most failures are still drifting out of the lane.
- **What it means:**
  - The wheel charge at 39 rad/s was one of the two walls. With it at 43 rad/s the wheels on the ground turn faster (2.56 to 2.74 m/s at the rim with 10 kg).
  - The knee is now the wall: it spends 17-35% of the time above 85% of its no-load speed (model_1998: 10-25%).
  - The gain so far, +0.24 m/s, is below the +0.35 m/s the rim could give, and the run was too short to show where it ends.
  - Unverified: whether a long run keeps the balance (tilt and joint limits are drifting the wrong way), and whether wheels at 40-43 rad/s are acceptable on the real motors.
- **Next step:** a full-length stride run from model_1998 at 4096 robots, scored every 50 iterations on the scorecard and the command box. Then a short polish_dr pass with the same wheel line for tilt, joint limits and low-battery falls.
