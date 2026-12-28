<!-- Experiment record: goal, changes, command and results for ft_20_straight_fast_stdfall. -->
# Experiment: ft_20_straight_fast_stdfall

Created 2026-12-01T22:58:52. Run name `ft_20_straight_fast_stdfall_20261201_225852`.

## Goal
ft_17_straight_fast (the wobble charge and the fast pay) with the noise ceiling falling to 0.25 during training. The candidate of the set under the organizers' rule; ft_18_straight_fast_std03 is the same recipe cut to 0.3 at the start.

## What we are testing and why
The organizers' words (2026-12-01): make sure your mean_action_std in training goes under 0.3. The runs capped with --max_std 0.3 hold all 16 noise values at the ceiling from the first step (0.296-0.300 at the end, 0.30 in the log): a flat line that is at 0.3, not under it. Here the ceiling starts at the model's largest noise value (about 2.46) and falls by the same ratio each iteration to 0.25 at iteration 100, then holds for 50 iterations, so the logged mean goes from about 1.2 down to 0.25 and the checkpoints at 100, 125 and 149 are all under 0.3. The policy also keeps its exploration at first and loses it step by step. Capped at once, the plain recipe lost 0.3 m/s on flat ground (ft_14: 4.63 m/s with 10 kg in the slope file, ft_13: 4.91). Not known: whether the organizers read the curve or only the final value, and whether 50 iterations at the final noise are enough. For the two new reward terms see ft_15_straight and ft_16_fast_pay. With the noise still large in the first iterations the policy can explore what the new terms ask for before the ceiling comes down; in ft_18 it has only the small noise from the first step.

## How we judge it
Against ft_18_straight_fast_std03 and ft_17_straight_fast, last checkpoint, 10 kg. The mean action std in the log falls every iteration and reads 0.25 from iteration 100 on. PASS: the marks of ft_17_straight_fast (steady yaw at 3 m/s 0.015 rad/s or less, yaw RMS at 5 m/s 0.12 rad/s or less, 0.2 m/s or more gained on ft_13 with 10 kg, low-speed requests within 0.1 m/s, falls, self-collisions and limit use no higher) hold with speed not more than 0.15 m/s below ft_17's. FAIL: speed at or below ft_18's, or more falls than ft_18.

## What changed
ft_17_straight_fast plus --max_std 0.25 --max_std_fall 100 --entropy_coef 0.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## The set, and how to run it
What the set is, the falling noise ceiling, the order and the commands: `2026-12-01_ft_15_straight/README.md`. Run that folder's launch checks first (step 2b is the one for the ceiling).

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `2026-12-01_ft_18_straight_fast_std03`.

## Command
```bash
bash analysis/experiments/2026-12-01_ft_20_straight_fast_stdfall/train.sh            # background, log to file
bash analysis/experiments/2026-12-01_ft_20_straight_fast_stdfall/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-12-01_ft_20_straight_fast_stdfall
```

## Results
<!-- results:start -->
Not analysed yet.
<!-- results:end -->

## Conclusions
Scored on 2026-12-02, last checkpoint only (model_149). Table: `2026-12-01_ft_15_straight/README.md`, "Results of the set".
- **What happened: the best run of the set, not a full PASS.** The mean action std goes from 1.16 to 0.25 in the log.
  - Held: steady yaw at a 3 m/s request -0.004 rad/s with 10 kg and +0.001 unloaded (mark 0.015; ft_13: +0.035), heading -1.0 deg in the run; 1 and 3 m/s requests give 1.05 and 3.07 m/s; realistic falls 1 of 105 (ft_13: 7, ft_18: 1); no self-collision in the gate box; steps over a joint speed limit 0.02% (ft_13: 0.13%); leg torque at its limit 16.9% of steps (15.4%, inside the 1.2 times mark); speed 0.12 m/s below ft_17 (mark 0.15) and 0.37 above ft_18.
  - Not held: no speed gained on ft_13 (scorecard top speed 4.84 m/s with 10 kg against 4.94; unloaded 4.91 against 5.70), and the yaw RMS at 5 m/s is 0.159 rad/s (mark 0.12; ft_13: 0.170). Its mean is zero: at 5 m/s the robot ends 0.07 m beside its line.
  - Slopes with 10 kg: the only run of the six that climbs the 25 deg low-grip slope at a 3 m/s request (1.58 m/s) and the 15 deg slope at an 8 m/s request (1.88 m/s); 15 deg at 3 m/s: 2.22 m/s.
  - Realistic rollouts: steered dash 29 of 30, pushes 14 of 15, course 14 of 15, open dash 17 of 45 (ft_13: 14); plane dash 3 of 5 finished, 100 m in 18.9 s (the best of the set).
- **What it means:** the two reward terms and the falling ceiling work together: against ft_19 (ceiling only) 0.28 m/s more and 1 fall instead of 6; against ft_17 (terms only) 1 fall instead of 16 and a straight line. It is the candidate of the plain-actor line under the organizers' noise rule. Weak points: it falls on the 25 deg slope at an 8 m/s request (all six do); a 0.5 rad/s turn request on that slope gives 0.07 rad/s (every capped run: 0.06 to 0.11); energy per metre at 5 m/s is 0.518 against 0.481; the stop on the plane takes 13.6 m against 11.0. The capped students are faster on flat ground (ts_6 and ts_7: 5.36 m/s with 10 kg, 6 and 3 falls) but weak on slopes (1.47 and 0.14 m/s on 15 deg at a 3 m/s request). One checkpoint and one seed.
- **Next step:** `2026-12-02_ft_21_straight_fast_stdfall_s42` (is the straight line repeatable?), `2026-12-02_ts_8_student_ramps_stdfall` and `2026-12-02_ts_9_student_straight_fast_stdfall` (the student's speed with this run's slopes and line?). Commands: `2026-12-02_ts_8_student_ramps_stdfall/README.md`.
