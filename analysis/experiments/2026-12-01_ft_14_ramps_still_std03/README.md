<!-- Experiment record: goal, changes, command and results for ft_14_ramps_still_std03. -->
# Experiment: ft_14_ramps_still_std03

Created 2026-12-01T20:07:08. Run name `ft_14_ramps_still_std03_20261201_200708`.

## Goal
ft_13_ramps_still with the training noise capped at 0.3: the plain actor, no teacher. The organizers said on 2026-12-01 that the mean action std must go to 0.3 or less in training; every checkpoint of this line trains at about 1.2. This run is the control of the capped students (ts_6, ts_7): it shows what the cap does by itself.

## What we are testing and why
Scoring and the robot run the policy without noise, while training optimizes it under noise of 1.2 (most outputs near 0.8, a few near 2.4). Under a cap of 0.3 with the entropy bonus off, PPO optimizes nearly the policy that is deployed. Earlier tests: with realistic motors a cap at 0.5 removed the realistic falls at no speed cost (sprint_dr_anneal_check), without them it cost 0.4-0.6 m/s (noise_anneal_check). The cap is applied at the load, so the noise does not come down gradually; if that hurts, the next step is a cap that falls over the first iterations.

## How we judge it
Against ft_13_ramps_still (same recipe and seed, noise about 1.2), last three checkpoints, 10 kg. The mean action std is 0.30 or less in the log. PASS: flat best speed not more than 0.15 m/s lower, no slope row of slope_probe.py worse by more than 0.1 m/s or 0.1 rad/s, realistic falls and self-collisions no more. BETTER if falls or self-collisions are clearly fewer (more than 3 of 105) or the start tilt is lower. FAIL if speed drops by more than 0.3 m/s. And for the students: ts_6 and ts_7 count as a gain of the teacher only if they beat this run, not only ft_13.

## What changed
ft_13_ramps_still plus --max_std 0.3 --entropy_coef 0.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-29_07-44-41_agile_wide_v1_20261126_224609/model_1500.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `2026-12-01_ft_13_ramps_still`.

## Command
```bash
bash analysis/experiments/2026-12-01_ft_14_ramps_still_std03/train.sh            # background, log to file
bash analysis/experiments/2026-12-01_ft_14_ramps_still_std03/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-12-01_ft_14_ramps_still_std03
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
