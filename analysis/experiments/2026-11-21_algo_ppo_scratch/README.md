<!-- Experiment record: goal, changes, command and results for algo_ppo_scratch. -->
# Experiment: algo_ppo_scratch

Created 2026-11-21T15:18:29. Run name `algo_ppo_scratch_20261121_151829`.

## Goal
Algorithm ablation, PPO arm: our PPO recipe trained from scratch, as the reference for FastTD3 and FastSAC.

## What we are testing and why
PPO is our production algorithm; it needs many samples but is stable. It sets the baseline the off-policy methods must beat on samples or wall-clock.

## How we judge it
Judged against the other two arms of the algorithm ablation (same stage, robots, seed and environment steps): learning curves against environment steps and wall-clock (speed cap, episode length, velocity tracking error, falls), then the final and best checkpoints scored with scripts/score_models.sh (safe dash speed). No pass mark: this is a comparison for the report. One seed only, so differences smaller than the spread between checkpoints are not conclusive.

## What changed
PPO (XTerraPPO, symmetry on), from scratch on the robust stage.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `robust`), 1024 envs, 1500 iterations, seed 41.
- Warm start: none (from scratch).
- Mirror augmentation: on.
- Baseline for comparison: `submission/final.pt`.

## Command
```bash
bash analysis/experiments/2026-11-21_algo_ppo_scratch/train.sh            # background, log to file
bash analysis/experiments/2026-11-21_algo_ppo_scratch/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-21_algo_ppo_scratch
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
