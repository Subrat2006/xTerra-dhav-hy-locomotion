<!-- Experiment record: goal, changes, command and results for ft_30_slow_wheel_pull03. -->
# Experiment: ft_30_slow_wheel_pull03

Created 2026-12-03T17:10:01. Run name `ft_30_slow_wheel_pull03_20261203_171001`.

## Goal
The middle value between ft_27 (pull 0.1: follows the slow wheel, loses the slopes) and ft_29 (pull 1.0): the same slow-wheel run with the pull at 0.3.

## What we are testing and why
Not known where between 0.1 and 1.0 the slopes are lost. At 0.3 the student should move more than at 1.0 at requests of 3 and 4 m/s; whether the slopes hold is the open question this run answers. Run it after ft_29, or beside it on a rented GPU.

## How we judge it
Everything with XTERRA_WHEEL_TOP_SPEED=34 against ts_16 model_999 on the same wheel (../2026-12-03_ft_27_slow_wheel_ts16, baseline section). Launch gate in the first iterations of the training log: the line '[INFO] wheels: real top speed lowered from 40 to 33-35 rad/s over 300 iterations', the anchor_coef named below, no Traceback. SLOPES FIRST (a fall disqualifies): no FELL in the 26 slope rows; 15 deg with 10 kg at 3 m/s asked 1.68 m/s or more; a stand request on 15 deg creeping 0.3 m/s or less. NOTHING LOST on flat ground: with 10 kg at 6 / 7 / 8 m/s asked 4.52 / 4.72 / 4.68 m/s or more; unloaded 5.05 / 5.34 / 5.29 or more; side-step at 1.0 m/s 0.85 or more; turn alone at 1.0 / 1.5 rad/s 0.78 / 1.20 or more; no fall in any row; 3 or fewer falls of 105 in the battery for the checkpoint kept. TARGET, 10 kg: requests of 3 and 4 m/s met within 0.15 m/s (ts_16: 3.51 and 4.28). PASS: slopes, nothing lost and the TARGET. PARTIAL: slopes and nothing lost, with the overrun at 3 m/s at least halved (3.25 or less). FAIL: a slope line or a NOTHING LOST line broken at every checkpoint.

## What changed
Against ft_27_slow_wheel_ts16: --anchor_coef 0.3 instead of 0.1. Everything else is the same. Twin of ft_29_slow_wheel_pull1 (1.0).

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 500 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-12-02_20-13-24_ts_16_split6_side1_20261203_012623/model_999.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `submission/final.pt`.

## Command
```bash
bash analysis/experiments/2026-12-03_ft_30_slow_wheel_pull03/train.sh            # background, log to file
bash analysis/experiments/2026-12-03_ft_30_slow_wheel_pull03/train.sh --watch    # foreground + live MuJoCo window
```

## How to run and score it
The steps are in `../2026-12-03_ft_29_slow_wheel_pull1/README.md` ("How to run and score it"): step 1 trains this
run right after ft_29, step 3 scores it with `N=ft_30_slow_wheel_pull03`. Gate in its log: anchor_coef 0.3.

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-12-03_ft_30_slow_wheel_pull03
```

## Results
<!-- results:start -->
Trained on the laptop right after ft_29: 500 iterations in 48 min, gate passed (wheels line, anchor_coef 0.3, no Traceback), noise 0.25. Training curves: free-lane survival 0.80 to 0.78, speed cap 4.2 to 3.8, ramp level 12.58 to 11.84. **Not scored yet**: no slope probe and no row tables (step 3 of ft_29's README with `N=ft_30_slow_wheel_pull03`).
<!-- results:end -->

## Conclusions
- **What happened:** trained, never scored. Set aside on 2026-12-03 (CLAUDE.md item 74).
- **What it means:** its question was whether a looser pull lets the student leave agile_v1's overrun at 3 m/s while the slopes stay. ft_31_three_teachers answered it another way (a third policy for that band, pull 1.0): slopes kept, 3.18 m/s at 3 asked. Whether pull 0.3 keeps the slopes is still unknown.
- **Next step:** none planned. To score it later: step 3 of `2026-12-03_ft_29_slow_wheel_pull1/README.md` with `N=ft_30_slow_wheel_pull03` (about 8 min of CPU).
