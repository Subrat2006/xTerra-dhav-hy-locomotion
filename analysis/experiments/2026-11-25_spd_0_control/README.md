<!-- Experiment record: goal, changes, command and results for spd_0_control. -->
# Experiment: spd_0_control

Created 2026-11-25T22:15:39. Run name `spd_0_control_20261125_221539`.

## Goal
Nothing: the plain agile recipe, as agile_stroke_turn_check. Agile recipe from polish_dr_check model_75, 150 iterations.

## What we are testing and why
With 10 kg the agile stage's policy keeps a diagonal wheel pair on the ground 40% of the time and runs 4.8 m/s; its donor runs 5.2 m/s with almost no pair support. This is one of the one-change twins of the agile recipe that look for speed which does not cost the stance (docs/research/2026-11-25-speed-stability-guide.md, section 5). The control for every spd_* run of this batch, trained and scored on the same machine and code.

## How we judge it
Compared with spd_0_control (same code, same machine, same scoring), at checkpoints 100, 125 and 149. KEEP the change if flat top speed with 10 kg is 0.3 m/s or more above the control AND: realistic falls 2 or fewer of 105, gate box 0 of 42, sideways and turning within 10% of the control, a diagonal pair on the ground at least 25% of the time at top speed, step tilt at most 1 deg above the control, plane stop distance not longer than the control. One seed: a difference under 0.2 m/s or 3 falls is noise. Expected near agile_stroke_turn_check: about 4.7-4.9 m/s with 10 kg, 0 falls.

## What changed
Nothing: the plain agile recipe, as agile_stroke_turn_check. Everything else as agile_stroke_turn_check (1024 robots, seed 41). Flags: none.

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

Code note (2026-11-26): after this folder was created the flat border around the terrain grid was widened from 1 m to 185 m, so robots no longer run off the grid (`2026-11-26_terrain_border_check`, CLAUDE.md item 44). `code_state.diff` here does not show it. Train every run of the batch on the same code.
Code note (2026-11-29): `wheel_placement` in the agile stage now also charges a folded leg under load (`2026-11-29_rear_crouch_probe`, CLAUDE.md item 47). `code_state.diff` here does not show it; a run trained from now on has it. Switch it off for a twin with `--reward_param wheel_placement.free_z=10`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `agile`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-15_17-30-03_polish_dr_check_20261113_212134/model_75.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-15_17-30-03_polish_dr_check_20261113_212134/model_75.pt`.

## Command
```bash
bash analysis/experiments/2026-11-25_spd_0_control/train.sh            # background, log to file
bash analysis/experiments/2026-11-25_spd_0_control/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-25_spd_0_control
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
