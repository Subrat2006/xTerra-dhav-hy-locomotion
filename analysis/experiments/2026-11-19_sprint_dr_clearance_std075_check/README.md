<!-- Experiment record: goal, changes, command and results for sprint_dr_clearance_std075_check. -->
# Experiment: sprint_dr_clearance_std075_check

Created 2026-11-19T22:29:33. Run name `sprint_dr_clearance_std075_check_20261119_222933`.

## Goal
Does a same-side axle clearance charge remove the self-collision falls of sprint_dr_noheadroom_std075_check without costing speed?

## What we are testing and why
In sprint_dr_noheadroom_check and its std 0.75 twin, 13 of 15 and 37 of 38 realistic falls are self-collisions, mostly the same-side front and rear wheels hitting each other. Normal running keeps those axles 0.30 m or more apart (contact at 0.172 m, 2026-11-19_wheel_clearance_probe), and the existing self-contact charge acts only once they touch. A charge that rises from 0.25 m to contact warns earlier and should cost no speed.

## How we judge it
Against sprint_dr_noheadroom_std075_check (same everything but the charge), scored with QUICK=1 scripts/score_experiment.sh. PASS: at most 2 self-collision falls over its last three checkpoints on days 101-115 (twin: 37), realistic falls at most 3 of 105 on at least one checkpoint, top speed with 10 kg within 0.1 m/s of the twin's, steered at least 17/20 and pushes at least 9/10 on days 106-115, clean gate box. FAIL: self-collisions not at least halved, or speed lost by more than 0.2 m/s.

## What changed
As sprint_dr_noheadroom_std075_check plus --reward_weight axle_clearance=-10 (new reward: squared share of the way from 0.25 m to wheel contact, per same-side axle pair).

Code at creation: `code_state.diff` (uncommitted diff against HEAD) and `code_state.txt`.

## Setup
- Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (stage `sprint_dr`), 1024 envs, 150 iterations, seed 41.
- Warm start: logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1998.pt with its speed cap.
- Mirror augmentation: on.
- Baseline for comparison: `analysis/experiments/2026-11-19_sprint_dr_noheadroom_std075_check`.

## Command
```bash
bash analysis/experiments/2026-11-19_sprint_dr_clearance_std075_check/train.sh            # background, log to file
bash analysis/experiments/2026-11-19_sprint_dr_clearance_std075_check/train.sh --watch    # foreground + live MuJoCo window
```

## Analysis
```bash
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-19_sprint_dr_clearance_std075_check
```

## Results
<!-- results:start -->
Not analysed yet.
<!-- results:end -->

## Conclusions
- **What happened:** Not run. Superseded on 2026-11-20 before launch; `train.sh` now stops with a message.
- **What it means:** On 2026-11-20 the training code changed for every run: value targets for episodes that run out of time, a respawn after loading the donor, a NaN fix in the progress reward, and a cap on this clearance charge (at most -0.2 per step; the version in `code_state.diff` here was uncapped). This run would have differed from its baseline twin in all of these at once, so a change in falls could not be credited to the clearance charge.
- **Next step:** The same question, asked fairly: a fresh control and a clearance run on the same new code, `2026-11-20_newppo_control_s41` and `2026-11-20_newppo_clearance_s41` (both on the std 0.75 recipe, which had the most self-collisions to remove).
