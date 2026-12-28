<!-- Experiment record: the independent, realistic evaluation (eval_realworld.py) and its baseline scores on our reference checkpoints. Non-training check. -->
# Experiment: realworld_eval (non-training check)

Created 2026-11-12.

## Goal
Build an evaluation that is independent of the training environment and closer to the real robot and the real dash. Score the reference checkpoints on it, so the polish runs have a fair target that training can't game.

## What we are testing and why
Our existing evaluation can't separate real robustness from overfitting to training:
- `validate_field.py` builds its turf from the same contact bands and noise generator as the training terrain.
- All three existing tools (scorecard, validate_field, hardware check) use perfect sensors, perfect motors, no command latency and a fixed command with nobody steering.

Hardware is 60% of the score. We need to see how a policy behaves when the world is *not* what it was trained on.

`scripts/eval_realworld.py` shares only the organizers' robot XML and the deploy.yaml contract with everything else. It imports no training terrain, surface or reward code. Each seed is one "test day": one pitch and one physical robot build, used for every trial that day. Default days are 101–105, never used anywhere else.

**What each test day adds:**

| Effect | Real-world eval | Training (for comparison) |
|---|---|---|
| IMU | mounted 0.5–2° off, gyro bias ±0.05 rad/s, noise σ 0.03, attitude filter lag 30 ms | uniform noise ±0.2 gyro / ±0.05 gravity, no mount error, no lag |
| Encoders | 14-bit quantisation, offset ±0.02 rad | ±0.01 noise, ±0.015 offset |
| Joint velocity | 10 ms filter lag, noise σ 0.3 rad/s | ±0.5 uniform noise, no lag |
| Motors | strength 85–100% per joint, battery 88–97% under load | nominal strength; battery sag in the field stage only |
| Gains | kp and kd off by ±15% per joint (wheel kd never above nominal) | exact |
| Latency | fixed 10–25 ms on **all** joints | legs 5–20 ms, wheels none |
| Joint friction | legs 0.3–0.6 N·m, wheel drag 0.25–0.40 N·m | XML 0.2 N·m |
| Payload | 9–11 kg, centre of mass 4–7 cm off-centre in x and y, 0–6 cm higher, rigid | 9–11 kg, ±7 cm / +14 cm, sprung strap |
| Pitch | own generator: 10–30 m undulations, 1–2 cm RMS random-wave unevenness, divots and clumps, 0.8–1.5% drainage camber | the training turf generator |
| Grip | changes every 10 m (0.55–0.85), two damp patches (0.30–0.45); rolling resistance 0.004–0.010 | per-episode bands; rolling 0.002–0.006 on turf |
| Operator | thumb ramp 0.6 s; steered trials: human-like loop with 0.25 s reaction, 0.5 rad/s limit, deadband | a fixed command |
| Finish | stick released at 100 m: must stop within 6 s, without falling or leaving the lane | none |

**Trials per day:**
- `dash_open@4/5/6`: 100 m with no steering, like a sim evaluator. Must stay inside ±4 m.
- `dash_steered@5/6`: 100 m with the operator steering, like the real dash.
- `push@5`: steered, with 250 N for 0.1 s from the side at the 40 m mark (side alternates by day).
- `joystick_course`: 40 s of raw joystick steps (0–6 m/s, some sideways, some turning) on a wide pitch. Measures tracking error and falls.

**Fail rules** (same as validate_field):
- tilt ≥ 70°
- any self-collision
- trunk contact
- leaving the lane
- no stop within 6 s after the line

## How we judge it
This is a tool check, not a pass/fail on a policy. The tool is fit for purpose if:
1. its terrain is built correctly (test: compiled ground equals the generated heights, seams included)
2. it is reproducible per seed (test)
3. it separates the checkpoints we know differ (final.pt, field_v1 m1300, sprint_v2 m1200/m1600/m1998)

The baseline scores become the targets for the polish runs.

## Command
```bash
.venv/bin/python scripts/eval_realworld.py submission/final.pt \
  logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-06_14-31-34_field_v1_20261106_142108/model_1300.pt \
  logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_14-51-24_sprint_v2_20261111_012006/model_1200.pt \
  logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1600.pt \
  logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-11_19-01-25_sprint_v2_20261111_012006/model_1998.pt \
  --jobs 14 --out analysis/experiments/2026-11-12_realworld_eval/realworld.csv
.venv/bin/python -m unittest tests.test_realworld_eval
```
It takes about 5 minutes for 5 checkpoints on 16 CPU cores.

## Bugs found while building it
- MuJoCo rescales every heightfield to the range 0–1. With a shared height range, each 10 m segment was stretched differently: the start was no longer at ground level, and the seams had steps.
  - The first smoke run had model_1600 stuck at 0.3 m.
  - Fixed by giving each segment its own height range and offset. `tests/test_realworld_eval.py` now checks the compiled ground against the generated heights.

## Results
Five test days (seeds 101-105) x 7 trials per checkpoint. `realworld.csv` has one row per rollout and `realworld_summary.csv` one row per checkpoint.

| model | open dash | steered dash | push | course | falls /35 | median 100 m (s) | best (s) | stop (m) | impact p99 (BW) | leg torque sat. | leg speed >85% | course vx / wz RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| final.pt | 0/15 | 0/10 | 0/5 | 1/5 | 30 | - | - | - | 1.09 | 1.8% | 0.0% | 1.37 / 0.29 |
| field_v1 m1300 | 0/15 | 8/10 | 5/5 | 5/5 | 2 | 29.10 | 27.68 | 3.73 | 3.66 | 2.5% | 0.2% | 1.28 / 0.24 |
| sprint_v2 m1200 | 2/15 | 8/10 | 4/5 | 3/5 | 3 | 27.55 | 27.13 | 4.58 | 5.73 | 12.5% | 1.9% | 0.96 / 0.36 |
| **sprint_v2 m1600** | 4/15 | 9/10 | 4/5 | 4/5 | 4 | 27.37 | 26.07 | 5.28 | 5.38 | 13.5% | 3.1% | 0.86 / 0.33 |
| sprint_v2 m1998 | 3/15 | 10/10 | 5/5 | 3/5 | 2 | 27.34 | 26.27 | 4.94 | 4.95 | 14.0% | 2.8% | 0.97 / 0.35 |

"falls" counts tilt, trunk contact, self-collision and invalid physics. Every open-dash failure of the field and sprint models is `left_lane`, with median drift at the 4 m limit.

**Ablation** (`ablate_effects.py`, `ablate_effects.csv`): model_1600, `dash_steered@6`, the same 5 days, one effect off at a time.

| variant | finished | median 100 m |
|---|---|---|
| all effects | 5/5 | 27.37 s |
| no sensor errors | 5/5 | 27.84 s |
| no latency | 3/5 | 28.93 s |
| no motor weakness | 3/5 | **25.93 s** |
| no gain errors | 4/5 | 26.92 s |
| flat pitch | 4/5 | 27.20 s |
| only pitch + payload (all robot and sensor effects off) | 3/5 | 29.38 s |

The finish counts don't change monotonically: with 5 days, 1-2 finishes either way is noise. Zero latency and perfect sensors are also outside what the policy trained on (training always had 5-20 ms leg delay and input noise).

## Conclusions
- **What happened:**
  - **The tool works and separates the checkpoints.**
    - final.pt (the wheel-only submission) falls in 30 of 35 rollouts.
    - field_v1 and the sprint checkpoints finish most steered dashes and survive the push.
    - The terrain test passes (compiled ground equals the generated heights, seams included), and results are reproducible per day.
  - **Flat-ground top speed does not carry over to realistic turf.**
    - The sprint checkpoints reach 5.3-5.6 m/s on the flat scorecard, but run 100 m (operator-steered, from standing) in a median of about 27.4 s. That is an average of 3.65 m/s, only about 1.7 s faster than field_v1 m1300 (29.1 s).
    - The flat-pitch ablation shows the bumps are not the cause.
    - The motor curve shows that turf rolling resistance, wheel drag and joint friction alone pull the wheels' top rim speed from 3.44 to about 3.0-3.25 m/s. Weaker motors cost another ~1.4 s.
  - **The sprint gait's hardware costs grow with realistic motors.**
    - Leg torque is at its limit 12.5-14% of the time (m1300: 2.5%).
    - Peak impacts are 5-5.7 body weights at the 99th percentile (m1300: 3.7).
  - **Open-loop lane keeping fails for every policy.** No model keeps a ±4 m lane for 100 m without steering once the IMU is mounted 0.5-2° off and the pitch has a camber.
  - **With steering, sprint m1600 and m1998 are as reliable as field_v1 m1300 or better** (9-10/10 steered, 4-5/5 push).
- **What it means:**
  - For the real dash, the gain from sprint_v2 is real but small, about 6% in time. It is paid for with far more torque saturation and impact.
  - The biggest real-world speed losses (rolling resistance, drag, motor strength) are things training never randomised.
  - **Unverified:** every number here is a calibrated guess, not a measurement from the real robot:
    - turf rolling resistance 0.004-0.010
    - wheel drag 0.25-0.40 N·m
    - motor strength 85-100%
    - battery 88-97%
  - The most valuable hardware measurements would be:
    - the robot's top speed on turf with wheels only
    - a free-wheel spin-down
    - one timed 100 m

    With those, this world can be calibrated.
  - The joystick course (raw steps up to 6 m/s and turns) is completed 3-5/5 by the field and sprint models. Its tracking error is large for all of them (vx RMSE 0.86-1.28 m/s), partly because no model can reach 6 m/s on this turf.
- **Next step:**
  - Use this evaluation, with these baselines, as the target for `2026-11-12_polish_check`.
  - After that: randomise rolling resistance, wheel drag, motor strength and latency in training (the effects this ablation shows matter).
  - Get one hardware calibration run to replace the guessed values.
