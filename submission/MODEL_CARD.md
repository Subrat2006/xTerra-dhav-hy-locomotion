<!-- Model card for submission/final.pt (ft_32_three_teachers_more model_499). Rewritten 2026-12-05; every number comes from the experiment records under analysis/experiments/. -->
# Model card: DHAV-Hy high-speed locomotion

A blind velocity policy for DHAV-Hy that rolls on its wheels at low speed and
adds a leg stride above the wheels' top speed, with or without a 10 kg payload.
It follows forward, sideways and turn requests and climbs slopes. This is
`model_499` of run `ft_32_three_teachers_more` (experiment
`analysis/experiments/2026-12-03_ft_32_three_teachers_more`).

## Overview

- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`, training stage `agile`
- **Robot:** DHAV-Hy wheeled quadruped, 16 DoF: 12 leg joints
  (FL/FR/RL/RR × hip/thigh/calf) + 4 driven wheels
- **Algorithm:** `rsl_rl` PPO (rsl-rl-lib 5.4.0) with our `XTerraPPO`
  (`xterra_loco/mjlab/rl/ppo.py`), which adds a distillation loss: the policy is
  pulled toward three frozen teacher policies while PPO keeps optimizing the
  reward. Actor and critic MLP `[512, 256, 128]`, ELU.
- **Control:** 50 Hz (physics 200 Hz, decimation 4). Leg joints take position
  targets, wheels take velocity targets. Action scales: hip 0.125,
  thigh/calf 0.25, wheel 5.0.

## Interfaces

**Actor observation — 360 dims.** A 6-frame history, **term-major**: each term
holds its own 6 frames contiguously, oldest first. Per frame, 60 dims:

| term | dims |
|---|---|
| velocity command | 3 |
| base angular velocity | 3 |
| projected gravity | 3 |
| joint positions (rel. to default, wheels zeroed) | 16 |
| joint velocities | 16 |
| last action | 16 |
| base-pose command (height, pitch, roll) | 3 |

Term-major matters. A step-major layout of the same numbers is a different
input and the policy will behave like noise with no error raised.

**Commands it was trained on** (as declared in `deploy.yaml`): forward
−2 to 8 m/s, sideways −1 to 1 m/s, turn −1.5 to 1.5 rad/s. The base-pose
command was held at the nominal pose (height offset, pitch and roll all 0);
the declared pose ranges are 0, so a driver that clamps to them keeps it there.

**Action — 16 dims**, interleaved per leg in order FL, FR, RL, RR; within each
leg hip, thigh, calf, wheel. The first three are position targets, the fourth
is a wheel velocity target.

**Critic observation — 414 dims**, privileged: proprioception plus true base
linear velocity and terrain features. Not available at deploy time.

The authoritative machine-readable version of all of this is `deploy.yaml`.

## Training

- **Lineage:** a chain of warm-started runs. The last segments:
  `agile_v1` model_150 → `ts_16_split6_side1` (1000 iterations) →
  `ft_29_slow_wheel_pull1` → `ft_31_three_teachers` → `ft_32_three_teachers_more`
  (500 iterations each). All ten stages are listed in `logs/README.md`.
- **Teachers (distillation pull, KL weight 1.0):** `agile_v1` model_150 for
  everything by default (slow driving, side-steps, turns, slopes); `ft_27`
  model_499 for forward requests of 2.5 m/s or more once the robot runs at
  2.6 m/s; `sprint_v2` model_1998 for requests of 6 m/s or more once the robot
  runs at 4 m/s.
- **This segment:** 1024 envs, 500 iterations, seed 41, 48 steps per env,
  learning rate 1e-5, entropy 0, action noise capped at 0.25, mirror
  augmentation on (all in `agent.yaml`). About 51 min.
- **Environment:** one episode in four unloaded, the rest carry 9–11 kg;
  lateral pushes; mixed rough terrain and ramps with a terrain curriculum;
  the wheels' real top speed drawn from 33–35 rad/s (the hardware wheel,
  below the model's 40 rad/s). Official motor curves; joint-speed and
  wheel-speed charges on; the torque-margin charge is off in the 6 m/s+ band.
- **Stack:** mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0,
  rsl-rl-lib 5.4.0, PyTorch 2.13.0, NumPy 2.4.6, Python 3.12
- **Hardware:** 1× NVIDIA RTX 4060 Laptop (this segment); earlier segments
  partly on rented cloud GPUs.

## Artifacts

| File | Purpose | SHA256 |
|---|---|---|
| `final.pt` | rsl_rl checkpoint, iteration 499 | `364d3e43872c2168328c0bad5f45de337dda4f27cfad01a766f7ef0948e1f04e` |
| `deploy.yaml` | action/observation/gain contract (schema v2), from the same run | `1b6c9577cad0e6b339195080854283e5ee43fc804ff716290b5e31cacfead0a0` |
| `agent.yaml` | runner config, incl. the activation function, from the same run | `d75ca4e1afcd7fab807504ad89a0d123b57637ef873091cc59c795306ab0f465` |

## Evaluation

Simulation, noise-free policy. Unless noted: 10 kg payload and the wheels'
top speed set to 34 rad/s (`XTERRA_WHEEL_TOP_SPEED=34`, the hardware wheel).

**Top speed** (`scripts/scorecard_dhav1w.py`, 8 m/s requested, mean of 6–10 s):

| Wheel top speed | 33 rad/s | 34 rad/s | 35 rad/s |
|---|---|---|---|
| 10 kg | 5.01 m/s | 5.08 m/s | 5.15 m/s |
| unloaded | 6.02 m/s | 6.11 m/s | 6.18 m/s |

**Tracking, flat ground** (`scripts/eval_policy_dhav1w.py`, mean of 2.5–12 s):

| Requested vx (m/s) | 2 | 3 | 4 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| 10 kg | 2.13 | 3.27 | 4.06 | 4.72 | 4.79 | 4.78 |
| unloaded | 2.12 | 3.27 | 3.96 | 5.19 | 5.40 | 5.46 |

Side-step at 1.0 m/s: 0.91 m/s. Turn on the spot at 1.0 / 1.5 rad/s:
0.81 / 1.28 rad/s. No fall in any row.

**Slopes** (`analysis/experiments/2026-12-01_slope_probe/slope_probe.py`):
15° with 10 kg at a 3 m/s request climbs at 2.11 m/s; a stand request on 15°
creeps 0.20 m/s (10 kg) to 0.29 m/s (unloaded). On 25° with grip 0.6 and
9 / 10 / 11 kg: no fall in 18 runs.

**Realistic evaluation** (`scripts/eval_realworld.py`, 15 test days × 7
trials, uneven turf with randomised robot builds): 1 fall in 105 (front and
rear right wheels touching on a joystick course). Steered dash 30/30,
pushes 15/15, joystick course 14/15. Median 100 m about 27.3–27.6 s.

**Cost of transport** at a 3 m/s request with 10 kg: 0.35 with the model's
standard 40 rad/s wheel, 0.61 with the 34 rad/s wheel. The difference is the
extra wheel-joint damping that models the slower wheel, not the policy.

## Known limitations

- **5 m/s with 10 kg needs the top request.** It holds 5.0–5.15 m/s only when
  asked for 8 m/s; asked for 5 m/s it runs 4.57 m/s.
- **Overshoots a 3 m/s request by about 0.27 m/s** (3.27 m/s), with and
  without payload.
- **Narrow stance at sprint speed.** At requests of 6 m/s and more it copies
  the sprint teacher's gait: the left and right wheels run 0.27 m apart at the
  front and 0.29 m at the rear (with 10 kg) instead of 0.395 m. A follow-up run that charged this
  (`2026-12-05_ft_33_wide_stance`) did not change it. Its only realistic fall
  was the front and rear wheel of one side touching.
- **Cannot climb steep slopes at a sprint request.** On 25° with 10 kg an
  8 m/s request slides back at about 0.9 m/s; on 15° with 10 kg it stands
  still. Moderate requests (3 m/s) climb.
- **Creeps on a slope when told to stand** (0.2–0.3 m/s on 15°).
- **Base-pose commands are not trained.** Height, pitch and roll requests
  other than the nominal pose are untested.
- **Not hardware-validated.** Simulation only, one training seed. The
  measured bench torque curve of the leg motors was not used in training.

## Reproducing

```bash
scripts/eval_hs_dhav1w.sh submission/final.pt
python scripts/eval_realworld.py submission/final.pt
XTERRA_WHEEL_TOP_SPEED=34 python scripts/scorecard_dhav1w.py submission/final.pt --top-cmd 8 --payload-kg 10
```

## Provenance

Config and code: this repository. Robot description (MJCF/STL/URDF):
xTerra Robotics.
