<!-- Detailed progress report (7 Nov 2026): what we tried, the measured results and what they mean, for the DHAV-1W high-speed policy. Sources are cited per section. -->

# xTerra DHAV-1W high-speed locomotion: progress report

*Inter IIT Tech Meet 15.0, xTerra Robotics problem. Status as of 7 November 2026.*

Every number in this report was measured in this repository. The source file is named next to each table. When a claim is not verified, the report says so.

---

## 0. Summary

| | `submission/final.pt` (submitted) | `field_v1` model_1300 (newest) |
|---|---|---|
| Top speed, flat, 10 kg, 5 m/s request | **3.00 m/s** | **3.96 m/s** |
| 100 m dashes finished (24 field trials) | **0 / 24** | **8 / 24** (model_1000: 9 / 24) |
| Mean distance before failure or finish | 12.6 m | 73.0 m (model_1000: 78.3 m) |
| Fastest 100 m | none finished | **25.28 s** (marble, 5 m/s request) |
| Self-collision failures in the field | 9 | 0 |
| Peak acceleration / braking, 0→3→0 m/s step | 3.95 / 6.14 m/s² | 2.41 / 2.30 m/s² |
| Push tests passed (250 N) | 4 / 4 | 4 / 4 |
| Falls in the scorecard | 0 | 0 |

**The main results:**

1. **The wheel "speed wall" is not a hard wall.** The field-stage run warm-started from final.pt (`field_v1`) went past the 3.44 m/s rim speed we had treated as the ceiling. It averaged 3.96 m/s on flat ground with 10 kg and reached about 4.2 m/s at peak in field trials.
   - In the same tests the wheels approach the motor's 45 rad/s no-load speed, which is a 3.87 m/s rim speed.
   - There is frequent diagonal wheel lifting at about 16 landings per second.
   - So the gain probably comes from a leg-assisted, trot-like gait combined with lightly loaded wheels spinning near no-load. **This is inferred from gait statistics and has not been watched in a viewer yet.**
2. **Lane drift is now the main failure.** final.pt never finished a 100 m dash. It left the ±4 m lane at about 20 m or hit its own wheels. The new checkpoints reach 70–80 m on average, but 14 of the 24 dashes still end with `left_lane`.
3. **Some things got worse.**
   - Cruise tracking at 3 m/s got worse: the policy runs about 0.16 m/s slow.
   - Stopping takes about twice as long.
   - Wheel speed exceeds 40 rad/s in about 5% of ticks.
   - On a low battery with a 5 m/s request, the trunk hits the ground at 7 m.
   - Lateral commands are still ignored.
4. **The run stopped at iteration 1300 of the planned 3000.** The speed cap never left 3.2 m/s, because cap survival stayed at 0.87–0.89, just under the promotion threshold.
5. **The earlier attempts to get speed from the legs made the policy slower, not faster.** Skating (`hs_skate`, 536 iterations) and the 6000-iteration stroke run (`hs_stroke`) reached only 1.8–2.6 m/s against final.pt's 2.94 m/s, and never lifted a wheel (§2.3). field_v1 is the first run whose legs add speed.

Section 8 lists every result found in `analysis/` and every training run in `logs/`.

---

## 1. Problem and constraints

- **Task.** Train a blind, pure-RL PPO velocity policy for the DHAV-1W (DHAV-Hy) wheeled quadruped. It has 12 leg joints (hip, thigh and calf per leg) and 4 driven wheels. No MPC and no vision. The simulator is mjlab (MuJoCo + mujoco-warp).
- **Scoring.**
  - 60%: 100 m dash from standing, on hardware.
  - 25%: hidden simulation evaluation.
  - 10%: report.
  - 5%: presentation.
- **Requirements.**
  - A payload of about 10 kg is always carried.
  - Survive a 250 N × 0.1 s lateral push.
  - Tolerate a COM shift of ±7 cm in xy and +14 cm in z.
  - A tilt of 70° counts as a fall.
- **Commands.** The evaluator and the hardware operator send raw, changing velocity commands, not held setpoints.
- **Benchmark.** The organisers' hidden baseline reaches **5.54 m/s**.
- **Deployment contract (fixed).**
  - Actor input: 360 values (60 per frame × 6 frames, term-major, oldest first).
  - Critic input: 414 values.
  - 16 actions.
  - `deploy.yaml` must be **schema 2**, or the organisers' consumer rejects it.

### Robot physics that shape the problem

| Item | Value | Source |
|---|---|---|
| Total mass (without payload) | 22.9 kg | `xmls/dhav1w.xml` |
| Wheel radius | 0.086 m | `dhav1w_constants.py` |
| Wheel motor curve | 14·(1 − ω/45) N·m, kd 0.5, target clip ±45 rad/s | `dhav1w_constants.py` |
| Wheel "max speed" | 40 rad/s (3.44 m/s rim). This is **not a clip**: the joint damping is chosen so a free-spinning wheel settles at 40 rad/s. Only 1.56 N·m is left at that speed, and 0 at 45 rad/s (3.87 m/s rim). | `dhav1w_constants.py:44-63` |
| Leg no-load speeds | 19.03 rad/s for hip and thigh, 9.52 rad/s for the knee | `dhav1w_constants.py` |
| Leg motor torques | 40 N·m for hip and thigh, 80 N·m for the knee | XML header |
| Training physics | dt 0.005 s, implicitfast, elliptic cone, impratio 100 | `phase1_highspeed_env_cfg.py` |
| Evaluator physics | dt 0.0005 s, RK4, elliptic cone, impratio 100 | evaluator XML |

---

## 2. What we tried, in order

### 2.1 Phase A: high-speed task and first long training (3 Nov)

We built the task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` on top of the organisers' dhav1w velocity environment. It changes about 500 lines.

**Environment features:**

| Area | What we built |
|---|---|
| Terrain | Mixed terrain (rough patches, outdoor course, grass, slopes, stairs, drops, jump ramps, flat) on 24 m tiles |
| Surface | Surface randomisation by terrain type |
| Speed curriculum | An **adaptive fleet-wide speed cap** (`speed_from_performance`). It starts at 0.5 m/s and can reach 5 m/s, rising with survival and tracking. |
| Payload | A **real physical payload**: a separate free body on a soft weld (`mdp/payload.py`). 8–12 kg, randomised COM shift scaled with the speed cap, and a randomised strap time constant. |
| Rewards | Fall penalty −200 at 70° tilt. Every reward is capped (`capped_term`). Stall, wheel-rolling and leg-drive terms. |
| Robustness | A NaN contact-force guard (`contact_nan_guard.py`), after the critic crashed at iterations 55 and 30 on rough ground. |
| Self-collision | Turned on (`conaffinity=1`) to match the evaluator model. |
| Tooling | Live MuJoCo visualisation during training (`--viz`). The speed-cap state is saved in every checkpoint. |

The organisers also published an update that **cut wheel inertia by about 8%**. We applied it from iteration 2600 onward.

**Training.** We ran 5099 iterations from scratch (runs under `logs/.../highspeed/phase1/`). `model_5099.pt` became **`submission/final.pt`**. Its speed cap was 3.2 m/s, with survival 0.82 and tracking 0.88.

How the run got there, from the tensorboard logs (mean of the first 10 and the last 50 iterations of each segment):

| Segment | Iterations | Wall time | Speed cap | Survival | Falls / iter | Episode length (steps) |
|---|---|---|---|---|---|---|
| `2026-11-03_01-44-08` (from scratch) | 0 → 2519 | 2.67 h | 0.5 → 1.8 | → 0.89 | 1.67 → 0.22 | 110 → 665 |
| `2026-11-03_18-02-02` (resume, with `--viz`) | 2500 → 2691 | 0.32 h | 1.84 → 2.43 | 0.90 → 0.92 | 0.01 → 0.19 | 109 → 666 |
| `2026-11-03_18-26-32` (resume, new wheel inertia) | 2600 → 5099 | 2.13 h | 2.2 → **3.2** | 0.93 → **0.82** | 0.06 → **0.45** | 109 → 634 |

- As the cap climbed from 2.2 to 3.2 m/s, survival dropped (0.93 → 0.82) and falls rose roughly sevenfold. This is the first sign of the about 3.2 m/s plateau.
- Throughput was about 12,000 environment steps per second on the laptop GPU (1536 envs).
- Before this run there were eight failed or aborted starts on 1–2 Nov (2–200 iterations each). The first, `2026-11-01_22-01-11`, ended episodes on trunk contact about 65 times per iteration by the end, a broken setup that was fixed before the real run.

**final.pt flat-ground sweep** (`analysis/hs_dhav1w/submission/final/flat/`, 44 rollouts, no falls):

| Commanded vx (m/s) | −2 | 0 | 1 | 2 | 2.5 | 3.0 | 3.44 | 4.0 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|
| Measured (m/s) | −2.01 | 0.02 | 0.98 | 2.02 | 2.53 | 2.97 | 3.10 | 3.08 | **2.49** |

**What we learned:**
- Tracking is good up to 3 m/s.
- Speed peaks at about 3.1 m/s and **drops at higher requests**: a 5 m/s request gives 2.49 m/s.
- Lateral and yaw commands were **ignored**: measured vy ≈ 0 and wz ≈ 0.01 rad/s, whatever the command.

### 2.2 Phase B: policy audit and stability fixes (4 Nov)

`docs/policy_review_20261104.md` audited the code. `docs/stability_changes.md` records the fixes. The defects found and fixed:

| Problem | Fix |
|---|---|
| Training wheel contact differed from the evaluator | Matched it: condim 6, friction (0.8, 0.02, 0.01), solimp width 0.001 |
| The speed cap could not drop while the fleet was collapsing (demotion needed successful at-cap samples) | Demotion now works with no exposure. Promotion needs settled RMSE, enough exposure and **two passing windows**. |
| Endpoint tracking did not prove the speed was actually held | Settled per-step RMSE, with overspeed and oscillation counted |
| Terrain progress was scored against the final command | Scored against the accumulated commanded path and the actual excursion |
| Sudden command steps made the policy lose balance (team observation) | A **cubic, jerk-limited velocity reference** (`xterra_loco/velocity_reference.py`) used for rewards and the critic only. The actor still sees the raw request, so deploy.yaml stays schema 2. |
| Velocity "kick" pushes did not depend on mass | Finite force pulses, 50–100% of 250 N for 0.08–0.12 s, 80% across the body |
| Episodes were too short to cover a transition and a plateau | 20 s episodes, 8–12 s command holds |

**Reference limits** (forward / lateral / yaw):
- Acceleration 2.5 / 1.0 / 2.0
- Braking 2.5 / 1.2 / 2.5
- Jerk 8 / 4 / 8

A 0→3 m/s ramp takes about 1.8 s. Braking stays below the roughly 3.9 m/s² at which a robot carrying 10 kg tips over.

**Measured effect of the command path on unchanged final.pt** (`analysis/stability_checks/`; 0→3 m/s at 1 s, 3→0 m/s at 10 s):

| Metric | Raw commands | Bounded reference |
|---|---|---|
| Cruise speed, 7–10 s | 2.969 m/s | 2.971 m/s |
| Peak 100 ms smoothed acceleration | 6.50 m/s² | **1.75 m/s²** |
| Maximum tilt | 6.01° | 4.92° |

**Validation:** 28 regression tests, CPU smoke checks for every stage, and strict warm-start checks.

### 2.3 Phase C: skating (tried, then removed on 5 Nov)

We added a skating stage and lane: above-cap commands of 3.2–3.9 m/s, with swing, push and support-switch rewards. Two runs were trained from final.pt (logs under `logs/.../highspeed/phase1/`):

| Run | Iterations | Wall time | Speed cap | Survival (end) | Falls / iter |
|---|---|---|---|---|---|
| `hs_skate` (`2026-11-04_01-23-18`) | 0 → 535 | 0.69 h | 3.2 → 3.2 | 0.85 | 0.26 → 0.41 |
| `hs_stroke` (`2026-11-04_03-27-30`) | 0 → 5999 | 6.11 h | 3.2 → **3.0** (demoted) | 0.86 | 2.0 → 0.32 |

**The skating rewards never took off.** Per-episode values from tensorboard (maximum over the run / mean of the last 50 iterations):

| Reward term | `hs_skate` | `hs_stroke` |
|---|---|---|
| `skate_push` | 0.0016 / 0.0006 | 0.012 / 0.005 |
| `skate_support_switch` | — | 0.019 / 0.007 |
| `skate_swing` | — | 0 / −0.017 |
| `skate_gait` | 0 / −0.001 | 0 / −0.009 |
| `wheel_air_dwell` | −0.0007 / −0.055 | −0.0009 / −0.050 |

Tracking terms are worth about 0.6–0.7 per episode, so these are at least 50 times smaller and could not drive behaviour.

**Scorecard, 0 kg, 4.5 m/s top-speed request** (`analysis/scorecard/scorecard1_skating.csv`, older suite: not comparable row-for-row with §3.3):

| Checkpoint | top speed | cruise error | CoT | yaw error | wheel lift % |
|---|---|---|---|---|---|
| final.pt | **2.94** | **0.03** | 0.45 | 0.47 | 0 |
| hs_skate m500 | 2.61 | 0.33 | 0.42 | 0.11 | 0 |
| hs_stroke m1000 | 2.29 | 0.39 | 0.42 | 0.06 | 0 |
| hs_stroke m2000 | 1.78 | 0.49 | 0.39 | 0.22 | 1 |
| hs_stroke m3000 | 2.11 | 0.29 | 0.43 | 0.18 | 0 |
| hs_stroke m4000 | 2.30 | 0.42 | 0.41 | 0.18 | 0 |
| hs_stroke m5000 | 2.39 | 0.29 | 0.43 | 0.17 | 0 |
| hs_stroke m5999 | 2.38 | 0.33 | 0.43 | **0.06** | 0 |

All of them passed 4/4 pushes and 2/2 terrain tests with no falls.

**Policy review, 10 kg** (`analysis/policy_review_20261104/metrics.csv`, 13 s rollouts at 0.5 ms):

| Policy | profile | cruise (m/s) | cruise RMSE | peak accel (m/s²) | max tilt | min height |
|---|---|---|---|---|---|---|
| final.pt | step to 3 | 2.95 | 0.05 | 6.15 | 7.4° | 0.42 m |
| final.pt | step to 4.5 | 3.05 | 1.46 | 4.95 | **18.4°** | **0.25 m** |
| final.pt | ramp to 3 | 2.95 | 0.05 | 1.77 | 7.2° | 0.42 m |
| stroke m5999 | step to 3 | 2.62 | 0.38 | 7.60 | 5.3° | 0.38 m |
| stroke m5999 | step to 4.5 | **0.76** | 3.74 | 3.37 | 4.9° | 0.40 m |
| stroke m5999 | ramp to 3 | 2.60 | 0.40 | 1.60 | 4.3° | 0.40 m |

With 0 kg, final.pt cruised at 2.97 m/s with a 6.5 m/s² peak and 6.0° tilt; stroke m5999 cruised at 2.67 m/s.

What this showed:
- The stroke policy is **slower everywhere**. With 10 kg and a 4.5 m/s step it collapses to 0.76 m/s. Its only gain is yaw tracking (error 0.06 against 0.47).
- On the same 4.5 m/s step, final.pt pitches 18° and the trunk sinks from 0.44 to 0.25 m. It is near its limit there.
- No checkpoint lifted a wheel, so no stroke was ever learned.

We removed skating by team decision after research (`docs/research_tricks_20261105.md`):
- A quadruped skating co-design paper (arXiv 2603.18408) reports that with in-line wheels (0° wheel yaw), push-stroke forward traction "is almost zero".
- Our own runs, above, showed no gain.

The `skate_push` and `skate_swing` reward functions were kept and later reused by the sprint stage.

### 2.4 Phase D: training improvements from open-source research (5 Nov)

Applied:
- **impratio 100** in training (it was 10), matching the evaluator's friction stiffness.
- **PPO rollouts:** 48 steps per env, 4 minibatches. The config is copied with `dataclasses.replace`, never mutated in place.
- **Dash lane:** 10% of episodes start from rest with the command at the speed cap, held all episode.
- **Mirror-symmetry augmentation** (rsl-rl `Symmetry`, Mittal et al. 2024). It reflects about the world x-z plane and is checked against the physics by `tests/check_mirror_physics.py` (tolerance 2e-3).

Measured first: open-loop wheels-only top speed on the evaluator model is about **3.1 m/s** (36 rad/s, 2.7 N·m per wheel). This is approximate, because the body pitched about 20° without a controller. We concluded the rolling-only headroom was about +0.1–0.3 m/s. **field_v1 later beat this (see §3.3).**

Not done: a velocity estimator (an architecture change), LCP smoothing, and extra randomisation (motor strength, Kp/Kd, wheel radius).

### 2.5 Phase E: field stage (5–6 Nov, team-designed)

The goal is to train for the real event: a 100 m dash on football turf, with marble as the rain contingency (`FIELD_ENVIRONMENT.md`).

- **Terrain:**

  | Terrain | Share |
  |---|---|
  | FootballTurf | 0.62 |
  | rough_grass | 0.10 |
  | marble | 0.08 |
  | rough_slope | 0.07 |
  | ledges | 0.04 |
  | drop | 0.04 |
  | potholes | 0.03 |
  | surface_patchwork | 0.02 |

  - Football grass shows 18–48 cm peak-to-trough across whole tiles.
  - Each lip is at most 9 cm.
  - All spawn heights are within 1 mm (`scripts/audit_field.py`).
- **Turf contact:**
  - Dry grip 0.45–0.80 (80% of resets); damp grip 0.30–0.60 (20%). Based on Cenek et al.'s measurements on grass.
  - Rolling resistance 0.002–0.006 m.
  - 30% of turf episodes keep the evaluator's nominal contact. This is applied *after* the turf override; that ordering was a bug we fixed.
- **Payload:** 9–11 kg in every episode, never empty.
- **Battery:** `BatteryVoltage`, a resting voltage ratio of 0.86–1.00 with load sag up to 0.04. It scales stall torque and no-load speed.
- **Rewards and terminations:**
  - `DashDrift` (weight −0.3) penalises squared cross-track error relative to the spawn heading.
  - 35% of episodes are dashes.
  - A **self-contact termination** (1 N), after we found the FR and RR wheels hitting each other.
  - Out-of-bounds margin 1.6 m.
- **Speed ceiling:** 6.0 m/s.

### 2.6 Phase F: sprint stage (5–6 Nov, built but not yet trained)

The sprint stage is designed to get past the wheel limit using the legs.

- **Commands:**
  - Half the episodes are joystick-like sprint runs. Each starts from rest and requests 3.5–5.5 m/s.
  - Every 2–5 s the request changes: a new sprint speed (60%), easing off to 1–3 m/s (25%), or a full stop (15%).
  - Sprint and ease requests carry ±0.25 rad/s of yaw.
  - Sprint episodes never certify the speed cap.
- **Rewards:**
  - `sprint_sweep`: grounded axles moving backward relative to the body.
  - `sprint_lift`: air time per landing; under 0.08 s is penalised, 0.2 s pays in full.
  - Both are gated on a command of 3.3→3.8 m/s and a measured speed of 2.6→3.0 m/s.
- **Terrain:** flat, marble and turf only.

### 2.7 Tooling built along the way

| Tool | Purpose |
|---|---|
| `scripts/scorecard_dhav1w.py` | Fixed flat-ground test suite: top speed, 3 m/s cruise, 0→3→0 step, yaw, lateral, 4 pushes, uneven ground and stairs, joint limits, gait statistics. Suite `stability_v2`. |
| `scripts/validate_field.py` | 100 m dashes on grass, damp grass, marble and marble with a low battery, at 3, 4 and 5 m/s requests. Plus a rough course and grass pushes left and right. 10 kg, CPU MuJoCo, seeds 7301/7302, ±4 m lane, 70° roll/pitch limit, self-collision and trunk-contact checks. |
| `scripts/experiment.py` | `new` and `analyze`: one folder per experiment, holding the goal, the code diff, the scorecard, field validation, training curves and a summary |
| `scripts/audit_field.py` | Terrain geometry audit |
| `scripts/runpod/` | Remote GPU training without changing repo code (`docs/runpod.md`) |
| `tests/` | Unit tests (`test_stability`, `test_field_validation`), the mirror-physics check, and smoke tests for every stage |

---

## 3. Experiment results

All experiments are listed in `analysis/experiments/INDEX.md`.

### 3.1 `2026-11-05_envcheck_field`: field-stage GPU check (30 iterations, 1024 envs)

This is not a training result; it checks that the stage runs.
- **Cost:** 5.37 GB of GPU memory, about 5.1 s per iteration.
- **Training metrics:** survival 0.79. Self-contact (0.19 per iteration) about as common as falls (0.13).
- **Field validation:** neither final.pt nor model_29 finished any 100 m dash. Both left the lane at 17–30 m.
- The experiment tooling worked end to end.

### 3.2 `2026-11-05_envcheck_sprint`: sprint-stage GPU check (30 iterations, 1024 envs)

This check used the old sprint lane, which held one request.
- **Cost:** 4.1 GB, 4.4–4.6 s per iteration. No NaN and no out-of-memory errors.
- **Terminations:** self-contact 0.41 per iteration against falls 0.13. Sprint attempts drive the front and rear wheels together.
- **Sprint rewards:** `sprint_sweep` and `sprint_lift` stayed at about 0, because final.pt does not sweep or lift.

`2026-11-06_sprint_v1` was created from older code, launched and stopped, and only `model_0.pt` exists. **There is no sprint training result yet.** `2026-11-06_pod_speedtest`, a 30-iteration RunPod throughput check, crashed at start-up (§8.8).

### 3.3 `2026-11-06_field_v1`: first real field-stage run (RunPod)

- **Setup:**
  - Field stage, 4096 envs, seed 41, planned 3000 iterations.
  - Warm start from final.pt, keeping its 3.2 m/s cap.
  - Mirror augmentation on.
- **Progress:** it produced checkpoints up to **model_1300**. Why it stopped there was not recorded.
- **Analysis:** analysed 2026-11-07. Sources: `analysis/experiments/2026-11-06_field_v1/{scorecard.csv, field/*.csv, training_curves.csv}`.

#### Scorecard (flat ground, 10 kg, 5 m/s top-speed request)

| Metric | final.pt | m500 | m800 | m1000 | m1300 | Better |
|---|---|---|---|---|---|---|
| top speed (m/s, mean 6–10 s) | 3.00 | 3.32 | 3.57 | 3.80 | **3.96** | higher |
| cruise error at 3 m/s (RMS) | **0.06** | 0.17 | 0.16 | 0.14 | 0.16 | lower |
| cruise bias (m/s) | −0.05 | −0.17 | −0.16 | −0.14 | −0.16 | ≈0 |
| cost of transport | 0.36 | 0.34 | 0.35 | 0.34 | **0.33** | lower |
| accel settle time (s) | 1.74 | n/a | 1.82 | **1.60** | n/a | lower |
| brake settle time (s) | **0.64** | 1.30 | 1.34 | 1.30 | 1.36 | lower |
| peak accel in 0→3 step (m/s²) | 3.95 | 2.71 | 2.35 | 2.64 | 2.41 | lower |
| peak brake in 3→0 step (m/s²) | 6.14 | 2.30 | 2.27 | 2.47 | 2.30 | lower |
| step tilt (°) | 7.37 | 4.16 | 3.63 | 3.71 | 4.03 | lower |
| yaw error at 2 m/s | 0.49 | 0.67 | 0.37 | 0.36 | **0.35** | lower |
| lateral error | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | lower |
| pushes survived | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | |
| push recovery (s) | 0.63 | 0.57 | 0.57 | **0.49** | 0.51 | lower |
| terrain tests survived | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | |
| ticks over a joint-speed limit (%) | **1.3** | 3.9 | 4.5 | 5.0 | 5.0 | lower |
| peak wheel speed / 40 rad/s | 1.04 | 1.09 | 1.11 | 1.14 | 1.12 | |
| time with any wheel lifted (%) | 97.5 | 3.0 | 29.7 | 63.3 | 61.3 | |
| share of lift time that is diagonal (%) | 0 | 0 | 42.4 | 39.7 | 72.1 | |
| wheel landings per second | 3.8 | 1.0 | 5.1 | 14.4 | **16.2** | |

"n/a": the step test never settled within its window.

**Notes on the scorecard:**
- **Lateral error equals the 0.5 m/s command for every checkpoint.** The policy still does not move sideways.
- Peak wheel speed of about 1.12 × 40 rad/s is about 45 rad/s, the motor's no-load speed (3.87 m/s rim).
- **Top speed rose with each checkpoint, together with diagonal lifting and landing rate.** From model_800 onward the gait changes from rolling (m500: 3% lift) to a high-frequency, mostly diagonal lift pattern.
- final.pt's 97% "any wheel lifted" with 0% diagonal and 3.8 Hz probably means one wheel is held just off the ground, not a gait. It is worth checking in the viewer.

#### Field validation (10 kg, two seeds, 24 dashes per model)

| Model | dashes finished | mean distance (m) | best time | peak fwd speed | best 1 s speed | mean max drift (m) | dash failures | short trials |
|---|---|---|---|---|---|---|---|---|
| final.pt | 0 | 12.6 | — | 3.49 | 3.45 | 2.28 | left_lane 12, self_collision 9, tilt 2, trunk 1 | 6/6 |
| m500 | 6 | 67.2 | 30.05 s | 3.67 | 3.58 | 3.51 | left_lane 18 | 5/6 |
| m800 | 5 | 71.0 | 28.28 s | 3.86 | 3.79 | 3.73 | left_lane 19 | 5/6 |
| m1000 | **9** | **78.3** | 29.50 s | 4.17 | 4.13 | **2.86** | left_lane 14, trunk 1 | 5/6 |
| m1300 | 8 | 73.0 | **25.28 s** | **4.22** | **4.17** | 3.01 | left_lane 14, trunk 2 | **6/6** |

"Short trials" are the rough course (18 m) and grass pushes left and right (12 m), each run once per seed. m500, m800 and m1000 each failed one rough course (self-collision or trunk contact at about 10 m).

**Per-dash outcomes** (seed 7301 / seed 7302). A time means the 100 m finished; otherwise the failure and the distance reached.

| trial @ request | final.pt | m500 | m1000 | m1300 |
|---|---|---|---|---|
| grass @3 | self_coll 15 m / self_coll 13 m | lane 74 m / lane 81 m | lane 75 m / 34.4 s | lane 83 m / lane 78 m |
| grass @4 | lane 19 m / lane 21 m | lane 39 m / lane 59 m | 29.8 s / lane 48 m | lane 49 m / 29.2 s |
| grass @5 | self_coll 2 m / self_coll 2 m | lane 50 m / lane 40 m | lane 59 m / lane 51 m | lane 69 m / lane 69 m |
| damp grass @3 | self_coll 7 m / lane 17 m | lane 87 m / 34.7 s | 34.8 s / 34.5 s | lane 68 m / lane 63 m |
| damp grass @4 | lane 21 m / lane 22 m | lane 47 m / 30.8 s | 29.9 s / 29.5 s | lane 67 m / lane 100 m |
| damp grass @5 | self_coll 2 m / self_coll 2 m | lane 44 m / 30.0 s | lane 83 m / lane 90 m | lane 72 m / 26.2 s |
| marble @3 | lane 22 m / lane 19 m | lane 66 m / lane 67 m | 33.9 s / 33.8 s | 34.5 s / 34.4 s |
| marble @4 | lane 24 m / lane 27 m | 30.1 s / 30.1 s | lane 96 m / 29.6 s | lane 53 m / lane 53 m |
| marble @5 | self_coll 1 m / self_coll 1 m | lane 40 m / lane 40 m | lane 52 m / lane 53 m | **25.5 s / 25.3 s** |
| marble low battery @3 | lane 18 m / lane 17 m | lane 72 m / lane 52 m | lane 67 m / lane 61 m | lane 58 m / lane 57 m |
| marble low battery @4 | lane 12 m / trunk 4 m | 32.0 s / lane 68 m | lane 71 m / lane 69 m | 27.6 s / 27.4 s |
| marble low battery @5 | tilt 6 m / tilt 6 m | lane 38 m / lane 49 m | trunk 12 m / lane 93 m | trunk 7 m / trunk 7 m |

model_800 is left out of this table for width; its rows are in `field/model_800.csv`. Its dash summary is in the table above.

Reading the field results:
- **final.pt fails immediately at 5 m/s.** It self-collides within 1–2 m, consistent with the 2.49 m/s it reached at a 5 m/s request in §2.1. At 3–4 m/s it leaves the lane at about 20 m.
- **The field-trained checkpoints never self-collide in a dash.** The self-contact termination worked.
- **A 25.3 s finish means about 3.95 m/s averaged over 100 m including the standing start**, roughly 4 m/s at cruise. For comparison, the 5.54 m/s baseline would take about 18 s plus its start.
- **Finishes are inconsistent across seeds and requests.** m1300 finishes marble @5 on both seeds but fails marble @4 on both. Drift, not speed, decides most outcomes. Mean max drift (about 3 m) sits just under the 4 m limit.
- **Low battery at 5 m/s is a new failure.** m1300 hits the ground with its trunk at 7 m on both seeds. This is likely the gait running out of torque at reduced voltage.

#### Training curves (mean of the 50 iterations up to each checkpoint)

| iteration | speed cap | cap survival | at-cap RMSE | terrain level | reward | episode steps | falls | trunk hits | self-contacts | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 3.2 | 0.874 | 0.441 | 13.20 | 26.6 | 806 | 0.245 | 0.049 | 0.211 | 3.36 |
| 1000 | 3.2 | 0.876 | 0.342 | 12.89 | 32.5 | 816 | 0.160 | 0.103 | 0.189 | 3.41 |
| 1300 | 3.2 | 0.886 | 0.359 | 12.89 | 34.0 | 816 | 0.147 | 0.089 | 0.144 | 3.43 |

- Reward rose steadily, and falls and self-contacts went down.
- **The speed cap never moved from 3.2.** Survival stayed below the 0.90 promotion threshold.
- More from the tensorboard log (mean of the first 10 → last 50 iterations):
  - Out-of-bounds terminations rose from 0.21 to **1.02 per iteration**. Faster robots drive off the generated terrain grid within the 20 s episode.
  - The `dash_drift` penalty grew from −0.02 to −0.15 per episode as speeds rose. Drift was growing during training, not only in validation.
  - The `wheel_air_dwell` penalty grew from −0.013 to −0.060. The lifting gait appeared even though it is penalised.
  - Policy action noise rose slightly (mean std 0.82 → 0.87).
  - Throughput: about 18,600 steps per second at 4096 envs, about 10.7 s per iteration over 3.87 h.
- An earlier launch of the same experiment (`2026-11-06_14-25-18`) stopped after 9 iterations. Its log estimated 9.2 h for 3000 iterations at 12 s per iteration.
- The higher top speed therefore did not come from the cap curriculum. The likely sources are the 5–6 m/s requests from the 35% dash lane and other above-cap commands, but **this mechanism has not been verified**.

---

## 4. Interpretation: what we now believe

1. **Going past the rim speed is possible in this simulator.** We had planned a scripted leg-stroke feasibility test to answer this (CLAUDE.md §8). field_v1 answered it partly by itself: about 3.96 m/s steady and 4.2 m/s peak, against 3.44 m/s rim at 40 rad/s and 3.87 m/s at no-load. A scripted test is still useful to understand the mechanism and to find the ceiling, but it no longer blocks a sprint run.
2. **The likely mechanism** is a fast diagonal (trot-like) wheel-lift gait. Lifted or lightly loaded wheels spin up toward 45 rad/s, and legs that move the grounded axles add body speed on top. This needs confirmation by watching the policy (`scripts/play_hs_dhav1w.sh`) and by logging per-leg axle velocity relative to the body.
3. **Lane keeping is the bottleneck for the 60% hardware score.** Speed alone doesn't finish a dash. `DashDrift` reduced drift enough to go from about 20 m to about 75 m, but not to 100 m reliably.
4. **We traded some precision for speed.**
   - Slower braking (0.64 → 1.36 s).
   - A slow bias at 3 m/s (−0.16 m/s).
   - More joint-speed limit excursions (1.3% → 5%).

   On hardware, wheel speeds near 45 rad/s are at the motor's physical limit, so the sim-to-real margin is thin.
5. **Lateral control was never learned**, in any checkpoint. It is part of the hidden sim evaluation (25%).

---

## 5. Errors hit and how they were fixed

| Error | Fix |
|---|---|
| NaN contact forces crashed the critic on rough ground | `contact_nan_guard.py` sanitises the readings and counts invalid reads. The root cause is still unknown. |
| Setting `num_mini_batches` in place mutated the shared PPO config | `dataclasses.replace` |
| `torch.cdist` rounding (about 1e-3) broke the ray-pattern mirror | Exact pairwise norms |
| Mirror physics test pitfalls | Build a zeros(2, 13) state; turn off actuator delay; compare the newest history frame only; re-seat the payload after teleport; clear the lane flags |
| Turf contact overrode the evaluator's nominal contact | Nominal contact is applied after the turf override |
| Duplicate `_update_metrics` in `commands.py` broke a string-slice edit | Search from an anchor |
| A literal `<run_dir>` placeholder was typed into a command | Always give real paths |
| The speed cap could not demote | Demotion no longer needs at-cap exposure |

---

## 6. Open problems and risks

1. **Lane drift.** 14 of 24 dashes fail on `left_lane` even at the best checkpoint.
2. **The run is incomplete.** It ended at 1300 of 3000 iterations; the reason was not recorded. Later checkpoints may be better or worse.
3. **Wheels run at the no-load limit (about 45 rad/s).** If the organisers' safety gate or the hardware enforces 40 rad/s, the extra speed could disappear or fail the check. **Not verified against the organisers' consumer.**
4. **Low-battery fragility at 5 m/s.** Trunk contact at 7 m.
5. **Lateral commands are ignored.** Yaw improved (error 0.49 → 0.35) but is still imperfect.
6. **Braking is slower and there is a cruise bias.** Commands in the hidden evaluator change constantly.
7. **The high-frequency gait is unverified on hardware.** 16 landings per second is a lot of impact. Real motors, backlash and delay may not reproduce it.
8. **The cap curriculum is stuck.** Survival plateaus at 0.87–0.89 against the 0.90 threshold.
9. **`submission/MODEL_CARD.md`** still needs to reflect the real training. It is graded and feeds the report.

---

## 7. Recommended next steps

1. **Watch model_1000 and model_1300** in the viewer at 4–5 m/s requests. Confirm what the gait is and that it is physically sensible. *(Minutes, no GPU.)*
2. **Re-run field validation with more seeds** (e.g. 4–6) on m1000, m1300 and the later checkpoints. Two seeds cannot separate checkpoints that finish 8 and 9 of 24.
3. **Attack drift directly** in the next field run:
   - raise the `DashDrift` weight above −0.3, or make it heading-based;
   - add a yaw-rate-zero term on dash envs;
   - consider letting the validator's driver apply small heading corrections, as a human operator would.

   If the operator will steer on the real field, the validator should model that.
4. **Continue field_v1 from model_1300** (resume, so the optimizer and cap state carry over) for the remaining iterations. Then compare by field finishes, not reward.
5. **Then the sprint stage,** warm-started from the best field checkpoint (not final.pt). That checkpoint already lifts and runs at about 4 m/s, so the sprint rewards will no longer read zero.
6. **Check the 40 vs 45 rad/s question** against the organisers' deploy consumer (`git show 7ebf09f:scripts/sim2sim_mujoco_dhav1w.py`) before choosing a submission checkpoint.
7. **Fix lateral tracking.** Sample vy independently of the forward cap and check the lateral reward weights.
8. **Update the submission** only after steps 1–2 and 6: copy the checkpoint, `deploy.yaml` and `agent.yaml` from the same run folder, then update `MODEL_CARD.md`.

---

## 8. Complete results archive

This section covers the results in `analysis/` and `logs/` that the sections above do not.

### 8.1 Organisers' example policy (`analysis/initial_example/`)

This is the stock policy supplied by the organisers, evaluated with our flat, uneven and stairs sweep (11 commands per terrain, no falls).

| Terrain | forward tracking | vx error (RMS) | CoT | progress per run | notes |
|---|---|---|---|---|---|
| flat | 0.98 m/s at a 1 m/s command, −0.91 at −1 | 0.028 | 0.26 | 3.75 m | tested only to ±1 m/s |
| uneven | 0.95 at 1, −0.88 at −1 | 0.040 | 0.35 | 3.67 m | |
| stairs | 0.06 at 0.5, 0.00 at 1 | 0.28 | 8.3 | 0.59 m | does not climb |

Lateral and yaw commands of ±0.5 also produce almost no motion. This matches the example card's "tracks only one axis".

### 8.2 final.pt flat sweep in full (`analysis/hs_dhav1w/submission/final/flat/runs.csv`)

44 rollouts, no falls. Forward results:

| command vx | −2 | −1 | −0.5 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.44 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| measured vx | −2.01 | −1.04 | −0.49 | 0.50 | 0.98 | 1.51 | 2.02 | 2.53 | 2.97 | 3.10 | 3.08 | 2.49 |
| CoT | 0.30 | 0.23 | 0.19 | 0.21 | 0.25 | 0.30 | 0.35 | 0.40 | 0.44 | 0.45 | 0.45 | 0.41 |

- **CoT roughly doubles from 1 to 3 m/s** (0.25 → 0.44).
- Yaw commands of ±0.5 to ±2 rad/s produce measured yaw rates of only 0.003–0.026 rad/s. Lateral commands of ±0.5 to ±1.5 m/s produce no sideways motion.
- Averages over all 44 rollouts:
  - CoT 0.34, mean power 45 W.
  - Wheel slip 0.036.
  - Pitch RMS 0.016 rad.
  - Peak wheel-ground force 182 N.
- The same checkpoint copied from its run folder (`model_5099`) gives identical results.

### 8.3 final.pt in the field validator, by contact model (all 10 kg, seeds 7301 and 7302)

| File | Date | Contact model | Trial @ request | Result (seed 7301 / 7302) |
|---|---|---|---|---|
| `field_baseline.csv` | 5 Nov 10:59 | old grass: rolling 0.012–0.014, hub drag 0.62–0.67 N·m | grass @3 | left lane 29 m / 39 m; 2.57 / 2.71 m/s; CoT 0.52 / 0.46 |
| | | | marble @3 | left lane 22 m / 19 m; 2.93 / 2.88 m/s; CoT 0.27 |
| | | | marble low battery @3 | left lane 18 m / 17 m; 2.56 m/s |
| | | | rough course @1.5 | **timeout at 9.9 m** / finished |
| | | | grass push left and right @1.5 | all 4 finished, drift 0.9–2.1 m |
| `football_baseline.csv` | 5 Nov 11:31 | new turf: rolling 0.004–0.006, hub drag 0.2 N·m | grass @3 | **self-collision 15 m / 13 m**; 2.73 / 2.72 m/s; CoT 0.36 / 0.34 |
| | | | damp grass @3 | self-collision 7 m / left lane 17 m |
| | | | marble and low battery @3 | same as above (marble contact unchanged) |
| | | | rough course and pushes | all 6 finished |
| `grass_speed_sweep.csv`, `candidate_grass.csv` | 5 Nov 17:41, 22:22 | new turf | grass and damp grass @4 | left lane at 19–22 m, peak 3.34–3.45 m/s |
| | | | grass and damp grass @5, @5.5, @6 | **self-collision within 1.8–3.1 m** in all 12 runs, peak only 2.30–2.55 m/s |

`field_baseline_seed7301.csv` is an earlier copy of the 7301 rows of `field_baseline.csv`, without the CoT columns.

What this showed:
- With the old grass model, the hub drag made turf much more expensive (CoT about 0.5).
- Moving to the measured turf model lowered CoT to about 0.35 but exposed **self-collision**, which led to the self-contact termination in the field stage.
- final.pt cannot handle any request of 5 m/s or more on turf.

### 8.4 field_v1 model_1300, extra columns (`analysis/field_validation.csv`)

This file is a standalone copy of model_1300's field validation; the outcomes match §3.3. It adds speeds and CoT:

| Trial @ request | average speed over the distance covered (7301 / 7302) | CoT |
|---|---|---|
| grass @5 | 3.68 / 3.72 m/s (peak 4.05 / 4.11) | 0.37 / 0.36 |
| damp grass @5 | 3.69 / 3.81 | 0.37 / 0.35 |
| marble @3 | 2.89 / 2.90 | 0.22 / 0.21 |
| marble @5 | 3.91 / 3.95 (peak 4.18 / 4.21) | 0.29 / 0.28 |
| marble low battery @4 | 3.61 / 3.65 | 0.28 / 0.27 |
| marble low battery @5 | 2.33 / 2.37 before the trunk hit | 0.38 / 0.37 |
| rough course @1.5 | 1.42 / 1.42 | 0.33 / 0.32 |
| grass pushes @1.5 | 1.43–1.44 | 0.18–0.20 |

**On marble at 3 m/s, model_1300 uses less energy than final.pt** (CoT 0.22 against 0.27). On turf at 5 m/s it costs about 0.37.

### 8.5 Terrain audit (`analysis/field_audit/`)

| Preset | Tiles | Finding |
|---|---|---|
| field | 160 (8 types × 20) | grass relief 18–48 cm, 33–67% of samples below 2° grade; rough_slope relief 0.9–3.75 m, only 1–2% below 2°; marble and patchwork perfectly flat; spawn error under 0.01 mm everywhere |
| robust | 280 (14 types × 20) | pyramid slopes up to 4.4 m relief; drops up to 50 cm; `random_rough` spawn error up to **37.5 mm** (spawn placed at the middle of the noise band); all others under 5 mm |
| rolling | 2 | flat only |

Plots: `training.png` and `grass_dash.png` (field preset), and `training.png` for robust and rolling.

### 8.6 Stability checks (`analysis/stability_checks/`, 4 Nov)

- **Unit tests:** 28 tests passed in 1.6 s (`unit_tests.log`). 55 source files parsed.
- **Smoke checks:** all five stages (rolling, skating, robust, field, sprint) ran 21 steps with finite values, the right shapes (actor 360, critic 414) and a working force reset.
- **Warm start and cap round trip:** passed.
- **Submitted files:** the original checkpoint and descriptor hashes are unchanged.
- **Not tested:** the GPU fleet was not tested in this check.
- **Command path on unchanged final.pt** (`transition_validation.json`):

| Metric | Raw commands | Bounded reference |
|---|---|---|
| Peak smoothed acceleration | 6.50 m/s² | 1.75 m/s² |
| Total absolute joint work | 2825 J | **2460 J** (−13%) |
| Mean contact slip | 0.135 | **0.113** |

### 8.7 Short checks and aborted runs (`logs/`)

| Run | Iterations | What it showed |
|---|---|---|
| `envcheck_terrain` (4 Nov) | 100 | cap 0.5 → 0.71, survival 0.98 |
| `envcheck_rewards` (4 Nov) | 100 | survival 0.88 at a 3.2 m/s cap, falls 0.31 → 0.23 |
| `envcheck_stroke` (4 Nov) | 100 | survival 0.88, falls 0.80 → 0.28 |
| `envcheck_rawcmd` (4 Nov) | 30 | ran cleanly; too short for survival statistics |
| `envcheck_research` (5 Nov) | 30 | survival 0.34, falls 0.17 → 0.22 (first impratio 100 run) |
| `envcheck_field` (5 Nov) | 30 | §3.1 |
| `envcheck_sprint` (5 Nov) | 30 | §3.2; `sprint_sweep` and `sprint_lift` exactly 0; self-contact up to 3.25 per iteration |
| `sprint_v1` (6 Nov), 8 launches | 2–16 each | never trained; self-contact 0.13–3.6 per iteration in the first iterations |
| `field_checks/*` (5 Nov) | 0–1 | integration, warm-start and command checks only |
| `finalcheck`, `viztest`, `envcheck_dbg`, short `hs_scratch` restarts on 2–5 Nov | 0–112 | setup and restart attempts; no results |

### 8.8 Unexplained or invalid results

- `scorecard1_skating.csv` has a last row whose checkpoint is just `final.pt` (a relative path). It shows 4 falls, a top speed of 0, 92% joint-limit violations and a 177.6° tilt. It is not the submitted policy (that row is in the same file, with normal results). It is most likely a wrong file or a mismatched contract, and is excluded.
- `2026-11-06_pod_speedtest` **crashed at start-up on RunPod**: `AttributeError: 'NoneType' object has no attribute 'eglQueryString'`, raised when importing MuJoCo's renderer on a headless pod (`logs/.../highspeed/field/pod_speedtest_20261106_141742.stdout.log`). It produced no iterations. field_v1 ran afterwards on the same pod, so the problem was worked around, but how is not recorded.

---

## Appendix: where everything is

| What | Path |
|---|---|
| Main task config | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py` |
| Commands and lanes | `xterra_loco/mjlab/tasks/velocity/mdp/commands.py` |
| Rewards | `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` |
| Curriculum | `xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py` |
| Velocity reference | `xterra_loco/velocity_reference.py` |
| Mirror symmetry | `xterra_loco/mjlab/rl/symmetry.py` |
| Experiments | `analysis/experiments/` (index: `INDEX.md`) |
| field_v1 checkpoints | `logs/him_rsl_rl/mjlab/highspeed/highspeed/2026-11-06_14-31-34_field_v1_20261106_142108/` |
| Submitted policy | `submission/final.pt` (from `logs/.../phase1/2026-11-03_18-26-32_hs_scratch_20261103_182628/model_5099.pt`) |
| Earlier notes | `progress.md`, `docs/policy_review_20261104.md`, `docs/stability_changes.md`, `docs/research_tricks_20261105.md`, `FIELD_ENVIRONMENT.md` |

Reproduce the field_v1 analysis:

```bash
cd ~/Documents/Inter-IIT/KP/xterra
.venv/bin/python scripts/experiment.py analyze analysis/experiments/2026-11-06_field_v1
```
