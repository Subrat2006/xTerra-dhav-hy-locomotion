<!-- Full project report (2026-11-16): problem, folder layout, where policy/rewards/env are defined and their current parameters, papers and techniques tried, every experiment and its result. Built from the code, docs/ and analysis/experiments/. -->
# xTerra DHAV-1W high-speed locomotion: project report

Status as of 16 November 2026. Every number below comes from the code or from a folder in `analysis/experiments/`; the source is named next to it. Where a result is unverified, the report says so.

**Contents**
1. The problem
2. Folder structure: where everything is defined
3. The policy and its parameters
4. The environment and its configuration
5. The rewards and their parameters
6. How we evaluate a checkpoint
7. Papers and sources we used
8. Techniques we tried, and what each one did
9. Every experiment, in order
10. Where we stand: the best checkpoints side by side
11. Open problems and next steps
12. Inconsistencies found while writing this report

---

## 1. The problem

We train one neural-network controller for the **DHAV-1W** (also called DHAV-Hy), a wheeled quadruped. Each of its four legs has a hip, a thigh and a calf joint, plus a driven wheel at the foot: 16 actuated joints in total.

**What the controller must do**
- Follow a velocity command (forward speed vx, sideways speed vy, turn rate wz) from a joystick or an evaluator.
- Carry a payload of **about 10 kg** at all times. Its centre of mass may sit up to ±7 cm off-centre horizontally and up to +14 cm higher.
- Survive a **250 N sideways push lasting 0.1 s**.
- Never tilt past **70°**: that counts as a fall.

**Rules from the organizers**
- The policy is **blind**: no camera and no height map, only the IMU (gyro and gravity direction) and joint encoders.
- Pure RL with PPO. No MPC.
- We may not change action scales, joint limits, motor torques, joint speed limits, the observation layout or the 50 Hz control rate.
- We may change the default joint angles and the PD gains. Wheel kd must stay at or below 1.5.
- The deployed actor takes **360 inputs** and `deploy.yaml` must be **schema 2**. The organizers' loader rejects anything else.

**How it is scored**

| Part | Weight |
|---|---|
| 100 m dash from standing, on the real robot, operator with a joystick | **60%** |
| Hidden simulation evaluation (raw, changing commands) | 25% |
| Technical report (must include ablations, failed ones too) | 10% |
| Presentation | 5% |

**Why it is hard.** The wheels alone cannot go fast enough.
- Wheel speed limit: 40 rad/s × 0.086 m radius = **3.44 m/s** rim speed. Motor torque reaches zero at 45 rad/s (3.87 m/s).
- Measured open-loop top speed on wheels only: about **3.1 m/s**.
- The organizers' hidden baseline reaches **5.54 m/s**.
- Anything above about 3.4 m/s has to come from the legs. The legs have their own limits: no-load speed is 19.03 rad/s for hip and thigh and only **9.52 rad/s for the knee**.

---

## 2. Folder structure: where everything is defined

### 2.1 The parent folder (one level above `xterra/`)

| Item | What it is |
|---|---|
| `xterra/` | **The working repository.** All training, evaluation and experiments happen here. Commit `7ebf09f` is the organizers' original code, so `git diff 7ebf09f` shows all our changes. |
| `xterra_high_speed_challenge/`, `xterra-main/` | Other copies of the code (an earlier organizer version and snapshots). Not used for training. A stray copy of `xterra_loco` on the Python path once broke an analysis run (see §9, capcheck_tol012). |
| `*.zip`, `xTerra.pdf` | Organizer download, code snapshots and the problem statement. |
| `deep-research/` | A research-tool plugin, not project code. |

### 2.2 Inside `xterra/`

```
xterra/
├── CLAUDE.md, progress.md, explain.md, file_explain.md, FIELD_ENVIRONMENT.md   handoff and explainer notes
├── docs/                         write-ups (approach, research, reviews, progress reports)
├── submission/                   what we hand in: final.pt, deploy.yaml, agent.yaml, MODEL_CARD.md
├── xterra_loco/                  ALL training code (Python package)
│   ├── mjlab/assets/dhav1w/      robot model (XML) and motor constants
│   ├── mjlab/tasks/velocity/
│   │   ├── config/dhav1w/        task registration, PPO config, environment and stage configs
│   │   └── mdp/                  rewards, commands, curricula, randomisation, payload, observations
│   ├── mjlab/terrains/           our terrain generators (football turf, potholes, ledges, drops...)
│   ├── mjlab/rl/                 runner, mirror symmetry, live viewer, logging
│   ├── velocity_reference.py     the smooth (jerk-limited) command reference
│   └── deploy/mjlab_writer.py    writes deploy.yaml (always schema 2)
├── scripts/                      training launchers and all evaluation tools
├── tests/                        unit tests and physics checks
├── analysis/experiments/         one folder per experiment + INDEX.md (the month's timeline)
└── logs/him_rsl_rl/mjlab/        TensorBoard logs and checkpoints of every run
```

### 2.3 Where each part is defined

| Part | File | What is in it |
|---|---|---|
| **Task registration** | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/__init__.py` | Registers `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1` (the main task) and `...-Field` |
| **Policy (network + PPO)** | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/rl_cfg.py` | Actor/critic MLP sizes, PPO hyperparameters, action-noise limits, mirror symmetry switch, deploy-contract checks |
| Runner | `xterra_loco/mjlab/rl/runner.py` | `XTerraOnPolicyRunner` (rsl-rl PPO runner with our checkpoint and cap handling) |
| Mirror symmetry | `xterra_loco/mjlab/rl/symmetry.py` | Left-right mirror maps for observations and actions |
| **Observations and actions** | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py` | Actor (360) and critic (414) observation groups, noise, action terms and scales |
| Robot and motors | `xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py` | PD gains, torque limits, no-load speeds, default pose, contact settings, action scales |
| **Environment (base)** | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_env_cfg.py` | Base scene, sensors, base reward set, terminations |
| **Environment (high-speed + stages)** | `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py` | **The main config file.** Episode length, payload, pushes, terrain mix, speed cap limits, reward tuning, and the six training stages (`robust`, `rolling`, `field`, `sprint`, `polish`, `polish_dr`) |
| **Reward functions** | `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` (+ `go2_parity_rewards.py`) | The code of every reward term. Weights are set in the two config files above. |
| Commands | `xterra_loco/mjlab/tasks/velocity/mdp/commands.py` | `XTerraVelocityCommand`: the command lanes (at-cap, dash, sprint, probe, low-speed, standing) |
| Smooth command reference | `xterra_loco/velocity_reference.py` | Cubic, jerk-limited ramp used by rewards and critic |
| Curricula | `xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py` | `speed_from_performance` (speed cap) and `terrain_levels_survival` |
| Domain randomisation | `xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py` | Pushes, surfaces, battery voltage |
| Payload | `xterra_loco/mjlab/tasks/velocity/mdp/payload.py` | The 9-11 kg box, its strap, COM shift, `payload_shake` |
| Terrain | `xterra_loco/mjlab/terrains/*.py` | Football turf, outdoor course, potholes, ledges, drops, surface grip bands (`surfaces.py`) |
| Training launcher | `scripts/mjlab/train.py`, `scripts/train_hs_dhav1w.sh` | `--training_stage`, `--warm_start`, warm-start/resume learning rate 1e-5 |
| Experiment tooling | `scripts/experiment.py` | `new` creates an experiment folder; `analyze` scores its checkpoints |
| Remote GPU | `scripts/runpod/`, `docs/runpod.md` | RunPod helpers (no changes to training code) |

---

## 3. The policy and its parameters

### 3.1 Network

| Setting | Value | Where |
|---|---|---|
| Actor | MLP 512-256-128, ELU, no obs normalisation | `rl_cfg.py` |
| Critic | separate MLP 512-256-128, ELU | `rl_cfg.py` |
| Action distribution | Gaussian, initial std 1.0, std clamped to [1e-6, 4.0] per action | `rl_cfg.py` |
| Action clip at the wrapper | ±100 (numerical safety only) | `rl_cfg.py` |

The std cap of 4.0 exists because the wheel action noise once grew from 1.18 to 84 over 10.6k iterations: past ±12 the wheel action saturates, the reward gradient there is zero, and the entropy bonus kept paying for more noise.

### 3.2 Actor input: 360 values

Six frames of history, 60 values each, laid out **term by term** (each term's 6 frames together, oldest first). A step-major layout of the same numbers would be a different input.

| Term | Size | Scale | Training noise |
|---|---|---|---|
| Velocity command (raw request) | 3 | 1 | none |
| Body angular velocity (gyro) | 3 | 0.25 | ±0.2 |
| Projected gravity | 3 | 1 | ±0.05 |
| Joint positions vs default (wheel angles zeroed) | 16 | 1 | ±0.01 rad (+ a fixed ±0.015 rad encoder bias per episode) |
| Joint velocities | 16 | 0.05 | ±0.5 rad/s |
| Last action | 16 | 1 | none |
| Pose command (height, pitch, roll) | 3 | 1 | none |

There is no speed sensor. The policy infers its own speed from the 6-frame history.

**The actor sees the raw command.** If the joystick jumps from 0 to 3 m/s, the actor sees 3.0 at once. The rewards are computed against a smooth reference instead (§4.6), so the policy learns to answer a step with its own gradual ramp. This keeps the organizers' schema-2 `deploy.yaml` valid.

### 3.3 Critic input: 414 values (training only)

Everything the actor sees (without noise), plus privileged data:
- true body linear velocity
- a terrain height scan
- wheel air time, wheel contact flags and wheel contact forces
- the smoothed command reference instead of the raw request

This is an asymmetric actor-critic: the critic judges better, while the actor only uses sensors the real robot has.

### 3.4 Actions: 16 values

Order, per leg FL, FR, RL, RR: hip, thigh, calf, wheel.

| Joint | Action type | Scale | Controller | Limits |
|---|---|---|---|---|
| Hip | position offset from default | 0.125 rad | PD, kp 40, kd 1 | 40 N·m, no-load 19.03 rad/s |
| Thigh | position offset | 0.25 rad | PD, kp 40, kd 1 | 40 N·m, no-load 19.03 rad/s |
| Calf (knee) | position offset | 0.25 rad | PD, kp 40, kd 1 | 80 N·m, no-load **9.52 rad/s** |
| Wheel | velocity target | 5 rad/s per unit, clipped ±45 | damping kd 0.5 | 14 N·m, curve 14·(1 − ω/45) |

Every joint uses a DC-motor torque-speed curve, so torque falls as the joint speeds up. Leg commands arrive 1-4 physics steps (5-20 ms) late, drawn at random. Default pose: hip 0, thigh 0.65 (front) / 0.87 (rear), calf −1.44 (front) / −1.375 (rear); stance height 0.44049 m.

### 3.5 PPO hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | rsl-rl 5.4 PPO |
| Steps per env per update | **48** (base config had 100; the organizers' example used 24) |
| Mini-batches / epochs | **4** / 5 |
| Learning rate | 1e-3, adaptive schedule targeting KL 0.01 |
| Warm start and resume LR | **starts at 1e-5** (our fix, `scripts/mjlab/train.py`) |
| γ / λ | 0.99 / 0.95 |
| Clip / entropy / value-loss coef / grad norm | 0.2 / 0.01 / 1.0 / 1.0 |
| Envs | 1024 on the laptop (RTX 4060, 8 GB), 4096 on RunPod |
| Mirror symmetry augmentation | on (`XTERRA_SYMMETRY=0` turns it off) |
| Checkpoint save interval | 100 (base); `--save_interval` for denser saving |

Mirror symmetry: every PPO sample is also trained in its left-right mirrored form. Joint swap `[4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11]`, hip signs negated, wheel swap `[1,0,3,2]`. `tests/check_mirror_physics.py` checks that mirrored states really produce mirrored observations.

---

## 4. The environment and its configuration

### 4.1 Simulation

| Setting | Training | Evaluator (organizers' XML) |
|---|---|---|
| Simulator | mjlab 1.5.3 on MuJoCo-Warp (GPU) | MuJoCo 3.10 on CPU |
| Physics step | 0.005 s, 4 steps per policy step → 50 Hz | 0.0005 s |
| Integrator | implicitfast | RK4 |
| Friction cone / impratio | elliptic / **100** (was 10 until 5 Nov) | elliptic / 100 |
| Wheel contact | condim 6, friction (0.8, 0.02, 0.01) | same |

### 4.2 Episodes and terminations

- Episode length **20 s**. Each command held **8-12 s**; 20% of commands are a stop.
- An episode ends on: tilt ≥ 70°, trunk touching the ground, invalid state (speed above 12 m/s or NaN), and in the field/sprint/polish stages also **self-contact** (legs or wheels touching each other, force > 1 N) and leaving the terrain grid.
- Fall penalty −200 (× 0.02 s step = −4, about one episode's reward).

### 4.3 Payload and disturbances (all stages)

| Item | Setting |
|---|---|
| Payload | **9-11 kg, never empty**, hung on a springy strap (time constant 0.02-0.06 s) |
| Payload COM shift | ±7 cm in x and y, 0 to +14 cm in z (ramped in as the speed cap grows to 2 m/s) |
| Trunk | mass ±7.35% (about ±1 kg), COM ±2 cm |
| Pushes | 250 N peak, 50-100% of it, 0.08-0.12 s, 80% from the side, every 4-8 s, 25% of episodes quiet |
| Surfaces | each episode draws a grip/softness/rolling point from grass to marble; 10% wet marble (grip 0.15-0.3); 30% get the evaluator's exact contact |

### 4.4 The six training stages

All stages share the code in §4.1-4.3. `--training_stage` picks one (`scripts/train_hs_dhav1w.sh` passes `field` by default).

| Stage | Terrain | What else changes | Used for |
|---|---|---|---|
| `robust` | 14-column mix: flat 25%, rough patches 16%, outdoor course 11%, ledges 7%, grass 6%, patchwork 6%, potholes 6%, obstacles 5%, random rough 4%, rough slope 4%, jump ramps 3%, drop 3%, slopes 2+2% | speed cap max 5.0 m/s | `submission/final.pt` |
| `rolling` | flat only | evaluator contact, no pose commands, no COM shift, pushes ≤125 N | sanity checks |
| `field` (team-designed) | football turf 62%, rough grass 10%, marble 8%, rough slope 7%, ledges 4%, drop (≤15 cm) 4%, potholes 3%, patchwork 2% | turf grip dry 0.45-0.80 / damp 0.30-0.60, rolling 0.002-0.006; battery sag (rest 0.86-1.0, sag up to 4%); `dash_drift` −0.3; dash lane 35%; self-contact ends episode; cap max 6 m/s | field_v1 |
| `sprint` | flat 45%, marble 20%, turf 35%, **no obstacles** | sprint lane 50%, dash 15%, nominal pose; leg penalties nearly removed; sweep/lift rewards; linear speed pay; cap max 8 m/s | sprint_v2 → model_1600 |
| `polish` | field terrain | field + sprint lane 35%, dash 25%; leg/landing penalties halfway back; joint-limit and self-collision costs ×2 | polish_check, polish_v1 |
| `polish_dr` | field terrain | polish + motor strength 0.85-1.05 per joint, kp/kd ×0.85-1.15, leg joint friction 0.2-0.6, turf rolling 0.002-0.010, wheel drag 0.2-0.4, latency legs 5-25 ms / wheels 0-20 ms, `torque_headroom` −0.5 | polish_dr_check (**model_75, current best**), polish_dr_v1 |

### 4.5 Command lanes

`mdp/commands.py` gives each robot a lane that decides its command pattern.

| Lane | What it asks | Share (robust) | Field | Sprint | Polish |
|---|---|---|---|---|---|
| at-cap | forward at the current speed cap | 25% | | | |
| dash | from rest to the cap, held all episode, no turning | 10% | 35% | 15% | 25% |
| sprint | joystick-like: launch from rest to 3.5-8 m/s, then every 4-10 s a new sprint speed (60%), ease to 1-3 m/s (25%) or full stop (15%), ±0.25 rad/s steering | 0 | 0 | 50% | 35% |
| low-speed | slow speeds | 15% | | | |
| probe | one axis above the cap | 15% | | | |
| forward-only | no vy/wz | 10% | | | |
| standing | stop | 20% of commands | | | |

Sprint and dash are drawn once per episode. The other fractions apply to the envs left over, so their real share is smaller (probe is about 5% in field). Yaw commands go up to ±1.5 rad/s; reverse up to 2 m/s.

### 4.6 Smooth command reference

`xterra_loco/velocity_reference.py` turns each raw request into a cubic, jerk-limited ramp. Rewards and the critic use it; the actor does not.

| | Forward | Lateral | Yaw |
|---|---|---|---|
| Acceleration limit | 2.5 m/s² | 1.0 m/s² | 2.0 rad/s² |
| Braking limit | 2.5 m/s² | 1.2 m/s² | 2.5 rad/s² |
| Jerk limit | 8 m/s³ | 4 m/s³ | 8 rad/s³ |

A 0→3 m/s step ramps over about 1.8 s. On the unchanged `final.pt`, this cut the peak acceleration in a step test from 6.50 to 1.75 m/s².

### 4.7 Curricula

**Speed cap** (`speed_from_performance`): the maximum forward speed asked of the at-cap and dash lanes.
- Starts at 0.5 m/s. Ceiling 5.0 (robust), 6.0 (field), 8.0 (sprint, polish).
- **Promotes +0.1 m/s** when, for two windows in a row, survival ≥ 0.90 **and** settled tracking RMSE ≤ max(0.15, 0.12 × cap).
- **Demotes** when survival drops below 0.75.
- Start-up grace: no demotion until a window reaches 0.75 survival or 5 episode lengths pass after a start or resume.
- Sprint episodes do not count toward the cap.

**Terrain levels** (`terrain_levels_survival`): 20 difficulty rows. Robots that cover enough distance move to harder rows. Terrain levels are not saved in checkpoints, so they restart at 0 after a resume.

---

## 5. The rewards and their parameters

The reward is a weighted sum of about 45 terms. Two global rules:
- Each ordinary term is clamped to **10 weighted units per second**, so a single physics glitch can't wreck the critic. The fall penalty is the only exception.
- The base weights are in `phase1_env_cfg.py`; `_tune_rewards()` in `phase1_highspeed_env_cfg.py` changes some of them; each stage then changes a few more.

### 5.1 All terms, with the weight in each stage

Empty cells mean "same as the column to the left".

**a) Do what was asked**

| Term | Robust / field | Sprint | Polish / polish_dr | What it pays for |
|---|---|---|---|---|
| `track_lin_vel_x` | 1.0 | | | forward speed near the reference (exp kernel, std up to 1.2) |
| `track_lin_vel_x_tight` | 1.0 | | | same, narrow kernel (std 0.3) |
| `track_lin_vel_x_lin` | 0.3 (scale 6; field 7) | **3.0 (scale 4)** | **3.0 (scale 4)** | linear pay per m/s closer to the request; 0.75 per m/s in sprint |
| `track_avg_lin_vel_xy` | 0.5 | | | speed averaged over a window |
| `track_lin_vel_y` / `_y_lin` | 1.5 / 0.75 | | | sideways speed |
| `track_ang_vel_z` / `_z_lin` | 1.5 / 0.3 | | | turn rate (std 0.15-0.5) |
| `directional_progress` | 1.0 (normaliser 5; field 6) | 1.0 (normaliser 8) | 1.0 (8) | distance covered in the commanded direction |
| `wheel_rolling` | 0.5 | | | wheels roll rather than skid |
| `lift_wheels_when_stalled` / `lift_blocked_wheel` / `lift_body_when_stalled` | 0.5 / 0.25 / 0.5 | | | lift when blocked (the policy is blind, it can only react) |
| `sprint_sweep` | — | **1.0** | 1.0 | grounded wheels moving backward relative to the body (legs adding speed). Paid only for requests above 3.3→3.8 m/s and real speed above 2.6→3.0 m/s |
| `sprint_lift` | — | **0.05 per landing** | 0.05 | each landing scored by air time: under 0.08 s costs, 0.2 s pays fully |

**b) Stay upright**

| Term | Robust / field | Sprint | Polish |
|---|---|---|---|
| `fall_penalty` (once per fall, self-contact counts in fast stages) | −200 | | |
| `flat_orientation` | −2.5 | | |
| `base_height` (measured against the ground under the body) | −5.0 | | |
| `com_over_wheels` (COM outside the wheel polygon, 0.04 s look-ahead) | −20 | | |
| `lin_vel_z` (vertical bounce) | −1.0 | | |
| `ang_vel_xy` (roll/pitch rate) | −0.05 | | |
| `base_jerk` | −0.02 | | |
| `payload_shake` | −0.2 | | |
| `dash_drift` (squared cross-track error on dash envs, field and polish only) | field −0.3 | — | −0.3 |

**c) Protect the hardware**

| Term | Robust / field | Sprint | Polish | polish_dr |
|---|---|---|---|---|
| `joint_pos_limits` (legs) | −5 | −5 | **−10** | −10 |
| `joint_vel_limits` (legs, from 85% of no-load speed) | −1 | | | |
| `wheel_speed_limit` (above 39 of 40 rad/s) | −1 | | | |
| `self_collision` | −5 | −5 | **−10** | −10 |
| `soft_landing` | −0.002 | **−0.0005** (×0.25) | −0.001 (×0.5) | |
| `ground_reaction_force_moving` | −2e-5 | −5e-6 (×0.25) | −1e-5 (×0.5) | |
| `joint_torques` | −2e-5 | | | |
| `mechanical_power` (faded, see 5.2) | −2e-4 | | | |
| `torque_headroom` (legs above 85% of the torque the DC curve allows at the current speed) | — | — | — | **−0.5** |

**d) Move smoothly**

| Term | Weight (faded terms marked *) |
|---|---|
| `action_rate`* | −0.08 |
| `smoothness`* (second difference of actions) | −0.04 |
| `wheel_action_rate` / `wheel_action_smoothness` | −0.01 / −0.005 |
| `wheel_action_saturation` (wheel action beyond 9) | −0.001 |
| `reference_acceleration` (accelerating unlike the smooth reference) | −0.25 |
| `joint_pos_penalty`* (distance from default pose) | −0.5 |
| `joint_deviation_hip`* | −0.1 |
| `wheel_air_dwell`* | −1.0 |
| `wheel_contact_cycles`* | −0.005 |

**e) Behave sensibly at low command**

| Term | Weight |
|---|---|
| `stand_still` | −0.5 |
| `no_command_motion` | −0.005 |
| `stalled` | −0.5 |
| `off_direction` | −0.5 |

### 5.2 Fading leg penalties

The terms marked * are multiplied by a factor that falls from 1 to a **floor** as the command rises from 2.5 m/s to 3.44 m/s (the wheels' limit). Below 2.5 m/s the legs should stay quiet; above 3.44 m/s they are allowed to move, and need to. Limits, collisions and falls never fade.

| Term | Robust / field floor | Sprint floor | Polish floor |
|---|---|---|---|
| `action_rate` | 0.5 | **0.1** | 0.25 |
| `smoothness` | 0.5 | **0.1** | 0.25 |
| `joint_pos_penalty` | 0.2 | 0.1 | 0.15 |
| `joint_deviation_hip` | 0.3 | 0.2 | 0.25 |
| `mechanical_power` | 0.5 | 0.3 | 0.4 |
| `wheel_air_dwell` | 0.2 | 0 | 0.1 |
| `wheel_contact_cycles` | 0.2 | 0 | 0.1 |

---

## 6. How we evaluate a checkpoint

All tools run on CPU MuJoCo with the organizers' robot XML and the `deploy.yaml` contract, with a 10 kg payload.

| Tool | What it measures |
|---|---|
| `scripts/scorecard_dhav1w.py` (suite `stability_v3`) | Flat ground: top speed, 3 m/s cruise error, 0→3→0 m/s step (peak acceleration, braking, tilt), yaw at 2 m/s, lateral, 4 pushes, small terrain, joint-limit violations, cost of transport |
| `scripts/validate_field.py` | 24 dashes of 100 m (grass, damp grass, marble, marble on low battery; requests 3/4/5 m/s; 2 seeds) inside a ±4 m lane, plus 6 short trials. Carries at least ±2/24 of noise. |
| `analysis/experiments/2026-11-10_hardware_plausibility/check_hardware.py` | Gait signals that matter on hardware: leg speed vs no-load, torque saturation, impacts, landings per second, jitter |
| `scripts/eval_realworld.py` | **The independent, realistic test.** Each seed is a "test day" with its own turf generator, grip changing every 10 m, camber, sensor noise and bias, IMU mounted off by 0.5-2°, motor strength 85-100%, ±15% gain error, 10-25 ms latency on all joints, off-centre payload. Trials: open and operator-steered 100 m dashes with a stop after the line, a push at speed, a 40 s joystick course. Days 101-105 by default (35 rollouts per model). |

Why the last tool exists: the first three share the training's turf generator and use perfect sensors and motors, so a policy can look good there for the same reasons it looks good in training.

---

## 7. Papers and sources we used

"Applied" means it is in the code now. "Read" means it shaped a decision but nothing from it is implemented.

### 7.1 Applied

| Source | What we took | Result |
|---|---|---|
| Mittal et al. 2024, symmetry augmentation ([arXiv:2403.04359](https://arxiv.org/abs/2403.04359)) | Left-right mirror augmentation in PPO (`symmetry.py`) | On since 5 Nov. No run with it off, so its effect alone is not measured. |
| Shin et al., Hound ([arXiv:2312.17507](https://arxiv.org/abs/2312.17507)) | The **dash lane**: start from rest and ramp to top speed, the exact shape of the scored run | In since 5 Nov; the field stage raised it to 35%. field_v1 went from 0/24 to 8-9/24 finished dashes (together with other field changes). |
| Rudin et al. ([arXiv:2109.11978](https://arxiv.org/abs/2109.11978)) and robot_lab / legged_gym | Bigger rollouts: 48 steps per env, 4 mini-batches | In since 5 Nov. Not ablated separately. |
| MuJoCo docs + evaluator XML | Train at impratio 100 (was 10), same as the evaluator | In since 5 Nov. Not ablated separately. |
| Lee, Bjelonic et al., wheeled ANYmal ([arXiv:2405.01792](https://arxiv.org/abs/2405.01792)) and Wheel-Legged-Gym | Keep paying near top speed instead of a flat exp kernel | Our version is `track_lin_vel_x_lin` at weight 3.0 in sprint; one of the three changes that broke the 4 m/s ceiling. |
| HIM / tron1 / robot_lab domain-randomisation ranges | Motor strength, Kp/Kd error, latency | Added in `polish_dr` (13 Nov): first checkpoint with zero realistic falls. |
| Chamorro et al., blind stair climbing ([arXiv:2402.06143](https://arxiv.org/abs/2402.06143)), organizers' reading list | Stall penalty when a command is given but the robot doesn't move | Our `stalled` and lift-when-stalled terms follow the same idea. |

### 7.2 Read, used to decide, not implemented

| Source | What it told us |
|---|---|
| Quadruped skating co-design ([arXiv:2603.18408](https://arxiv.org/html/2603.18408v1)) | With in-line wheels, push strokes give almost no forward traction. Explained why our skating ablations failed; skating was removed. |
| Margolis et al., Rapid Locomotion ([arXiv:2205.02824](https://arxiv.org/abs/2205.02824)) | Widening the speed range fails without an adaptive curriculum. Supports our speed cap. A 2-D (vx, wz) grid could help yaw at speed; not built. |
| Tao et al., speed limit ([arXiv:2609.13289](https://arxiv.org/abs/2609.13289)) | Commands sampled near the current speed. **Rejected**: the real driver sends steps. Its actuator-model part is still worth reading. |
| Ji et al. / DreamWaQ ([arXiv:2301.10602](https://arxiv.org/abs/2301.10602)) / HIM ([arXiv:2312.11460](https://arxiv.org/abs/2312.11460)) | A velocity estimator from history. Judged the highest-value architecture change; not built (needs a runner and evaluator change). |
| LCP, Lipschitz-constrained policy ([arXiv:2410.11825](https://arxiv.org/abs/2410.11825)) | Smoothness through a gradient penalty instead of a filter. Not tried. |
| Organizers' reading list (`docs/wheel_legged_rl_research.md`): Bjelonic MPC, FLORES, Wang et al. recovery, DIABLO sparse MoE | Background for the action split and the rolling-vs-stepping conflict. |

### 7.3 New reading list (16 Nov), not yet tried

From `docs/research_policy_reward_constraints_20261116.md`:
- **CaT, Constraints as Terminations** ([arXiv:2403.18765](https://arxiv.org/abs/2403.18765)): the suggested next experiment, applied to the hardware limits (knee speed first).
- Kim et al., rewards plus constraints (T-RO 2024, [arXiv:2308.12517](https://arxiv.org/abs/2308.12517)); Lee et al., constrained RL comparison ([arXiv:2309.15430](https://arxiv.org/abs/2309.15430)); P3O; barrier-based style rewards ([arXiv:2409.15780](https://arxiv.org/abs/2409.15780)).
- Hound's torque-region constraint and torque spreading across legs (matches our knee bottleneck).
- MoE-Loco ([arXiv:2503.08564](https://arxiv.org/abs/2503.08564)) for the rolling-vs-sweep conflict.

---

## 8. Techniques we tried, and what each one did

| # | Technique | Date | Result | Kept? |
|---|---|---|---|---|
| 1 | Adaptive speed cap curriculum | 1 Nov | Keeps the fleet from collapsing; stalled at 3.2 m/s because of a tolerance bug (#8) | Yes |
| 2 | NaN contact guard | 2 Nov | Stopped critic crashes on rough ground (root cause never found) | Yes |
| 3 | Skating lane + small style rewards | 4 Nov | **Failed.** Reward terms stayed ~0, robot got slower (2.61 vs 2.94 m/s) | Removed |
| 4 | Stronger stroke rewards, 6000 iterations | 4 Nov | **Failed.** No stroke, cap demoted 3.2→3.0, 2.38 m/s | Removed |
| 5 | Evaluator-matched contact, fixed cap demotion, settled-RMSE promotion, 20 s episodes, finite push pulses | 4 Nov | Fixed the defects the policy review found | Yes |
| 6 | Smooth jerk-limited reference for rewards and critic (actor sees raw command) | 4 Nov | Peak acceleration 6.50→1.75 m/s² on final.pt, no cruise loss | Yes |
| 7 | impratio 100, 48-step rollouts, dash lane, mirror symmetry | 5 Nov | Ran cleanly; no separate ablations | Yes |
| 8 | Field stage (turf, self-contact termination, DashDrift, battery sag) | 5-6 Nov | 3.00→3.96 m/s, dashes 0/24→8-9/24, self-collision gone | Yes |
| 9 | Cap promotion tolerance 0.05→0.12 | 7 Nov | Promotion works again | Yes |
| 10 | Cap start-up grace | 8 Nov | Held the cap through start-up, but the cap still never climbed on field | Yes |
| 11 | Warm-start (and resume) learning rate 1e-5 | 11-12 Nov | Stopped the fresh-optimizer damage that broke every warm start | Yes |
| 12 | Sprint v2: half the envs asked 3.5-8 m/s, linear speed pay, leg penalties eased | 11 Nov | **4.06→5.25 m/s in 150 iterations**; 5.63 m/s at 2000 | Yes |
| 13 | Hardware plausibility check | 10 Nov | Exposed leg speed near no-load, impacts, jitter | Yes (tool) |
| 14 | Independent realistic evaluation | 12 Nov | Flat top speed doesn't carry over; final.pt falls 30/35 | Yes (tool) |
| 15 | Polish stage (field + sprint lane, penalties halfway back) | 12 Nov | model_100: 18/24 dashes, pos violations 1.05%→0.25%; impacts and torque saturation unchanged | Yes |
| 16 | Actuator/turf randomisation + torque_headroom | 13 Nov | model_75: **0 falls in 105 realistic rollouts**, fastest 100 m; torque saturation unchanged | Yes |

---

## 9. Every experiment, in order

Each folder in `analysis/experiments/` holds the goal, the pass criteria, the numbers and the conclusions. Folders marked *(retro)* were rebuilt on 10 Nov from TensorBoard logs and notes.

### Phase 1: from scratch to the first submission (1-3 Nov)

| Experiment | Question | Result | Verdict |
|---|---|---|---|
| `2026-11-01_scratch_first_attempt` *(retro)* | Does the new high-speed task train at all? | Episodes ended in 0.7 s on trunk contact; cap stuck at 0.5. The exact setup fix was not recorded. | FAIL |
| `2026-11-02_tooling_checks` *(retro)* | Do the live viewer and launch scripts work? | Yes. | Tooling only |
| `2026-11-02_scratch_early_failures` *(retro)* | Does training progress after the fix? | Two runs ended early (76 and 45 iterations) while getting worse; probably the NaN critic crashes (unverified). Led to the NaN guard. | FAIL |
| `2026-11-03_phase1_from_scratch` *(retro)* | Long from-scratch run, 5099 iterations, 1536 envs | **`submission/final.pt`** (model_5099). Cap 0.5→3.2, survival fell 0.93→0.81. Top speed ~3.1 m/s, 2.49 at a 5 m/s request. Ignores lateral and yaw. | Became the submission |

### Phase 2: trying to get leg speed, and finding training defects (4 Nov)

| Experiment | Question | Result | Verdict |
|---|---|---|---|
| `2026-11-04_envcheck_terrain_rewards` *(retro)* | Do the new terrain and reward changes train cleanly? | Yes. | Check |
| `2026-11-04_skate_ablation` *(retro)* | Can a skating gait beat ~3.2 m/s? | Skate rewards peaked at 0.0016 per episode; no wheel lift; 2.61 m/s vs 2.94. Stopped at 535 of 6000. | **FAIL** (negative ablation) |
| `2026-11-04_stroke_ablation` *(retro)* | Do stronger stroke rewards over 6000 iterations work? | No stroke; cap demoted to 3.0; 2.38 m/s; collapses to 0.76 m/s on a 4.5 m/s step. Only yaw improved. | **FAIL** (negative ablation) |
| `2026-11-04_policy_review` *(retro)* | What do the policies really do; are there code defects? | 3 P1 defects (contact differs from evaluator, cap can't drop during collapse, endpoint tracking doesn't prove a held speed) and 2 P2. final.pt pitches 18.4° on a 0→4.5 step. | Findings |
| `2026-11-04_stability_fixes` *(retro)* | Do the fixes and the smooth reference work? | Peak acceleration 6.50→1.75 m/s², tilt 6.0°→4.9°, 28 tests pass. | PASS |

### Phase 3: research tricks and the field stage (5-7 Nov)

| Experiment | Question | Result | Verdict |
|---|---|---|---|
| `2026-11-05_research_tricks` *(retro)* | Which cheap literature tricks fit, and what is the wheel-only ceiling? | Wheels alone: ~3.1 m/s. Tricks run cleanly (6.24 GB, 5.9 s/iteration). | Check |
| `2026-11-05_field_stage_checks` *(retro)* | Is the turf terrain sane; how does final.pt do on a 100 m field dash? | Terrain OK. final.pt leaves the ±4 m lane at 17-30 m and hits its own wheels. | Baseline |
| `2026-11-05_envcheck_field` | 30-iteration GPU check of the field stage | 5.4 GB, ~5.1 s/iteration, survival 0.79, self-contact as frequent as falls. | Check |
| `2026-11-05_envcheck_sprint` | 30-iteration GPU check of the first sprint stage | Sweep and lift rewards ~0; self-contact 0.41 vs falls 0.13. | Check |
| `2026-11-06_pod_speedtest` | RunPod throughput | Crashed at start: no EGL display on a headless pod. | FAIL (crash) |
| `2026-11-06_field_v1` | Field-stage training, 4096 envs on RunPod, from final.pt | **Top speed 3.00→3.96 m/s**, above the wheels' rim speed, through a fast diagonal hop-trot. Dashes 0/24→9/24 (m1000), 8/24 (m1300). Self-collision gone. Still: lane leaving in 14/24, lateral ignored, cap stuck at 3.2. Stopped at 1300 of 3000. | PASS (big step) |
| (sprint_v1, 6 Nov) | First sprint run | Launched 8 times, stopped by hand each time, no result. Logs deleted on 10 Nov. | No result |

### Phase 4: trying to raise the speed cap (7-10 Nov)

| Experiment | Question | Result | Verdict |
|---|---|---|---|
| `2026-11-07_capcheck_tol012` | Does the cap climb above 3.2 after the tolerance fix? | Promotion works (RMSE 0.16, survival 0.93), but the cap first fell 3.2→2.6. Later traced to warm-start damage. | FAIL (fix works, cap fell) |
| `2026-11-08_capclimb_grace` | Does it climb once start-up demotion is blocked? | Grace held 3.2, but survival peaked at 0.875 < 0.90 while terrain got harder; cap demoted to 2.9. Every checkpoint worse than model_1300 (dashes 0-2/24). | **FAIL** |
| `2026-11-10_hardware_plausibility` | Would these gaits be plausible on the real robot? | field_v1's speed comes from a hop-trot with legs at 82-90% of no-load speed and 9-14 landings/s. Real motors give almost no torque there. | Findings |

**Lesson:** on the field stage, the survival rule stops the cap, not tracking. Speed has to come from somewhere else.

### Phase 5: the speed breakthrough (11-12 Nov)

| Experiment | Question | Result | Verdict |
|---|---|---|---|
| `2026-11-11_sprint_v2_check` | Does the new sprint stage raise top speed above 4.06 m/s in 150 iterations? | Top speed went **down** (2.79-3.23 m/s). Cause: a warm start builds a fresh Adam optimizer at LR 1e-3 that moves every weight by ~0.003 in the first update; the donor fell over after one update. | **FAIL** — found the warm-start bug |
| `2026-11-11_sprint_v2_check_lr` | Same, with the warm start at LR 1e-5 | **4.06→5.25 m/s in 150 iterations**, no falls at 3-8 m/s requests. Costs: push recovery 3/4, legs up to 1.06× no-load speed, 3.3% joint-limit violations. | **PASS** |
| `2026-11-11_sprint_v2` | Long run, 2000 iterations, 4096 envs | **5.63 m/s** (model_1998), ~5.1 m/s by iteration 200, then a plateau. Legs at 95-100% of no-load speed. Yaw error 0.53 and self-contact 0.40 miss their limits. Best balance: **model_1600** (5.34 m/s, 12/24 dashes). The resume at 1200 repeated the LR damage (fixed after). | PARTIAL |

**Why sprint v2 worked** (three changes at once, not ablated separately):
1. Ask for more: half the robots are asked 3.5-8 m/s. Before, the cap sat at 3.2, so only ~5% of robots were ever asked beyond the wheels.
2. Pay linearly for speed: 0.75 per m/s instead of 0.04, so going from 3 to 4 m/s while 8 is asked is worth something.
3. Charge the legs less: `action_rate` and `smoothness`, the largest costs, grow with the square of stroke size. Floors went to 0.1.

### Phase 6: making the fast gait survive the real world (12-15 Nov)

| Experiment | Question | Result | Verdict |
|---|---|---|---|
| `2026-11-12_realworld_eval` | Build an independent, realistic test; score the reference checkpoints | Sprint models run 100 m in ~27.4 s vs 29.1 s for field_v1 m1300: only ~6% faster. Leg torque saturated 12-14% of the time, impacts 5-5.7 body weights (p99). final.pt falls 30/35. No policy holds a ±4 m lane without steering. Rolling resistance, wheel drag and motor strength cost the most speed. | Tool + baseline |
| `2026-11-12_polish_check` | 150 iterations of `polish` from model_1600 | **model_100**: 5.45 m/s, **18/24 dashes**, pos violations 0.25%, 2 realistic falls, 26.9 s. model_149: 7 falls. Torque saturation (16%) and impacts (5.3 BW) did not improve. | m149 FAIL, m100 PARTIAL |
| `2026-11-13_polish_dr_check` | 150 iterations of `polish_dr` from model_1600 | **model_75**: **0/35 falls**, median 100 m **26.0 s** (fastest), impacts 4.57 BW, 18/24 dashes, pos violations 0.04%, 5.16 m/s. Torque saturation still 13-14.5%: measured cause is the **knee hitting its speed limit** (calf saturated in 52% of physics steps at 6 m/s), not torque spikes. Confirmed on 10 more test days: 0 falls in 70, steered 19/20. Weak spot: 7.6 m to stop after the line. | PARTIAL — **current best** |
| `2026-11-15_polish_v1` | Full-length `polish` from model_1600, 4096 envs (control run) | Running or not yet analysed; local logs reach model_850. | In progress |
| `2026-11-15_polish_dr_v1` | Full-length `polish_dr` from model_1600, 4096 envs | Not yet analysed; local logs hold only model_0 (likely running remotely). | In progress |

---

## 10. Where we stand: the best checkpoints side by side

10 kg payload throughout. "Realistic" columns are from `eval_realworld.py`, days 101-105 (35 rollouts) unless marked.

| Checkpoint | Flat top speed | Field dashes /24 | Realistic falls | Median 100 m (steered) | Impact p99 (body weights) | Leg torque saturation |
|---|---|---|---|---|---|---|
| `submission/final.pt` (from scratch) | 3.0-3.06 m/s | 0 | 30/35 | never finished | 1.1 | 1.8% |
| field_v1 model_1300 | 3.96 m/s | 6-8 | 2/35 | 29.1 s | 3.7 | 2.5% |
| sprint_v2 model_1600 | 5.34 m/s | 12 | 15/105 (15 days) | 27.4 s | 5.4 | 13.5% |
| sprint_v2 model_1998 | 5.63 m/s | 2 | 2/35 | 27.3 s | 5.0 | 14.0% |
| polish_check model_100 | 5.45 m/s | **18** | 3/105 (15 days) | 26.9 s | 5.3 | 16-17% |
| **polish_dr_check model_75** | 5.16 m/s | **18** | **0/105** (15 days) | **26.0 s** | **4.6** | 14.5% |

**Plain reading:**
- The fastest flat-ground policies (5.3-5.6 m/s) sit around the organizers' 5.54 m/s baseline.
- On realistic turf the gain shrinks to about 6-10% in 100 m time, because rolling resistance, drag and weaker motors take most of it.
- model_75 is the best candidate for the real robot: it never fell in 105 realistic rollouts and ran the fastest 100 m.
- `submission/final.pt` is still the old wheel-only policy. It has not been replaced.

---

## 11. Open problems and next steps

1. **Knee speed saturation.** The calf runs into its speed limit in about half of the physics steps at 6 m/s. `joint_vel_limits` charges from 85% of the *nominal* no-load speed, but battery sag lowers the real one by 3-14%. Next: charge knee speed against the battery-scaled no-load speed from about 0.7, or try CaT (constraints as terminations) on the hardware limits. Expect some loss of top speed.
2. **Lane drift.** No policy keeps a ±4 m lane open-loop. On the real run the operator steers, but yaw tracking at speed (error 0.47-0.68) is still weak.
3. **Braking.** model_75 needs 7.6 m to stop after the line (model_1600: 4.8 m).
4. **Checkpoint-to-checkpoint variance.** Neighbours 25-50 iterations apart swing from 6/24 to 18/24 dashes. Pick deployment checkpoints by evaluating many, never by taking the last.
5. **Analyse polish_v1 and polish_dr_v1** and fill their Conclusions.
6. **Hardware calibration.** Every realistic-eval number is a calibrated guess. One turf top-speed run on wheels only, one free-wheel spin-down and one timed 100 m would replace them.
7. **Not done:** velocity estimator, LCP smoothing, wheel-radius randomisation, isolated ablations of symmetry, impratio and rollout size.
8. **Update `submission/`** with the chosen checkpoint, its `deploy.yaml` and `agent.yaml` from the same run, and a rewritten model card.

---

## 12. Inconsistencies found while writing this report

The first five were fixed on 17 Nov. None of them changed a result.

| Where | Problem | Status |
|---|---|---|
| `submission/MODEL_CARD.md` | Was still the organizers' worked-example text (iteration 1000, 1 m/s top speed, SHA256 `886715d9…`), while the real `final.pt` (SHA256 `6fe9e3c6…`) is our model_5099. | **Fixed.** The card now describes model_5099: its training run, `agent.yaml` hyperparameters, current SHA256 values, flat and realistic results and limits. Weights, `deploy.yaml` and `agent.yaml` are unchanged. |
| `CLAUDE.md` §4, sprint lane | Said launch to 3.5-5.5 m/s and holds of 2-5 s. Those are the `commands.py` defaults; the sprint stage overrides them to 3.5-8 m/s and 4-10 s. | **Fixed.** |
| `CLAUDE.md` §4, sprint fade floors | Said action_rate and smoothness floor 0.25. The code uses 0.1 (0.25 is the polish floor). | **Fixed,** including the ×0.25 landing weights. The stage list now includes polish and polish_dr. |
| `CLAUDE.md` §8, open work | Items 1-2 (scripted stroke test, imitation reward) were overtaken by sprint_v2, which reached 5.6 m/s without them. | **Fixed:** marked as overtaken, kept for the record. |
| `docs/approach_20261112.md` §2, §4 | Listed only the robust, field and sprint stages. | **Fixed:** rolling, polish and polish_dr added to the stage list and the terrain table. |
| Ablations | Mirror symmetry, impratio 100, 48-step rollouts and each of the three sprint-v2 changes were never ablated alone. | **Open.** It needs training runs. Until then, this report credits the combination, not each change. |
