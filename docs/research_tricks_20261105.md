<!-- Ranked, sourced tricks from open wheeled-legged RL code and papers, checked against this repo's setup. -->

> **Applied on 5 November** (the rest of this document is the research as found):
> - **Skating removed:** the skate rewards, skate lane and `skating` training stage are gone. The leg-motion fade is back to the floors `final.pt` trained with. The `skate_*` reward functions stay in `mdp/rewards.py` but no config uses them.
> - **impratio 100** in training, matching the evaluator XML (`_IMPRATIO` in `phase1_highspeed_env_cfg.py`).
> - **Rollouts:** 48 steps per env and 4 minibatches (`rl_cfg.dhav1w_phase1_ppo_runner_cfg`).
> - **Dash lane:** 10% of episodes start from rest with the command at the speed cap, vy = yaw = 0, held all episode, and they count toward the speed cap (`rel_dash_envs`).
> - **Mirror augmentation:** rsl-rl `Symmetry` with the maps in `xterra_loco/mjlab/rl/symmetry.py`, verified against physics by `tests/check_mirror_physics.py`. Set `XTERRA_SYMMETRY=0` to turn it off.
> - **Not done yet:** the velocity estimator (§1.2, an architecture change needing its own run and evaluator/runner updates), LCP (§3) and the extra randomisation (§5).
# Tricks to improve the DHAV-1W policy and training environment

Researched 5 November 2026 from open repositories (robot_lab, Wheel-Legged-Gym, tron1-rl-isaacgym, unitree_rl_lab, HIMLoco, rapid-locomotion-rl, mjlab) and papers. Every item is checked against this repo. **Fit** says whether it respects the contract:
- blind actor
- the same 60-value frame in term-major order (history length may change)
- schema-2 `deploy.yaml`
- Pi-class inference
- pure RL

Items marked *unverified* rest on a source the research could not read in full.

## 0. Measured here first: where the speed plateau comes from

- **Our wheel target is not the bottleneck.** robot_lab Go2W lets wheel velocity targets run to about 500 rad/s and lets the torque limit do the clipping. Ours are clipped at ±45 rad/s (`submission/deploy.yaml`), the motor's no-load speed. With kd 0.5, the DC-motor curve `14·(1 − ω/45)` N·m is the binding limit at every speed, so raising the target clip adds no torque. Not worth changing.
- **Wheels alone are close to their ceiling.** I drove the evaluator model (0.5 ms RK4, impratio 100, nominal contact) open loop, with legs held at the default pose and wheels commanded at 45 rad/s. It settled at about 36 rad/s (3.1 m/s rim), using 2.7 N·m per wheel, roughly everything the curve allows there. The policy already holds 34.3 rad/s (2.95 m/s).
  - The rolling-only headroom is therefore about +0.1–0.3 m/s.
  - Script: the scratchpad `wheel_top_speed.py`. The open-loop body pitched about 20° without a controller, so treat 3.1 m/s as approximate.
- **Skating with in-line wheels gives little.** The quadruped skating co-design paper finds that with wheels at 0° yaw, forward traction from push strokes "is almost zero" (https://arxiv.org/html/2603.18408v1). That matches our failed attempts.
  - Driven wheels with a fore-aft leg sweep are a slightly different case, but no source shows a sustained gain.
  - **Recommendation:** stop paying for skating. The best remaining speed levers are (a) the last 0.1–0.3 m/s on wheels and (b) a faster, cleaner start: the dash is timed from standing.

## 1. Highest value, fits the contract

### 1.1 Train with the evaluator's impratio (100, not 10)

- **Problem:** `env_cfgs.py:109` trains at `impratio = 10`, while the evaluator XML uses `impratio="100"`, both with elliptic cones. impratio sets how stiff friction is relative to the normal force. Wheel slip, and therefore top speed and braking, differ between training and scoring.
- **Fix:** train at 100. If the solver struggles at 5 ms, randomise over [10, 100].
- **Check it with:** a ≤150-iteration GPU run, then the scorecard.
- **Sources:**
  - MuJoCo computation docs, https://mujoco.readthedocs.io/en/stable/computation/index.html
  - mjlab Go1 uses impratio 10 (fine for feet, not tuned for wheels), https://github.com/mujocolab/mjlab/blob/main/src/mjlab/tasks/velocity/config/go1/env_cfgs.py

### 1.2 Concurrent velocity estimator in the actor (Ji et al. / DreamWaQ / HIM)

- **Recipe:** a small MLP reads the existing 360-value history and predicts base linear velocity, plus optionally contact probabilities and a latent. Train it with MSE against the critic's true velocity, at the same time as PPO, and concatenate its output to the actor input.
- **Reported results:**
  - Mini Cheetah: 3.75 m/s, and 3.54 m/s on friction 0.22 (https://arxiv.org/abs/2202.05481).
  - Hound reused the same estimator to reach 6.5 m/s (https://arxiv.org/html/2312.17507v1).
  - DreamWaQ push survival: 95% against 20.5% without an estimator (https://arxiv.org/html/2301.10602).
  - HIM reaches the same performance with about 1/6 of the samples (https://arxiv.org/html/2312.11460, code https://github.com/OpenRobotLab/HIMLoco).
- **Why for us:** a blind actor with only 0.1 s of history can't tell slip from speed. That hurts holding a speed, braking, and pushes.
- **Fit:** the observation is unchanged, and the estimator runs inside the network (about 50k MACs). It is an architecture change: commit it with the checkpoint, and update `rl_cfg.py`/runner, `scripts/sim2sim_mujoco_dhav1w.py` and `_build_torch_policy`. The README requires the runner files to rebuild the network.
- **Note:** this repo used to carry a HIM estimator (see the old `phase1_env_cfg.py` docstring in `git show 7ebf09f`), so part of the plumbing may still exist.
- **Start with:** an explicit velocity head only (smallest change); add the contrastive HIM term later if pushes still lag.

### 1.3 Larger rollouts: 24 steps × 1024 envs is a small batch

- **Problem:** we collect 24 × 1024 ≈ 25k samples per iteration. robot_lab/legged_gym use 24 × 4096 ≈ 98k; HIM uses 100 × 4096. Rudin et al. report that too few steps per env hurts (https://arxiv.org/abs/2109.11978; *unverified* exact table).
- **Change:** set `num_steps_per_env` to 48 (about 49k samples), with 4 minibatches.
- **Cost:** iterations take about twice as long, but each holds twice the data. Compare at equal wall-clock time, not equal iteration count.

### 1.4 Symmetry augmentation, for lateral and yaw

- **What it is:** rsl_rl's `symmetry_cfg` (`use_data_augmentation=True`) mirrors every sample left↔right.
- **Results:** Mittal et al. found augmentation better than a mirror loss; ANYmal return went from 16.3 to 18.4 and variance from 2.26 to 0.42 (https://arxiv.org/html/2403.04359). Code: https://github.com/leggedrobotics/rsl_rl/blob/main/rsl_rl/algorithms/ppo.py
- **Why for us:** the robot has never learned lateral tracking, and left/right asymmetry wastes samples.
- **Fit:** MLP-only, which is ours. It needs a mirror function for the term-major 6-frame observation and the 16 actions: swap FL↔FR and RL↔RR, negate hip roll, vy and wz, and flip the matching IMU axes. Check that the installed rsl-rl 5.4 exposes it before relying on it.

### 1.5 A "dash" lane: rest → maximum speed, and hold

- **Recipe (Hound):** 75% of episodes start at a standstill with the command ramped up; command jumps are capped at 2 m/s (https://arxiv.org/html/2312.17507v1).
- **Why for us:** the timed run is exactly rest → top speed → hold for 100 m. We now ramp through the reward reference.
- **Change:** a small lane (about 10%) whose first command is the current cap from rest, held for the whole episode. The scored task is then trained as is.
- **Fit:** command sampling only.

## 2. Reward shaping, from open wheeled code

| Trick | Values | Source | Use for us |
|---|---|---|---|
| Wide-kernel tracking term alongside the narrow one | `exp(-e²/(10σ)) − 1`, σ 0.25, w 1.0 | WLG `legged_robot.py` / `legged_robot_config.py` | Gradient during 0→top speed; we have `track_lin_vel_x_lin`, similar |
| Speed bonus at the top end | `exp(-2‖v−v*‖²) + v*·v` | ETH Lee et al. 2024, https://arxiv.org/html/2405.01792 | Keeps paying near the ceiling; cap at the command to avoid overspeed |
| Potential-based tracking | `(r_track(t) − r_track(t−1))/dt`, w 1.0 lin / 0.2 ang | tron1 `wheelfoot_flat.py` | Rewards steady error reduction, which suits our ramps |
| Second-order action smoothness | `Σ(a_t − 2a_{t−1} + a_{t−2})²`, w −0.01 to −0.03 | WLG, tron1 | We have `smoothness`; check its weight is in this range |
| Wheel joint-acc penalty 100× weaker than legs | legs −2.5e-7, wheels −2.5e-9 | robot_lab Go2W | Don't hold back wheel acceleration |
| `joint_mirror` over diagonal pairs | −0.05 | robot_lab | Stops splayed, drifting poses at speed |
| Scale posture terms by uprightness | `× clamp(−g_z, 0, 0.7)/0.7` | robot_lab | Don't punish a falling robot twice |
| Wheel speed penalty while airborne | −0.01 | robot_lab (Tita) | Cheap anti-spin on landings |

Links: robot_lab Go2W https://github.com/fan-ziqi/robot_lab/blob/main/source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/unitree_go2w/rough_env_cfg.py · WLG https://github.com/clearlab-sustech/Wheel-Legged-Gym · tron1 https://github.com/limxdynamics/tron1-rl-isaacgym

## 3. Smoothness without a deployment filter

- **Lipschitz-constrained policy (LCP):** add λ·E‖∇ₛ log π‖² to the PPO loss with λ = 0.002 (0.001 was jittery, 0.01 hurt return).
  - Jitter: 3.21 with LCP, 5.74 with smoothness rewards, 7.86 with a low-pass filter.
  - Return: 26.0, against 28.9 with no smoothing.
  - About 10 lines in the PPO update; inference is unchanged.
  - https://arxiv.org/html/2410.11825, code https://github.com/zixuan417/smooth-humanoid-locomotion
- **Don't add a low-pass filter at deployment:** it was worst on both jitter and return, and the hidden evaluator wouldn't apply it anyway.

## 4. Simulator and environment

1. **Keep wheel collision as the evaluator's cylinder.** A sphere halves contact rows and can rock less on heightfields. But the evaluator XML uses a cylinder, which makes 2 rim contacts on flat ground (`mjc_PlaneCylinder`), so changing it in training creates a new sim-to-real gap. Not recommended.
2. **mujoco-warp limits:** it supports elliptic cones, condim 6 and implicitfast. It does not support noslip or PGS (https://github.com/google-deepmind/mujoco_warp). Heightfields give at most 4 contacts per collider; lower resolution if wheels lose contacts on rough tiles (https://mujoco.readthedocs.io/en/latest/mjwarp/index.html).
3. **Timestep check:** we train at 5 ms implicitfast and score at 0.5 ms RK4. The scorecard is already the sim-to-sim gate. As a cheap robustness step, randomise the training timestep in 2–5 ms if mjlab allows per-run changes (*unverified* for per-env).
4. **Grass rolling resistance in MuJoCo units:** μ_roll ≈ C_rr × R = C_rr × 0.086 m. Turf C_rr for small hard wheels is about 0.04–0.25 (ATV on short grass 0.045, hard grass plot ≥0.1), giving μ_roll ≈ 0.003–0.02, ideally sampled log-uniform.
   - Our grass end, 0.008–0.015, sits inside that range.
   - *Unverified:* no source measured small robot wheels on turf. A tow or wheel-current test on the real field would settle it.
   - Sources: https://www.researchgate.net/publication/342113424 , https://www.researchgate.net/publication/288218298
5. **GPU memory:**
   - Drop collision pairs that can't matter (leg–leg, leg–payload) with contype/conaffinity.
   - Keep the payload at condim 1–3.
   - Size `njmax`/`nconmax` from a measured run (`mjwarp-testspeed --measure_alloc`) rather than defaults.
   - Lower `ccd_iterations` if it isn't needed.
   - https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_mjwarp.html
6. **Contact sensor history:** set `history_length = 4` (= decimation) on the wheel contact sensor, so touch-downs between physics substeps aren't missed by gait and landing terms (mjlab FAQ, https://mujocolab.github.io/mjlab/main/source/faq.html).
7. **NaN debugging:** use mjlab's `--enable-nan-guard True`, which dumps the failing states to `/tmp/mjlab/nan_dumps`, viewable with `viz-nan`. It's better than masking (https://mujocolab.github.io/mjlab/main/source/debugging/nan_guard.html). Keep the payload weld's solref time constant ≥ 2 × dt (≥ 0.01 s).
8. **Terrain mix for the final:** the run is on a football field. Several sources keep 20–40% flat or grass. We have flat 0.25 + grass 0.06 + patchwork 0.06, which is fine. The legged_gym rule of sending envs that clear the top level back to a random level prevents forgetting (https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py).

## 5. Domain randomisation worth adding or checking

| Parameter | Typical range | Source |
|---|---|---|
| Motor strength, Kp, Kd | ×0.8–1.2 | HIM, tron1 |
| Action/observation delay | 0–20 ms | tron1, blind stair work (20 ms cut real joint speeds 10×) |
| Wheel radius | ±2–3 mm (*no source*; on grass radius error becomes speed error) | inferred |
| Default joint offsets | ±0.05 rad | WLG |
| Observation noise | ang vel ±0.2, gravity ±0.05, qpos ±0.01, qvel ±1.5 | legged_gym; ours matches except qvel ±0.5 |
| Friction | 0.2–1.6 (avoid very high: wheels learn to grip edges, which fails on hardware) | tron1, https://arxiv.org/html/2402.06143 |

Our current payload (8–12 kg, COM shift to the spec) and 250 N pushes already exceed the published wheeled ranges.

## 6. Considered and not recommended

- **GRU/TCN policies:** rsl_rl symmetry doesn't support recurrent policies, and they cost more on the Pi. Use a longer MLP history (allowed by the README) or the estimator instead.
- **Commands sampled near the current speed** (https://arxiv.org/html/2609.13289): this removes sudden steps. We need to handle them, since the driver can send steps, and the reward reference already teaches a gradual response.
- **Grid-adaptive (vx, wz) curriculum** (Margolis, https://arxiv.org/html/2205.02824): our 1-D cap curriculum covers forward speed already. A 2-D (vx, wz) grid could help yaw at speed later.
- **Low-pass filter at deployment:** the hidden evaluator won't run it.
- **Teacher–student distillation:** the asymmetric critic plus an estimator gets the benefit more cheaply.

## 7. Suggested order

1. impratio 100 (one line), steps per env 48, dash lane, and drop the skating rewards. These are small config changes; run the next training with them.
2. Symmetry augmentation, if rsl-rl 5.4 exposes it, plus `joint_mirror` and the weaker wheel joint-acc penalty.
3. Explicit velocity estimator: an architecture change, needs evaluator/runner updates and its own run.
4. LCP, if the policy is still jittery at speed.
5. DR additions (motor strength, Kp/Kd, wheel radius) before hardware.
