<!-- Code audit and proposed experiments for stable DHAV-1W rolling, skating and speed transitions. -->
# DHAV-1W policy review and proposed changes

Reviewed 4 November 2026, against the **current working tree**, including its pre-existing uncommitted changes. Training source and checkpoint weights were left unchanged. This document contains recommendations, not a claim that a better policy has been trained.

Subsequent implementation: see [stability_changes.md](stability_changes.md) for the fixes now applied, validation and staged training commands. This audit records the code and measurements from before those changes.

The useful next step is to correct contact physics and curriculum measurements, recover accurate rolling, then introduce skating and terrain difficulty in controlled stages. For sudden speed commands, use an acceleration/jerk reference and train the policy to track that reference. A speed ramp improves transients; it cannot repair an inaccurate steady-state policy by itself.

Navigation: [evidence](#1-what-the-saved-models-actually-do) · [physics and curriculum](#2-correctness-issues-to-fix-before-another-long-run) · [skating](#3-teaching-skating-with-this-robot) · [terrain and disturbances](#4-rough-patches-drops-and-disturbances) · [policy and PPO](#5-policy-observations-and-training) · [speed stabilization](#6-speed-stabilization-and-gradual-acceleration) · [experiments](#7-proposed-training-order-and-acceptance-tests) · [file ownership](#8-where-to-make-the-changes) · [references](#9-primary-references).

## 1. What the saved models actually do

### Review and validation scope

- Inventoried and syntax-parsed all **52 Python files / 17,249 lines** under `scripts/` and `xterra_loco/`. Traced the registered task through its inherited configuration, active observations/actions, 46 active rewards, commands, curricula, randomization, model, runner, deployment and evaluators. Auxiliary visualization, analytics, legacy rewards and packaging were checked for their role and relevant inconsistencies. Meshes and the URDF were treated as assets; training loads the MJCF.
- Built the current training robot entity and the standalone evaluator MJCF on the CPU and compared compiled contact settings.
- Read the existing scorecard and TensorBoard records for the completed `2026-11-04_03-27-30_hs_stroke_20261104_032725` run.
- Ran **12 deterministic CPU MuJoCo rollouts**, each 13 seconds: two checkpoints × two loads × three command profiles. Used the existing evaluator, its DC motor law, each checkpoint's deployment descriptor, the unmodified evaluator contact model, 0.0005 s physics and 0.02 s policy period. No observation noise or external pushes were added.
- Reproduced the curriculum's failure to lower its cap when every episode fails and there are no successful at-cap samples, using a small synthetic environment.
- No GPU training was run. CUDA was unavailable in this session. These tests do not establish rough-terrain reliability, seed robustness, hardware performance, or successful skating.

The checkpoints examined were `submission/final.pt` (iteration 5099, saved cap 3.2 m/s) and the completed stroke run's `model_5999.pt` (saved cap 3.0 m/s). The newer 13:xx folders contained only iteration-zero checkpoints, so they were not treated as newly trained alternatives. If the failure we see is on another checkpoint or scenario, its trace still needs comparison.

### Measured speed changes

The step profile is 0 → 3 m/s at 1 s, then 3 → 0 at 9 s. Cruise statistics cover 6–9 s. “Settled” means within ±0.15 m/s continuously for one second. Acceleration values differentiate a five-sample moving average of body forward speed; they are 100 ms smoothed simulation measurements, not an IMU measurement or hard safety limit.

| Checkpoint | Load | Mean cruise speed | Cruise standard deviation | Peak braking magnitude | Reverse excursion after stop |
|---|---:|---:|---:|---:|---:|
| Submission | 0 kg | 2.969 m/s | 0.00094 m/s | 6.49 m/s² | −0.054 m/s |
| Submission | 10 kg | 2.946 m/s | 0.00212 m/s | 6.15 m/s² | −0.075 m/s |
| Stroke 5999 | 0 kg | 2.670 m/s | 0.00052 m/s | 9.80 m/s² | −0.091 m/s |
| Stroke 5999 | 10 kg | 2.616 m/s | 0.00272 m/s | 7.60 m/s² | −0.223 m/s |

The new checkpoint is **steady at the wrong velocity** in these tests. Its failure to settle within the target band is not continuous cruising oscillation. The submitted checkpoint settles within the band after about 1.46 s unloaded / 1.74 s loaded. The newer checkpoint never reaches that band during the eight-second command hold.

For a 4.5 m/s step, the submission averages 2.943 m/s unloaded and 3.049 m/s loaded. Stroke 5999 averages 2.383 m/s unloaded and only 0.765 m/s loaded. Asking for more speed can therefore produce **less** speed. The loaded submission has a 0.130 m/s cruise standard deviation and about 18.4° peak tilt on this high-command test; that is substantially less stable than its 3 m/s result.

None of these 12 rollouts crossed the 70° tilt threshold. This does not reproduce a fall on a simple 3 m/s flat step, nor does it rule out the balance failures we observe on terrain, other command transitions, randomized loads, or stochastic training actions.

### What gradual commands change

As a diagnostic, I replaced the step with a **1.2 m/s² upward command ramp** and a **1.5 m/s² downward ramp**. This was external command shaping; it did not change or retrain the networks.

| Checkpoint | Load | Largest smoothed acceleration magnitude, step | With ramp | Mean cruise speed with ramp |
|---|---:|---:|---:|---:|
| Submission | 0 kg | 6.49 m/s² | 1.80 m/s² | 2.972 m/s |
| Submission | 10 kg | 6.15 m/s² | 1.77 m/s² | 2.946 m/s |
| Stroke 5999 | 0 kg | 9.80 m/s² | 1.63 m/s² | 2.680 m/s |
| Stroke 5999 | 10 kg | 7.60 m/s² | 1.60 m/s² | 2.598 m/s |

The ramp helps abrupt braking and acceleration considerably. It leaves the newer policy's steady error intact. These ramp tests also have corners where commanded acceleration changes instantly; the recommended jerk-limited reference would smooth those corners.

![Speed and pitch traces](analysis/policy_review_20261104/velocity_transitions.png)

Raw outputs and the reproducible diagnostic script are in [analysis/policy_review_20261104](analysis/policy_review_20261104). The JSON/CSV records contain every result; the NPZ files contain time series.

### Existing training evidence

The existing scorecard reports essentially **0% wheel-lift time** in the top-speed window for stroke 5999. The saved flat tests therefore provide no evidence of a useful skating gait. This is separate from occasional wheel lifting elsewhere during training.

In TensorBoard, iteration means over 5500–5999 for the completed stroke run were approximately: `skate_push` +0.0053, `skate_support_switch` +0.0071, `skate_swing` −0.0181, speed cap 2.933 m/s and reported survival 0.874. These are the logger's reward/termination statistics, not universal gait frequencies or independent episode-success probabilities. They show weak useful skating reward and a curriculum that is not advancing past the wheel-dominated regime. More iterations with this same objective do not have demonstrated benefit: the completed run traded forward tracking for much better yaw tracking in the existing scorecard, while lateral tracking remained close to zero.

## 2. Correctness issues to fix before another long run

### P1 — training contact physics differs from evaluation

Owner: [dhav1w_constants.py:143](xterra_loco/mjlab/assets/dhav1w/dhav1w_constants.py:143), [dhav1w.xml:129](xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml:129), and [surface_spectrum](xterra_loco/mjlab/tasks/velocity/mdp/domain_randomization.py:296).

Compiled values, before reset randomization:

| Property | Training entity | Evaluator XML |
|---|---|---|
| Wheel `condim` | 3 | 6 |
| Wheel friction | 0.6, 0.02, 0.01 | 0.8, 0.02, 0.01 |
| Wheel `solimp` width | 0.023 m | 0.001 m |
| Trunk contact dimension | 1 | 3 |
| Physics timestep | 0.005 s | 0.0005 s |
| Integrator | implicitfast | RK4 |
| `impratio` | 10 | 100 |

The reset event changes friction coefficients, wheel drag and `solref`; it does **not** change `condim` or `solimp`. Consequently the advertised nominal-surface lane is not an exact match to evaluator contact. Torsional and rolling friction require additional contact dimensions. On ordinary lower-priority terrain, wheel `condim=3` excludes them. The priority-2 patchwork plates explicitly use `condim=6`, so the training world itself mixes these contact models. See the [MuJoCo contact dimension reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-condim).

**Proposed change:** treat the supplied evaluator/hardware model as the canonical baseline. Match wheel contact dimension, full friction vector and impedance in training first. Benchmark the resulting constraint and memory cost with a small fleet before choosing the large fleet size. Keep a fast-training/fine-evaluation timestep distinction only after paired rollouts show comparable behavior. Do not alter motor torque or speed limits to obtain a better score.

This matters for skating because rolling resistance and support transitions are the very dynamics being exploited. It can also explain why a gait looks productive under training rewards and fails to transfer; the existing experiments do not isolate its contribution yet.

### P1 — the adaptive speed cap can fail to decrease during collapse

Owner: [curriculums.py:156](xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py:156).

The whole update is gated by both a completed fleet's worth of episodes **and** `_xt_speed_atcap_n > 0`. That count is collected only from successful timeouts. If the at-cap robots all fail, the survival-based demotion also cannot run.

Reproduction: four completed episodes, all terminated, starting cap 3.0 m/s → resulting cap **3.0 m/s**, with four ended episodes still waiting. The advertised “lower the cap if the fleet falls” behavior is absent in this case.

**Proposed change:** compute survival after the required episode window regardless of tracking exposure. Demote and clear counters when survival is poor. Require adequate at-cap exposure only for **promotion**. Missing exposure should hold promotion, never prevent demotion. Add minimum exposure counts and more than one passing window before increasing difficulty.

### P1 — endpoint tracking does not certify stable speed

Owner: [curriculums.py:93](xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py:93), [commands.py:376](xterra_loco/mjlab/tasks/velocity/mdp/commands.py:376).

The gate reads forward velocity **only at episode end**, only for surviving at-cap lanes. `speed / command` is clipped to [0, 1], so overspeed counts as perfect, while oscillation and poor behavior earlier in the hold are invisible. Existing accumulated band errors are not used by this active speed curriculum.

**Proposed change:** accumulate settled per-step absolute/squared errors, overshoot, velocity variance and exposure duration. Use a continuous plateau window, such as the last 1–2 seconds after a feasible transition. Score failures as well as successful survivors. Promote on accurate tracking and survival separately; use direct-yaw and low-speed validation to prevent forgetting. Keep the adaptive forward cap, but do not treat it as a performance measurement by itself.

### P2 — terrain progress is scored against the final command

Owner: [terrain_levels_survival](xterra_loco/mjlab/tasks/velocity/mdp/curriculums.py:48).

The required distance is `min_progress * final_command_speed * episode_length`, although commands change every 3–6 seconds and include stops/reversals. Net displacement also cancels deliberate backtracking. A final stop can discard useful earlier traversal; a final high-speed command can fail an otherwise successful episode.

**Proposed change:** score actual traversed challenge segments and accumulated commanded travel over the episode. Record whether the robot actually encountered roughness/edges and successfully left them. For a drop lane, require a lip crossing and successful landing; surviving on the pedestal is not a landing test. Keep separate terrain-specific success statistics and avoid promoting based only on movement through an easy spawn square.

### P2 — some reward settings oppose the desired behavior

Owners: [_tune_rewards](xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase1_highspeed_env_cfg.py:311), [rewards.py](xterra_loco/mjlab/tasks/velocity/mdp/rewards.py).

- `directional_progress.max_command_ratio=1.2` still pays extra for up to 20% overspeed. Make it **1.0** when precise velocity tracking is the goal. Use a separate maximum-speed experiment when studying the true ceiling.
- The 1 s averaged-velocity reward can lag behind a newly reached target and favor a temporary overshoot. If smoothing is retained, filter the reference and actual velocity consistently, preserve instantaneous precision, and measure oscillation separately.
- `accel_toward_command` pays for acceleration in the error direction up to 4 m/s² but has no acceleration upper-limit penalty or jerk objective. It is explicitly a hard-acceleration objective, not a smooth-transition objective. Section 6 replaces it.
- `wheel_rolling` compares **mean wheel rim speed to body speed**, which ignores leg axle motion and can hide opposed per-wheel slips. Fade this rolling-only prior out during skating, and use contact-gated, per-wheel contact-point slip for consistency across modes.
- `com_over_wheels` uses velocity look-ahead and is disabled below three contacts. It therefore does not evaluate the intended two-contact diagonal skate phase. A strong static polygon constraint on two contacts would also suppress legitimate dynamic motion. Add dynamic stability measurements; do not simply lower `min_contacts` to two and increase its weight.
- All 46 terms are capped, but each can still contribute up to an absolute **8 reward units per 20 ms step** with the current cap rule, compared with −4 for the configured fall penalty. This prevents unbounded values, not dominance of a single bad term. Use meaningful physical limits, per-term percentiles and contribution budgets.

Some source comments describe a vanishing “reward gradient.” PPO does not differentiate through the simulator or reward function here. The practical concern is that reward values become indistinguishable across sampled actions, giving little useful policy-gradient signal. Reward design should be assessed through rollouts and advantage/reward statistics.

## 3. Teaching skating with this robot

### What is physically plausible

The nominal free-spin wheel speed is 40 rad/s; with radius 0.086 m its rim speed is **3.44 m/s**. That is a baseline for pure rolling with stationary legs, not a guaranteed loaded ground speed or an absolute body-speed ceiling. Available torque drops with wheel speed and must pay wheel losses, rolling resistance and terrain loads.

For a grounded wheel on level ground with its axis aligned normally:

`body_forward_speed ≈ wheel_rim_speed − axle_velocity_relative_to_body`

A backwards stance sweep makes axle velocity relative to the body negative, allowing body speed to exceed rim speed. The leg must then recover forward unloaded, and the other contacts must remain physically consistent. Sustained speed gains require net useful work over repeated strokes; one fast instantaneous body sample is insufficient.

This robot has hip roll and thigh/knee pitch but no independent foot yaw. Human-style lateral push-off does not automatically translate to this geometry. Passive-wheel skating research often changes wheel orientation to convert lateral pushes into forward propulsion; its gait should not be copied unchanged. The [quadruped roller-skating project](https://brennenhill.com/projects/rl-skating/) explicitly uses a fixed X wheel configuration for that reason. For DHAV-1W, fore-aft stance sweeps and unloaded recovery are the better initial hypothesis. Diagonal support is one candidate; bounding/galloping or other patterns might work better at higher speeds.

### Why the current skating recipe is difficult to learn

1. All skating terms share a measured-speed gate which is zero below approximately **2.41 m/s** and full only near **2.75 m/s**. A struggling loaded policy can receive a high-speed command while getting no skating shaping at all. Stroke 5999's loaded 4.5 m/s test averages well below that gate.
2. Above-wheel commands are offered from the start on selected columns, while difficult surfaces, payloads and other commands are also present. The policy must discover acceleration, balance and a contact sequence simultaneously.
3. Only 2% of spawns are on perfectly flat terrain. The skating lane also uses grass, rough patches and patchwork, which are not uniformly easy, high-grip skating laboratories.
4. Positive swing/switch scores are one-step events multiplied by `dt`, while `skate_push` is continuous. Their weights cannot be compared directly. Wheel contact-cycle penalties explicitly divide by `dt`, making their units different again.
5. Fading leg regularization depends on command magnitude alone. A large command relaxes motion penalties even when the body is slow, slipping or recovering. Conversely, command drops can abruptly reapply penalties while a recovery stroke is unfinished.
6. The gate allows skating rewards on terrain where recovery/landing should have priority, and the mean-rim rolling reward is not geometrically consistent with a stance sweep.

### Proposed skating experiment

Begin from the best **accurate rolling** checkpoint after physics alignment. Keep a rolling validation population throughout.

- Reserve roughly 20–30% of the training population for smooth, nominal-grip ground during gait discovery. This is a proposed allocation to test, not an established optimum. Keep this lane independent from rough-terrain progress.
- Start just above that policy's **measured loaded pure-rolling limit**, using increments of about 0.1–0.2 m/s. Commanding 4.5–5 immediately can place the entire useful behavior outside the policy's reachable experience.
- Introduce swing clearance/air-time shaping first with modest rewards, then stance propulsion and slip consistency. Expand the measured-speed gate gradually so modest useful strokes can be discovered. Require actual forward progress before paying large gait bonuses.
- Express touchdown and support-switch bonuses as **bounded reward per event**; set a target total contribution per second using measured gait frequency. Normalize wheel-wise terms by the number of relevant contacts. Avoid multiplying event rewards by 50 without retuning: that can make hopping more valuable than travel.
- Use contact hysteresis and minimum stance/swing durations, measured wheel clearance, actual useful stance sweep, a recovery event and bounded landing force. “Any airborne wheel” or visual leg movement is insufficient.
- Make diagonal synchronization a weak prior. Compare it against a free-gait ablation. Preserve recovery freedom on ledges and drops.
- Fade rolling-specific posture/air-dwell penalties with a smooth behavior gate and persistence through a stroke. Retain joint limits, collision, energy and body stability costs throughout.
- Stop gait reward tuning if the robot does not beat its rolling baseline on held-out nominal ground. More complicated motion with worse speed or energy is not success.

Record body speed, rim speed, stance axle motion, contact slip in each wheel's actual rolling/lateral directions, grounded duty, swing duration, gait frequency, joint range/speed, power and landing loads. Above-wheel speed should persist on flat ground over many cycles without joint/wheel overspeed, skidding, downhill assistance or reset artifacts.

## 4. Rough patches, drops and disturbances

### Terrain

The current terrain implementation already covers rough patches, mixed outdoor ground, grass, surface transitions, potholes, ledges, slopes, obstacles, jump ramps and drops. The drop generator's nominal range is 0.1–0.5 m; the active difficulty floor of 0.15 makes the first row's drop **0.16 m**. Adding terrain categories is lower priority than measuring encounter success and controlling difficulty.

Proposed progression: accurate flat rolling → small rough patches/2–5 cm edges → 5–10 cm obstacles and small drops → combined surfaces, loads and disturbances → optional larger drops and high-speed mixed terrain. Keep a fixed easy population so difficulty growth cannot erase the baseline.

Maintain separate axes for speed, roughness/edge height, payload shift, grip and push magnitude. Increase one after its own test passes. The current policy sees a 0.15 minimum terrain difficulty, 8–12 kg loads, broad pose commands, random surface conditions and above-cap skating commands early; this is a demanding discovery problem even before speed increases.

The actor is blind. It can learn to absorb an unexpected small step-down, but cannot identify an unseen cliff before contact from identical proprioceptive histories. Treat cliffs as **landing/recovery** tasks within a specified height/speed envelope. Guaranteed edge avoidance needs an observable warning or external command planning. Blind robustness through proprioceptive history is supported by the [ETH blind locomotion work](https://leggedrobotics.github.io/rl-blindloco/); it does not imply advance knowledge of arbitrary unseen drops.

Other changes worth testing:

- Use local terrain normals for slope posture rewards where valid, with slope limits and discontinuity rejection. The current `flat_orientation` function has `sensor_names=()`, so despite its name it falls back to a gravity-referenced target. Avoid fitting one plane across a cliff edge.
- Relax height/vertical-velocity objectives appropriately in flight and landing. Do not pay permanent crouching or hopping as substitutes for traversal. The current `base_height_scan` and `foot_height_scan` ray origins are not elevated like the critic's terrain patch; test them against rising obstacles and ray misses before using their readings as precise targets.
- Use geometric held-out seeds/layouts rather than only the fixed terrain seed 42. A policy can otherwise improve on a finite terrain layout without general terrain competence.
- Monitor thigh/shank/trunk-corner contacts. Current trunk termination selects only `trunk_collision`; it does not cover all four named under-trunk corner boxes. Self-collision cost is not a terrain-contact rule. Decide which non-wheel contacts are allowed and score the same rule in training and evaluation.

### Impulsive disturbances

The active `push_robot` event is **an instantaneous world-frame velocity offset**, not a finite-duration force. A ±1.1 m/s y kick is not the same experiment as a 250 N force for 0.1 s. At nominal bare mass 22.914 kg the latter has a free-space velocity-change scale of about 1.09 m/s; with an extra 10 kg it is about 0.76 m/s, before contact reactions. The current kick is mass-independent. Also, because reset yaw is random, world y is not consistently sideways relative to the robot.

Keep cheap velocity kicks as one training perturbation, but add a separate, finite-duration trunk-force event. Sample direction, location and timing; off-center forces should generate the corresponding torque. Start with smaller impulses and expand to the required envelope. Mix quiet episodes with perturbed ones and include pushes while accelerating, cruising, braking and crossing terrain. Use deterministic paired tests for comparison.

At audit time, `foot_impulse` was **not wired into the active configuration** and lacked episode-reset handling for its active state, timers and external wrench. mjlab registers reset hooks only for terms that provide them. Add the hook before reusing the event. Share ownership of `xfrc_applied` between disturbance events so one cannot erase another event's force. The installed mjlab `apply_body_impulse` is also available; inspect its reset and sampling semantics before choosing it.

### Payload and randomization

The physical payload and reset ordering are useful. Evaluation currently mounts a rigid child load, while training uses a soft weld with a randomized payload inertial offset. Benchmark both representations at matched total mass/COM/inertia, then add strap flexibility as a separate robustness condition. Plot the **resulting whole-system** COM: the payload mount itself adds height, and offset clamping means the requested COM-shift range is not automatically the achieved range.

Add realistic motor-strength, gain and latency variation gradually once nominal performance passes. Scope changes separately to position-controlled legs and velocity-controlled wheels. Preserve a nominal population and model calibration. Wheel drag and contact friction should not be treated as interchangeable effects.

### Numerical stability

The global contact NaN patch masks invalid force readings, and reward capping limits their downstream cost. Neither diagnoses invalid physics. Record an invalid-contact mask/count before sanitization, track solver warnings and contact budgets, and flag affected episodes. Investigate settings or geometry that generate recurrent failures before rewarding recovery from them.

Make the monkey patch idempotent if retained: a module reload currently captures the already patched method, risking recursive calls. Test all root qpos/quaternions and the payload state for finiteness as well as joint/root velocities. Do not assume every `bad_root_state` event is policy-independent; unsafe policy actions can drive a solver failure too.

## 5. Policy, observations and training

### Active architecture

The current network is **stock PPO with an MLP actor and critic**. There is no active HIM estimator or H-infinity adversary. Several phase1/high-speed comments still describe removed machinery.

The actor sees six frames of 60 values, in term-major oldest-first history: twist command, angular velocity, gravity, joint position, joint velocity, previous action and pose command. Six samples at 50 Hz span 0.10 s between oldest and newest. The critic has privileged velocity and terrain information. This is a valid blind actor, but it has no explicit estimate of body speed, slip or load state.

### Recommended architecture experiment

Keep the present MLP as the baseline while correcting objectives. Then compare either a longer history with a small temporal encoder, or a small GRU, against a history encoder trained with an auxiliary velocity/contact estimator. Use true simulator velocity/contact/terrain only as critic inputs or training supervision; feed the actor deployable estimates. A candidate history window is 0.3–0.5 s, to be tested against inference latency and performance.

Velocity estimation is a hypothesis for improving recovery under slip and load, not an established cause of every failure. Encoders and IMU angular signals alone cannot always distinguish different translational velocities; good estimation also depends on contacts and dynamics. Do not feed MuJoCo `imu_lin_vel` directly into the blind deployed actor as if it were an ordinary measured IMU channel.

Changing history or features changes checkpoint dimensions and export semantics. The current warm-start path requires identical actor **and critic** widths. An architecture experiment needs deliberate weight transfer/distillation and synchronized deployment/evaluator support; it is not a drop-in resume.

Before widening the network, add critic-only descriptors of the **actual physical payload**, randomized friction/drag and motor state. `payload_system_privileged()` currently describes the old trunk-inertia mechanism and is not wired into the active critic; it needs updating for the separate payload body. Critics that cannot distinguish randomized physical conditions can have unnecessarily noisy value targets.

### PPO and actions

- Keep the DC motor torque-speed envelope and deployment action ordering. These are valuable constraints.
- At 24 rollout steps, one collection segment is 0.48 s. PPO still bootstraps across segments; it is incorrect to say it cannot learn longer behavior. Compare 24 against 48 steps only after objectives are fixed, holding total sample/update budget in view.
- The current completed checkpoint's maximum raw action standard deviation is about 1.5. On a wheel with action scale 5 this corresponds to roughly 7.5 rad/s target noise, or 0.65 m/s rim-speed scale before clipping and dynamics. Training exploration can therefore be much less stable than deterministic evaluation.
- Log wheel and leg exploration separately. Test a smaller wheel-specific standard deviation and a lower entropy coefficient during fine-tuning, e.g. 0.003 versus the present 0.01. Keep a discovery population for the new gait. Do not suppress all exploration before a gait exists.
- The `std_range` cap constrains effective noise, but hard-clamping a linear std parameter outside its allowed range can leave a stored parameter with zero clamp gradient. Use a bounded parameterization or explicitly project stored std parameters after updates if this failure appears. It is not the demonstrated issue in the examined checkpoint, whose std is below the cap.
- Scale/range actions by actuator meaning and monitor time spent at wheel target saturation. `action_saturation_l2_term` exists but is inactive. A sustained raw mean beyond ±9 already maps beyond the current ±45 rad/s wheel target bound at scale 5. Penalizing raw excess or using a correctly handled bounded distribution can reduce this wasted action range.
- Critic normalization is a reasonable isolated experiment because force, terrain and velocity scales differ. Actor normalization requires export of identical running statistics; the current custom evaluator reconstructs only the actor MLP. Do not simply flip actor normalization on.

## 6. Speed stabilization and gradual acceleration

This section follows the general skating/robustness review because smooth speed transitions need to be evaluated on a sound rolling baseline.

### A. Distinguish the requested speed from a feasible reference

Keep `v_goal` as the driver's requested speed. Maintain a reference state `(v_ref, a_ref)` which moves toward it with bounded acceleration and jerk. Train reward tracking against `v_ref`, and expose the reference used for control to the actor. Record `v_goal` separately for reach-time and end-to-end reporting.

A simple acceleration-limited baseline is:

```python
# Proposed reference update, not applied to the current task.
# For reversals, brake to zero first, then accelerate in the new direction.
delta = v_goal - v_ref
limit = accel_limit if increasing_speed_magnitude else brake_limit
v_ref += clip(delta, -limit * dt, limit * dt)
```

For an S-curve, limit the change of acceleration as well:

`|a_ref| ≤ acceleration/braking limit`, `|a_ref[t+1] − a_ref[t]| ≤ jerk_limit × dt`.

Use a stateful trajectory generator which starts ramping acceleration down **before** the target and handles a changing target, stop and reversal. Merely clipping acceleration and snapping `v_ref` to the target when it crosses can violate the jerk limit at the snap. Preserve reference state across ordinary command resamples; reset it only with the environment/controller state.

Initial experiment values for level nominal ground are 1.0–1.5 m/s² acceleration, 1.5–2.0 m/s² braking and 3–6 m/s³ jerk. They are tuning starting points, not hardware-certified limits. The CPU ramp comparison used 1.2/1.5 and did not include a jerk bound.

For combined motion, constrain the vector of planar acceleration and account for turning demand (`|v_x * yaw_rate|` is a useful lateral-acceleration approximation). A command-box corner with large forward, lateral and yaw values is not automatically feasible on low grip. Use a grip/balance envelope with margin; do not leak simulator friction into the actor's command unless a matching deployed estimator supplies it.

### B. Train the same controller that will be deployed

The cleanest version is a reference generator in both the training command path and deployed controller. The actor observes and tracks the feasible command stream, including randomized acceleration/braking ramps. It remains one policy. An external shaper can immediately reduce sudden requests to an existing policy, as the diagnostic shows, but that is **controller behavior**, not newly learned acceleration skill.

If the submission interface requires the raw radio command to enter the network unchanged, train a policy-internal alternative instead: give the actor sufficient temporal state and explicit raw/reference information during training, then deploy the same state update or distill it into the student. A training-only hidden reference is not a complete solution: the critic can see a target that the actor cannot reconstruct after a long hold or disturbance. Any additional observation/reference state changes the deployment contract and needs matched inference code.

**Integration trap:** `directional_progress` and averaged-velocity helpers detect a new command leg by exact tensor-value changes; `off_direction_penalty` shares the progress term's direction state. A ramp changes values every step, so a naive smoothed command makes these histories reset continuously. `directional_progress` then drops every displacement as a boundary step, and the EMA stops being an average. Use an explicit command/resample ID for leg boundaries, and update these rewards before enabling continuous references. Also update `command_age`, raw-versus-reference logging, standing masks and curriculum settling logic. Merely adding a low-pass filter in one evaluator is insufficient.

### C. Replace the hard-acceleration reward

Remove/disable the active `accel_toward_command` term for the smooth-transition experiment. Keep a dense tracking signal far from target and a precision term near target. Reference tracking, acceleration tracking and jerk costs serve different purposes:

```text
e_v = measured planar velocity − feasible reference velocity
a_meas = filtered finite difference of velocity in a consistent frame
r_track = broad_tracking(e_v) + precise_tracking(e_v)
c_accel = Huber((a_meas − a_ref) / acceleration_scale)
c_jerk = Huber((a_meas − a_meas_previous) / (dt * jerk_scale))
```

Use a fixed deadband/scale near settled speed instead of making all tracking tolerance grow with the command. Add explicit settled-error/overshoot statistics; if necessary, use a small excess-acceleration penalty outside a physically justified envelope. Choose relative weights by their measured reward contribution and validation, not by assigning the above terms arbitrary large coefficients.

Do not penalize all body acceleration strongly during flight, terrain impact or a recovery shove. That can teach passive drifting or refuse necessary balance recovery. Gate normal cruise/transition comfort terms by support and recovery state, while retaining orientation, limits and recovery rewards. A body-frame `d(v_x)/dt` also contains effects of rotating coordinates; use world acceleration rotated into a consistent frame, or account for angular velocity, for combined turning tests.

Reward measured body behavior, not only wheel target smoothness. Conversely, keep a small actuator target-rate/second-difference cost to prevent command chatter. Rigidly clipping leg actions can remove recovery authority and should not be substituted for a properly trained reference controller.

### D. Make holding a target a first-class training case

The current 3–6 s holds can spend most of a hard transition accelerating/braking. Include a mixture such as long 8–12 s plateaus, moderate ramps, large step requests and stops/reversals. The requested step should remain abrupt while the reference moves gradually. Preserve low-speed and direct-yaw lanes; lateral and yaw commands need their own reachable envelopes and tests.

For the first tracking/acceleration experiment, keep body pose near nominal. The inherited pose range includes −0.30 m height deviation plus independent pitch/roll commands, which can conflict with aggressive speed/turn corners. Reintroduce the full pose-command distribution once velocity and transition tests pass, or constrain pose sampling by speed and terrain demands.

Steady tracking and smooth transition acceptance should include signed bias, RMSE, velocity standard deviation, overshoot/undershoot, settling time sustained for a full window, peak/RMS acceleration and jerk, pitch/roll, fall incidence and joint saturation. A fast first crossing of 90% speed is not stabilization.

## 7. Proposed training order and acceptance tests

Keep all existing checkpoints. Select candidates by a fixed evaluation suite, not by iteration number or the changing training return. The current stroke checkpoint improves yaw in the existing scorecard but regresses forward tracking, so neither “newest is best” nor “submission wins every task” is supported.

| Stage | Change | Evidence required before advancing |
|---|---|---|
| 0 | Align contacts; repair curriculum accounting; improve metrics | Compiled parameter parity; small-environment contact/NaN check; scorecard baseline |
| 1 | Accurate rolling and smooth transitions on nominal ground | Low bias/variance at reachable speeds; bounded transition demand; stop/reverse recovery under both loads |
| 2 | Introduce modest skating lane and minimal gait shaping | Sustained flat speed above measured rolling baseline, correct contact kinematics, acceptable energy and limits |
| 3 | Increase roughness, edges and small drops | Per-obstacle success at matched speed, not just episode timeout |
| 4 | Add load/COM variation, slip and finite-force pushes | Paired recovery tests and held-out random seeds; no loss of earlier skill |
| 5 | Joint fine-tuning with retained easy lanes | All metrics meet agreed margins on the same fixed suite |

Use at least three training seeds when comparing research choices. For fall probabilities, evaluate enough independent episodes to expose rare failures; a few deterministic clips establish behavior, not reliability. Suggested initial validation tolerances on nominal ground are ≤0.1 m/s mean error and ≤0.1 m/s cruise standard deviation where the requested speed is reachable, then tighten based on the baseline. For a periodic skating gait, score cycle-averaged tracking and body oscillation separately so legitimate stride ripple is not mistaken for instability.

The fixed evaluation matrix should include:

- Plateaus at 0, 0.5, 1, 2, 2.5, 3 m/s, then progressively higher targets only when reachable; compare unloaded and 10 kg loaded.
- Requests 0→1, 0→3, 1→3, 3→1, 3→0 and 2→−1, with the raw request and feasible reference both logged.
- Direct yaw at useful forward speeds, slow lateral motion, combined turning, and low-grip counterparts.
- Fresh rough-patch seeds, edge heights 2/5/10 cm, controlled step-downs, and uphill/downhill transitions. Explicitly log when the terrain feature is traversed.
- Finite-force pushes with documented impulse, duration, point and direction during cruise, acceleration and braking; quiet controls with the same initial conditions.
- Matched nominal and randomized COM loads, including a flexible-strap test if it remains part of training.
- An independent maximum-speed experiment on level ground, reporting sustained displacement/time, power, slip, joint limits and true contact motion.

Run ablations one at a time: contacts/curriculum → transition objective → gait shaping → history/estimator → broader randomization. For a changed objective/physics setup, warm-start a new named run with a fresh optimizer and an intentionally chosen starting speed cap; do not use resume as if it were an unchanged continuation. Keep observation widths identical for the existing strict warm-start path. No long run was started by this review.

## 8. Where to make the changes

The table abbreviates package paths under `xterra_loco/mjlab`, deployment paths under `xterra_loco/deploy`, and script/document paths under the repository root. The complete Python inventory with exact paths and the active reward list are in the diagnostic artifacts. Empty/re-export package initializers establish imports/registration; they are not alternative learners.

| Files | Review result / proposed ownership |
|---|---|
| `assets/dhav1w/dhav1w_constants.py`, `xmls/dhav1w.xml`, `urdf/dhav1w_rl.urdf` | Canonical contact/actuator/geometry parity first. MJCF drives training; URDF is not the active training model. Keep action joint order and hardware limits. |
| `config/dhav1w/env_cfgs.py` | Action/observation plumbing, delayed leg actuators, wheel sensor selection; update collision/contact coverage and future history features here. |
| `phase1_env_cfg.py` | Inherited rewards, pose range, critic layout and reset/events. Remove obsolete HIM/adversary explanation; constrain pose commands during initial speed discovery. |
| `phase1_highspeed_env_cfg.py` | 46-reward effective recipe, terrain/surface/load mix and command lanes. Correct progress ratio, stage skating and terrain, replace hard acceleration objective, retain a simple-ground population. |
| `rl_cfg.py` | PPO/exploration experiments and contract assertions. Keep baseline architecture until corrected-objective results exist. |
| `config/dhav1w/__init__.py` and task package initializers | Registration selects high-speed training/play builders and stock PPO runner. Update stale 0.5→1.0 m/s / HInf comments. |
| `mdp/commands.py` | Explicit request/reference/resample state; feasible command mixtures; low-speed retention; per-step tracking exposure. Probe sampling currently can draw negative x using the forward cap, exceeding the intended reverse cap: bound signed axes independently. |
| `mdp/curriculums.py` | Fix demotion-with-no-successful-at-cap bug; use settled windows and integrated traversal; checkpoint versioned statistics. |
| `mdp/rewards.py` | Tracking/reference, acceleration/jerk, mode-compatible slip and gait shaping. Repair command-boundary state detection before smoothing commands. |
| `mdp/go2_parity_rewards.py` | Directional progress/off-direction state, landing and stalled-recovery helpers. World-anchored high-water progress is useful; preserve its anti-farming behavior during refactoring. Many older helpers are inactive. |
| `mdp/observations.py` | Blind history and privileged critic labels. Update old payload descriptor before activating it; match actor changes in export/inference. |
| `mdp/domain_randomization.py` | Surface contact semantics and finite-force disturbances; reset/force ownership for `foot_impulse` if activated. |
| `mdp/payload.py` | Validate achieved system COM/inertia and flexible-versus-rigid-load experiments. Reset payload angular/linear velocity consistently with trunk/mount motion. |
| `mdp/terminations.py`, `contact_nan_guard.py` | Full-state finite detection, non-wheel contact coverage and diagnostics before sanitization. |
| `terrains/drop_terrain.py`, `outdoor_terrain.py`, `mixed_ground_terrain.py`, `surfaces.py`, terrain exports | Good breadth already. Test generated geometry/rays and held-out seed generalization; match intended friction dimensions; feature crossing/landing instrumentation. |
| `mjlab/rl/runner.py` | Preserve adaptive-cap save/load. New curriculum statistics need migration/default initialization for old checkpoints. Validate loaded caps against new bounds and reapply command ranges deliberately. Write required deployment metadata successfully before treating a run as deployable. |
| `mjlab/rl/logging.py`, `live_viz.py`, `_viz_env.py` | Monitoring/visualization. Add raw/reference speed, sustained tracking, contact failures and distinct leg/wheel std summaries. Viewer evidence is not a benchmark. |
| `deploy/mjlab_writer.py` | Export reference-generator/normalization/observation metadata with a schema version and fail-fast consumer checks. Current descriptor does not export the full contact/solver/latency model. |
| `scripts/mjlab/train.py`, `train_hs_dhav1w.sh` | Keep existing warm-start/resume distinction; make printed run paths and additional iteration semantics accurate. Keep contact history consistent with timing overrides. |
| `scripts/mjlab/play.py`, `play_hs_dhav1w.sh` | Useful visual inspection; play removes noise/delays/pushes and changes distributions, so it is not a training-condition robustness test. |
| `scripts/mjlab/eval_speed_sweep.py` | `fell_frac` counts every step with episode age <10, including timeouts and repeated reset-age samples; replace with actual per-transition failure counts. Wheel torque limit is incorrectly treated as 40 N·m in its diagnostic table; use 14. Disable all custom sampling lanes when pinning commands. |
| `scripts/eval_policy_dhav1w.py` | Add sustained settling, bias/variance and matched contact/physics tests. Wheel slip uses body speed instead of each moving axle, so it will mislabel a valid skate stroke as slip. Power is currently policy-rate `abs(tau*qdot)`; measure work at physics rate and define absolute/positive/regen conventions consistently. Fix dormant `has_posr_cmd` typo. |
| `scripts/scorecard_dhav1w.py` | Useful comparable baseline. Replace first-threshold-crossing accel/brake metrics with sustained settling; report both. Fall tilt differs from training (~64° versus 70°), contacts include non-terrain collisions through the shared probe, and CSV identity omits payload/top-command: repeated settings overwrite the same checkpoint row. Preserve the full scenario key. |
| `scripts/sim2sim_mujoco_dhav1w.py`, `_actuator.py` | Retain torque-speed law, observation layout and deployment descriptor handling. Synchronize any new reference/normalization/history contract; compare delay/timing intentionally. |
| `scripts/_scene_load.py`, `_scene_builder.py`, `_pose_frame.py` | Scene/load/pose conventions. Rigid evaluator load differs from current training soft weld. Expand controlled terrain/surface tests without conflating scene generation and policy performance. |
| `scripts/_contacts.py`, `_analytics.py`, `_replay_recorder.py`, `_rewards.py` | Track true contact-point slip and time-aligned work. ContactProbe does not restrict the other geom to terrain, so self contacts can count as support. Reward recomputation is a partial shim and cannot be assumed equivalent to all 46 live terms, especially wrapped functions, model-dependent COM/payload, terrain sensors and event history. Keep unavailable terms explicit. |
| `scripts/_chase_cam.py` | Presentation only; no evidence that camera work changes learned behavior. |
| `README.md`, `progress.md`, `submission/*.yaml`, `MODEL_CARD.md`, packaging/licenses | Current executable code overrides stale handoff claims. Record checkpoint/config/source hashes and update the model card to the actual submitted model. Pin reproducible installed dependencies; do not choose training behavior from old prose. |

## 9. Primary references

These inform the proposed experiments; none demonstrates that this particular robot will achieve 5 m/s or recover arbitrary blind cliffs.

- [MuJoCo contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters) and [contact dimensions](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-condim): contact dimensionality, friction and parameter combination explain the compiled training/evaluation mismatch.
- [Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots](https://arxiv.org/abs/2405.01792): privileged learning and adaptive walking/driving control support studying an asymmetric critic and temporal adaptation. Its robot and task are not an exact DHAV-1W skating recipe.
- [Learning Quadrupedal Locomotion over Challenging Terrain](https://leggedrobotics.github.io/rl-blindloco/): proprioceptive history and learned recovery over natural terrain support the blind robustness direction.
- [Keep Rollin’](https://arxiv.org/abs/1809.03557): whole-body planning with rolling constraints supports using actual contact kinematics and acceleration-aware stability measurements.
- [Reinforcement Learning for Quadruped Roller Skating](https://brennenhill.com/projects/rl-skating/): useful geometry comparison; fixed angled passive wheels differ from the current driven, nominally aligned DHAV-1W wheels.
