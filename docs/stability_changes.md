<!-- Explain the implemented stability fixes, deployment contract and staged training workflow. -->

> **Revision, 4 November evening — read this first.** Three things below are superseded:
>
> 1. **The actor observes the raw request again; deploy.yaml stays schema 2.** The hidden sim
>    evaluator and the robot are run by the organisers with their own `deploy.yaml` consumer, which
>    rejects any schema other than 2 (`git show 7ebf09f:scripts/sim2sim_mujoco_dhav1w.py`, line 995).
>    A schema-3 policy could fail the pre-deployment safety gate, or receive raw step commands it never
>    saw in training. The reference now drives only the **rewards and the critic**
>    (`XTerraVelocityCommand.command`); the actor reads `vel_command_b` through
>    `mdp.observations.generated_commands`. The policy sees a step and is paid for answering it with a
>    gradual ramp of its own, the behaviour the reference was meant to teach. The reference descriptor and
>    training physics go to `params/training_notes.yaml`, which no consumer reads.
> 2. **Reference limits** are now 2.5 / 1.0 / 2.0 (acceleration), 2.5 / 1.2 / 2.5 (braking) and
>    8 / 4 / 8 (jerk), forward / lateral / yaw. 0→3 m/s takes about 1.8 s instead of 3.75 s, because
>    the timed 100 m dash starts from standing. 2.5 m/s² stays under the ~3.9 m/s² at which braking tips a
>    10 kg-loaded robot. The turn limit uses the larger of the goal and the current forward speed, so
>    braking from speed while turning is bounded too. `reference_acceleration` weight is −0.25 (was −0.08).
> 3. **Skate lane** commands a fixed 3.2–3.9 m/s once the cap reaches 2.5 (it was the cap + 0.2, which
>    stalls with the cap). **Pushes** draw 50–100 % of 250 N for 0.08–0.12 s, 80 % across the body. The
>    rolling/skating presets push at up to 125 N (was 50 N).
>
> 4. **Skating removed (5 November):** see `docs/research_tricks_20261105.md`. The `skating` stage no longer
>    exists; use `rolling` or `robust`. Training now also runs at impratio 100 with 48 steps per env,
>    a 10% dash lane and mirror augmentation.
>
> The table further down ("Existing raw-command contract" vs "New bounded-reference contract") was an
> external command shaper applied to old weights; it is not how the new policy is deployed.
# Stability changes — 4 November 2026

The audit's demonstrated code defects have been corrected and its staged training approach is available through `--training_stage`. The actor remains a 360-input MLP and the critic remains 414 inputs. Existing checkpoints can strictly warm-start the changed task. No long training run was started and no submitted weights were replaced.

## Implemented behavior

### Contact and numerical consistency

- Training wheel contacts now match the canonical evaluator MJCF: `condim=6`, friction `(0.8, 0.02, 0.01)`, and `solimp` width `0.001`. Ordinary robot collisions use `condim=3`. Surface randomization can now affect rolling/torsional resistance on ordinary terrain.
- The training timestep remains 0.005 s with implicitfast; standalone evaluation retains the canonical 0.0005 s RK4 model. Training actuator delays remain randomized. These differences are recorded explicitly in the deployment descriptor and still require GPU/hardware calibration.
- Trunk-ground detection covers all named trunk collision primitives. Wheel contact sensing uses world force coordinates.
- The contact-force NaN guard is idempotent and counts invalid reads before sanitization. Root/payload qpos and qvel are checked for finiteness. Numerical guards are diagnostics; recurring invalid contact reads should be investigated through `Metrics/twist/invalid_contact_reads`.
- Physical payload COM sampling compensates for mount height and nominal robot COM. The achieved-versus-requested nominal-stance shift is logged through `Metrics/twist/payload_shift_error`, including offset clipping. Payload reset velocities include the rotating mount's velocity.

### Adaptive difficulty

- The speed cap can decrease even if there are no successful at-cap episodes. A timeout combined with a failure is counted as failure.
- Promotion uses accumulated settled forward RMSE, adequate exposure and two passing episode windows. Overspeed and oscillation contribute squared error. Old endpoint-ratio checkpoint counters migrate to the new version while retaining a bounded speed cap.
- Restored speed ranges take effect immediately. A warm-start donor's cap is used only with `--warm_start_keep_cap`; it is bounded by the selected stage.
- Terrain progress uses accumulated requested/tracked path and actual excursion, so a final stop or reversal cannot rewrite the episode's requirement. Drop promotion also requires an observed landing beyond the pedestal.
- Twenty-second episodes and 8–12 second command holds provide time for a transition and a settled plateau. The flat apron is 120 m wide to accommodate the longer episode at the speed/probe ceiling.

### Velocity references and rewards

The command path is:

```text
driver request → stateful velocity reference → actor/critic command observations
                                           → tracking and comfort rewards
```

`xterra_loco/velocity_reference.py` contains the implementation used by training, `eval_policy_dhav1w.py`, and `sim2sim_mujoco_dhav1w.py`. Each velocity component follows a cubic trajectory with a continuous commanded acceleration. Duration is chosen by checking acceleration extrema and endpoint jerk. Resampling preserves reference state; environment/controller resets clear it. An abrupt reversal can initially continue the old trajectory while acceleration reverses smoothly.

Default component limits, ordered forward / lateral / yaw:

| Quantity | Forward | Lateral | Yaw |
|---|---:|---:|---:|
| Increasing speed magnitude | 1.2 m/s² | 0.8 m/s² | 1.5 rad/s² |
| Braking | 1.5 m/s² | 1.0 m/s² | 2.0 rad/s² |
| Jerk | 4 m/s³ | 3 m/s³ | 6 rad/s³ |

Yaw goals also respect a nominal `abs(forward_goal * yaw_goal) <= 2 m/s²` centripetal-demand envelope. This is a command constraint and does not guarantee measured body acceleration, traction, or hardware safety. When changing from braking to acceleration, an already legal acceleration is preserved continuously before converging to the newly selected limit.

The old hard-acceleration reward is replaced by precision tracking and mild filtered acceleration/jerk costs. These comfort costs are relaxed during pushes, flight and balance recovery. Forward progress pays no extra above the command. Lateral tracking has a denser partial-progress signal. Action saturation is charged outside the usable wheel target range. Stored action-noise parameters are projected into their configured bounds after optimizer steps and loading, allowing recovery from a previously saturated hard clamp. Ordinary reward contributions are capped at 10 weighted units/s per term, while the fall event retains its separate weight.

Progress and averaged-velocity rewards now use command resample IDs. A moving reference does not reset their history every tick. Averaged reference and measured velocity are filtered equally. Raw goals and actual actor commands are logged separately in standalone evaluation and replay CSVs.

### Skating and robustness

- The robust terrain mix retains 25% flat spawns and begins at difficulty zero. Small drops start at 2 cm; the configured top drop remains 0.5 m.
- Above-cap skating commands are offered after the rolling cap reaches 2.5 m/s and initially explore at most 0.2 m/s beyond the cap. The range can eventually reach 4.5 m/s.
- Skating shaping ramps in from roughly 1.8–2.5 m/s measured body speed. The smooth-terrain gate follows the robot's current column/apron, rather than permanently trusting its spawn column.
- Contact hysteresis and a minimum accepted support duration suppress switch-reward chatter. Swing and support-switch bonuses have explicit per-event units; the diagonal prior is weak. Motion regularization releases smoothly through a stroke. Energy cost remains active.
- Rolling/slip shaping includes axle movement, calf rotation and wheel spin. The training slip approximation is for the smooth skating lane; evaluation measures tangential velocity at actual terrain contacts.
- Finite-duration trunk force pulses replace the active mass-independent velocity kick. Magnitude ramps from 20% to 100% as the speed cap grows from 0.5 to 2.5 m/s, up to 250 N for 0.06–0.10 s. Pulses include an off-COM torque, quiet episodes, expiry and episode-reset clearing.
- The existing MLP/history remains compatible. A learned velocity estimator, GRU, longer history or additional privileged critic features remain separate architecture experiments.

## Choose a training stage

The default is `robust`. For staged learning, begin with `rolling`, evaluate, then warm-start `skating` or `robust` from the best validated checkpoint.

| Stage | Population and focus |
|---|---|
| `rolling` | Nominal flat contact, nominal pose, mostly unloaded episodes, small force pulses, more pure-forward commands, skating terms disabled |
| `skating` | Nominal flat contact, both load conditions, small pushes, more pure-forward commands, skating lane enabled, minimum cap 2.5 m/s |
| `robust` | Full mixed terrain/surface/pose/load distribution, adaptive 0.5–5 m/s cap, retained flat and low-speed populations, force-pulse curriculum |

Example **new run** from the existing submission, using a fresh optimizer and the rolling cap floor:

```bash
PY=.venv/bin/python NUM_ENVS=1024 MAX_ITER=3000 RUN_NAME=stable_rolling \
  scripts/train_hs_dhav1w.sh \
  --training_stage rolling \
  --warm_start submission/final.pt
```

Choose fleet size after checking GPU memory/contact capacity with the new contact model. The command above is an example to launch; it has not been run by this change.

After that checkpoint passes the fixed scorecard, start a new run with `--training_stage skating --warm_start /absolute/path/to/the/validated/checkpoint.pt`. For the final mixed-terrain stage use `--training_stage robust`. `--warm_start_keep_cap` is available when the donor's speed is appropriate. `--resume` is for continuing the same settings and restores optimizer/curriculum state; the launcher's iteration count is additional on resume.

Keep evaluating forward tracking, lateral/yaw, unloaded/10 kg loaded, stops/reversals, skating contact patterns, terrain traversal and finite-force recovery. Training return alone is not checkpoint selection evidence.

## Deployment and existing checkpoints

*(Superseded, see the revision at the top.)* New high-speed runs write a **schema 2** `deploy.yaml`; the reference and training physics go to `params/training_notes.yaml`. The deployed controller feeds raw commands, as the organisers' consumer does. The repository evaluators still accept schema 3 files written by runs from before the revision. Keep the checkpoint, `deploy.yaml`, and `agent.yaml` from the same run together.

Existing schema-2 and legacy descriptors keep their raw command behavior in standalone evaluation. The files in `submission/` were not changed. New environment/reward settings require training; they do not update the behavior encoded in old weights.

The scorecard now uses sustained settling instead of one threshold crossing, a consistent 70° tilt threshold, terrain-only wheel contacts, and physics-rate work. Steady-state evaluation waits for the reference to finish its ramp; short tests without a plateau are marked `steady_metrics_valid=false`. The flat command sweep runs for 12 seconds to accommodate high-speed ramps. Absolute work and positive non-regenerative work are available separately. CSV scenario identity includes payload, top command and suite version, so results do not overwrite other load conditions. New scorecard rows are `stability_v2`; compare rows from the same suite version.

## Validation performed

```bash
MPLCONFIGDIR=/tmp/xterra-mpl .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/smoke_stability.py --stage rolling --checkpoint submission/final.pt
.venv/bin/python tests/smoke_stability.py --stage skating
.venv/bin/python tests/smoke_stability.py --stage robust
```

All 28 regression tests passed. The suite checks acceleration/jerk under mid-ramp reversals, exact steady references, per-environment reset isolation, descriptor round-trip/backward compatibility, reverse probe bounds, cap demotion without successful samples, promotion exposure/hysteresis, overspeed/oscillation rejection, continuous-reference reward history, contact parameter parity, chatter rejection, recovery from saturated action-noise parameters, NaN patch reload behavior, payload-state finiteness and scorecard persistence.

Real CPU mjlab smoke checks cover all three stages, finite observations/rewards, 360/414 shapes, force activation/expiry/subset reset, and deployment export. Strict loading of the existing actor and critic, plus cap save/load, was verified without learning updates. The standalone driver also produced a valid schema-3 replay.

A 16-second CPU MuJoCo comparison using the **unchanged submitted weights**, with a request 0→3 m/s at 1 s and 3→0 at 10 s, measured:

| Metric | Existing raw-command contract | New bounded-reference contract |
|---|---:|---:|
| Cruise speed, 7–10 s | 2.969 m/s | 2.971 m/s |
| Peak 100 ms smoothed acceleration magnitude | 6.50 m/s² | 1.75 m/s² |
| Maximum body tilt | 6.01° | 4.92° |

This validates the command-path behavior on one nominal flat test; it is not evidence of a newly learned skating gait or rough-terrain reliability. Results and traces are under `analysis/stability_checks/`. GPU fleet capacity, long-run optimization and hardware behavior have not been validated.
