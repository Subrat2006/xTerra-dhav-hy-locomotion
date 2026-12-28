# DHAV-Hy field training and validation

## What counts on the field

The competition times a 100 m dash from standing. Forward speed and cost of transport (CoT) are the main performance measurements. The robot must also carry 10 kg, tolerate a lateral push of 250 N for 0.1 s, track modest lateral and yaw requests, and avoid falls and self-collision. The safety cutoff is 70° on either roll or pitch. The likely outdoor surface is football turf, with indoor marble as the rain contingency. The problem statement describes uneven ground and obstacles up to roughly 10 cm. Steeper slopes and higher edges are robustness exercises.

The judging split is 60% real test, 25% hidden simulation, 5% presentation and 10% report. The organizers keep their sim and the speed/CoT scoring weights private. Use the local results to compare checkpoints at the same command, payload, seeds and test settings. Keep dash completion, speed and CoT visible separately. A higher-payload demonstration belongs in the presentation and report. Plan for one designated driver and minimal field staff.

## Train

Run these commands from the xterra repository. Use the environment setup in the README on the remote CUDA server. The first command warm-starts the stock blind PPO actor from the supplied raw checkpoint. Omit the warm-start argument to train from scratch. Choose NUM_ENVS to fit the server's GPU.

```bash
PY=.venv/bin/python DEVICE=cuda:0 NUM_ENVS=1024 FOREGROUND=1 \
  bash scripts/train_hs_dhav1w.sh --training_stage field --seed 41 \
  --warm_start submission/final.pt
```

For a short local physics check, run `.venv/bin/python tests/smoke_stability.py --stage field`. Add `--viz` to the training command to watch a training world on a machine with a display.

| Training terrain | Approximate share of environment spawns | What the robot experiences |
|---|---:|---|
| Football grass | 62% | A turf shelf with a 2.5–9 cm lip, a bank graded at 4–12° with rough faces, small bumps and hummocks |
| Indoor marble | 8% | Flat, hard floor with randomized low rolling resistance |
| Rough grass | 10% | Patches of taller, uneven turf with randomized grass contact |
| Rough slopes | 7% | Hills and depressions, roughly 5–20° faces, bumps and shallow holes |
| Ledges and cliff edges | 8% | Raised boxes and sharp drops, scaling to 15 cm |
| Potholes and mixed surfaces | 5% | Local depressions and abrupt changes in contact properties |

The curriculum starts on easy rows and promotes environments after survival and progress. Tiles are 24 m square. A fast episode can cross into a neighboring tile. Episodes truncate 0.6 m inside the generated grid edge, before the 1 m safety border. Surface draws follow the spawn column until the next reset, except for contact-specific patchwork plates. The 20-second training episodes emphasize starts, cruising, disturbances and transitions. Validation supplies the continuous 100 m tracks. Training seed 41 changes the generated terrain as well as the PPO seed.

**Payload and contact.** Every field-preset episode carries 9–11 kg (about 10 kg) on the existing compliant mount. The load position varies with the speed curriculum toward the statement's whole-robot COM shift envelope of ±7 cm horizontally and +14 cm vertically, subject to mount bounds. Grass, stone and mixed surfaces vary in sliding grip, torsional and rolling resistance, contact softness and wheel drag. The preset uses the repository's surface bands. These are engineering estimates awaiting measurements on the actual tyres and floor. Turf is a rigid height field with compliant contact. It approximates wheel losses and unevenness without modelling blades or soil deformation.

### Grass friction and the geometry audit

On the six outdoor terrain types, 80% of resets draw dry-turf sliding grip uniformly in 0.45–0.80 and 20% draw damp-turf grip in 0.30–0.60. The ranges and damp frequency are modelling choices. In Cenek et al.'s low-speed tyre-drag tests the site averages were 0.68–0.80 dry and 0.59–0.74 wet. Their loaded locked-wheel tests produced lower values. Tyre compound, normal load, moisture, slip speed and grass species all matter, so a measured DHAV-Hy value would narrow these priors. [Cenek et al., tables 3–5](https://www.nzta.govt.nz/assets/resources/surface-friction-conference-2005/8/docs/frictional-characteristics-roadside-grass-types.pdf)

Outdoor wheel contacts use 6-D friction, including a separate rolling parameter of 0.002–0.006 m (approximately 0.023–0.070 divided by the 0.086 m wheel radius). Hub friction loss stays at the robot model's 0.2 N·m. The previous grass model added 0.5–1.0 N·m of hub drag on top of its higher contact rolling losses. Dry marble uses the project's approximate 0.35–0.55 sliding range. For site calibration, pull a locked, normally loaded spare wheel slowly on the actual surface and divide steady pull by wheel load. A second free-rolling pull on level ground separates rolling losses from sliding grip. Rubber-on-marble experiments also find material and test conditions affect the result. [Tyre rubber on marble](https://www.iris.unina.it/handle/11588/529251)

Run `.venv/bin/python scripts/audit_field.py` for the 160-tile collision-height check, spawn-height errors, per-tile share sampled below 2° grade and validation course profiles. The sampling grid is 0.4 m. Use `--stage robust` or `--stage rolling` with a separate `--out` directory to inspect those presets. The height maps are measured with downward rays and each has its own colour scale. With seed 41, football grass measured 18–48 cm peak-to-trough across whole tiles. Across these 20 grass tiles, 50% of grid samples had a local slope below 2°. Each individual lip is at most 9 cm. Marble and friction patchwork are planar by design. All field spawns matched the sampled center height within 1 mm. The separate robust random-rough preset places the spawn at the midpoint of its noise band, with up to 3.75 cm difference from the local center on seed 41. The rolling preset is level throughout. Training and play shell wrappers now select the field environment by default. For older runs, pass their original training stage explicitly when resuming. The separate command-sweep evaluator still defaults to flat.

**Battery.** At reset, each environment draws a resting voltage ratio of 0.86–1.00. Applied joint torque relative to the current limits estimates the load and reduces the effective ratio by up to 0.04. The four legs and wheels share the same supply. Stall torque and no-load speed scale with voltage. The 20-second episode samples one state of charge. Pack capacity, motor efficiency and internal resistance still require hardware calibration.

**Policy and rewards.** The actor runs at 50 Hz using commands, IMU, joint positions, joint and wheel encoder velocities, and previous actions. The stock history uses 360 actor inputs and 16 actions. Leg targets are offsets from nominal standing posture and wheel targets are velocities relative to zero. Terrain, contacts, load and bus voltage stay outside the actor inputs. PPO learns how much to roll or step using progress, tracking, power, slip, stall and clearance terms. About 35% of episodes request a straight dash at the current curriculum cap. The cap starts at 0.5 m/s and can rise to 6 m/s as survival and speed tracking improve. Field playback requests 5 m/s. Their additional cross-track penalty uses sideways displacement relative to the starting heading. Other episodes retain braking, lateral and turning commands. Training terminates on trunk contact, significant self-contact or 70° total tilt, which is a conservative combined-tilt training gate. The validation gate measures the specified roll and pitch individually.

### Going past the wheels' speed: the sprint stage

Wheels alone stop near 3.1–3.4 m/s on the evaluator's contact (motor curve 14·(1 − ω/45) N·m against rolling and hub losses). The organisers' hidden baseline reaches 5.54 m/s, so the rest must come from the legs. Body speed over a grounded wheel is its rim speed plus how fast the leg sweeps it backward under the body, and the stroke must recover that wheel forward in the air. The adaptive cap rises only on certified tracking, so on its own it stalls at what the wheels give and never asks for that stroke.

`--training_stage sprint` (task `...-Phase1`) isolates the question:
- **Commands:** half the episodes are joystick-like sprint runs. Each starts from rest and requests 3.5–5.5 m/s straight ahead. Every 2–5 s the request changes:
  - 60%: a new sprint speed (3.5–5.5 m/s)
  - 25%: easing off to 1–3 m/s
  - 15%: a full stop
  - sprint and ease requests also carry a small steering yaw rate (±0.25 rad/s)
  
  Sprint episodes never certify the cap and are left out of its survival statistics. 15% of episodes are dashes at the cap. The other 35% use the normal varying commands (8–12 s holds, sideways and yaw included).
- **Terrain:** flat ground, marble and football turf.
- **Rewards:** `sprint_sweep` pays grounded axles moving backward relative to the body; `sprint_lift` scores each wheel landing by its air time (under 0.08 s is chatter and costs). Both open only at sprint commands and measured speed above about 2.6–3.0 m/s.
- **Penalties:** the leg-motion penalties fade fully at sprint commands. Joint angle and speed limits, the 40 rad/s wheel limit, self-contact and falls stay on.
- **Payload:** every stage carries 9–11 kg.

If sprint checkpoints sustain more than 3.44 m/s on flat ground (scorecard `top v` at a 5 m/s request), the same lane and rewards can be merged into the field preset.

## Validate and read the score

```bash
.venv/bin/python scripts/validate_field.py submission/final.pt \
  --trials grass_dash grass_dash_damp --seeds 7301 7302 \
  --dash-cmd 4 5 6 --out analysis/grass_speed_sweep.csv

# Watch the obstacle traversal locally.
.venv/bin/python scripts/validate_field.py submission/final.pt \
  --trials grass_dash --seeds 7301 --dash-cmd 5 --viz --out analysis/course_replay.csv

# Complement the straight courses with lateral, yaw, braking and joint-limit checks.
.venv/bin/python scripts/scorecard_dhav1w.py submission/final.pt --payload-kg 10
```

Substitute the candidate checkpoint and a separate CSV path when comparing policies. Keep its matching deploy.yaml and agent.yaml alongside the checkpoint or in its run's params directory. Validation generates independent CPU MuJoCo scenes from fixed seeds. Each carries a rigid 10 kg load centered 14 cm above the base origin. That offset describes the load itself. Training varies the position and compliance of the mount.

| Trials per seed | Measured task |
|---|---|
| Dry grass, damp grass and dry marble | Time 100 m from rest. The two grass runs share the same seeded bumps, four 4–9° banks and four sharp 3–8 cm turf shelves, with one bank and shelf in each 25 m section. The dry/damp pair changes sliding grip only. The marble lane is level. |
| Low-voltage marble | Repeat the identical marble draw with both motor-curve intercepts at 85% of nominal. This paired test isolates voltage sensitivity. |
| Rough course | Traverse 18 m of rough grass, a 12° ascent and descent, and a 10 cm box ledge. The sharp ascent is at x = 10 m and the drop is at x = 12 m. |
| Left and right pushes | Traverse 12 m on grass with a lateral 250 N pulse for 0.1 s at t = 2 s. Test the two directions separately. |

The evaluator checks roll, pitch, self-contact, trunk contact and invalid physics at each physics step. It also records maximum lateral drift. The internal course has a ±4 m lane and uses a constant forward request with zero steering. A driver can correct heading in the actual event. The lane and the timeout (90 s for the dash) are local comparison choices. The validator tests 4, 5 and 6 m/s on every selected 100 m course by default. Supply any positive speeds to override the sweep, for example `--dash-cmd 5 5.5 6 6.5`. Omit `--trials` to include marble, the rough course and both pushes. Each short robustness trial runs once per seed at 1.5 m/s.

**Compare completion first.** For completed runs, finish speed is course length divided by elapsed time, including acceleration. CoT is the integrated sum of absolute joint mechanical power divided by total loaded mass × 9.81 × course length. Braking work counts positively. On failed runs, finish metrics are blank. Progress speed and progress CoT use net forward displacement to the stop, so circling or moving sideways cannot inflate the score. Progress CoT is blank at negligible or negative progress. Battery electrical CoT requires measured pack voltage and current or a calibrated electrical model. The CSV records the checkpoint hash, seed, actual contact parameters, work, payload, voltage setting, drift and termination reason for each trial.

The CSV separates requested speed (`command_mps`) from measured down-course speed. `peak_forward_mps` is the highest sampled interval speed, `best_1s_forward_mps` is the fastest full second, and `longest_at_5_s` is the longest continuous period with sampled speed at or above 5 m/s. Speeds use forward displacement sampled at 50 Hz. A full-course average of 5 m/s requires finishing the 100 m dash from rest in 20 seconds or less.

**High-speed grass baseline.** On the supplied checkpoint, neither seed finished on dry or damp grass at 4, 5 or 6 m/s. At a 4 m/s request the fastest one-second average was 3.41 m/s and each run left the lane. All eight runs requesting 5 or 6 m/s stopped on self-contact within 3.14 m. None of the twelve runs reached 5 m/s. See `analysis/grass_speed_sweep.csv`.

**Supplied checkpoint at 3 m/s.** With a 3 m/s request and 10 kg load, the two dry grass runs reached 15.42 m and 12.58 m before self-contact. The damp trials reached 6.98 m (self-contact) and 16.76 m (lane exit). The checkpoint finished both 18 m rough courses and all four push tests. The full results are in analysis/football_baseline.csv. Earlier results in analysis/field_baseline.csv used gentler grass geometry and different grass losses. Compare future policies against the revised baseline.

**Submission.** The hardware design is frozen. The stock PPO MLP, or a GRU/LSTM/Transformer that uses the same available observations and cadence, can serve as the single actor. Inference latency has no scoring weight. For the stock actor, export the selected raw checkpoint with `scripts/export_final.py` into a staging directory and use its `--check` option. Put the compiled final.pt and matching deployment metadata, runner architecture and model card in the submission. Keep the exporter's backup weights with training artifacts. A custom architecture needs its own matching export and, for a stateful actor, explicit reset semantics in the evaluator.

## Research informing the environment

The design choices below are applications to DHAV-Hy. Results reported on other platforms require a separate test on this robot.

| Primary study | Finding and implication for this task |
|---|---|
| Lee et al., 2024 | Learned locomotion with privileged training information supported transitions between walking and driving on rough outdoor terrain. Keep surface and collision information available to rewards while the deployed actor uses proprioception. Judge the same actor on level grass and on edges. [Science Robotics paper](https://arxiv.org/abs/2405.01792) |
| Chamorro et al., 2024 | Their blind stair task used position goals and an asymmetric critic. Forward crossing and the sharp ledge test whether a blind actor actually clears an obstacle. A robot holding itself upright against the ledge receives a timeout. [Blind stair climbing](https://arxiv.org/abs/2402.06143) |
| Sun et al., 2025 | ATRos uses proprioceptive estimates to coordinate rolling and stepping without prescribing a gait. Its grass, level-ground and stair experiments motivate testing the two modes on the same policy. On DHAV-Hy, compare the stall/clearance reward against its removal at matched dash CoT. [ATRos](https://arxiv.org/abs/2510.09980) |
| Song et al., 2025–26 | FLORES uses a reconfigured front hip for steering. Its gains depend partly on geometry. DHAV-Hy's fixed axles make lateral speed, yaw tracking and cross-track drift especially important measurements when changing the policy. [FLORES](https://arxiv.org/abs/2507.22345) |
| Yang et al., IROS 2025 | Their residual controller selects gaits using predicted power. Its relevant comparison is energy at comparable velocity. For pure PPO, vary the mechanical-power reward and compare actual finish times and measured work over identical courses. [Energy-aware gait selection](https://arxiv.org/abs/2601.10723) |
| Deng et al., 2025 | Their recovery experiments relate wheel–leg coordination to torque demand and stabilization. For this task the corresponding experiment is recovery from an impulse before a fall. Track completion and peak angle in both push directions, ending the rollout at a fall. [Dynamic reward shaping](https://arxiv.org/abs/2506.05516) |
| Matsuzawa et al., 2026 | Their proprioception-only Go2-W policy encountered concentrated hip loads over sustained operation. Efficient overall CoT can coexist with high local loads. Compare joint-limit and torque diagnostics alongside loaded dash CoT when changing rewards. [Long-distance Go2-W experiments](https://arxiv.org/abs/2606.21387) |
