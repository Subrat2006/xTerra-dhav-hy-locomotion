<!-- Guide (2026-11-25): how to add speed to the current best policy without losing its stability, stance, calm starts and stops, and with lower energy use. Built on new measurements of our own checkpoints and on a paper search; ends with an ordered plan and targets. -->
---
type: research
subtype: research-guide
title: "Speed with stability for DHAV-1W: what limits us, what the papers say, what to try next"
date: 2026-11-25
status: completed
confidence: 0.60
sources_count: 31
tags: [top-speed, stability, cost-of-transport, stance, fine-tuning, realistic-evaluation]
related:
  - ../../analysis/experiments/2026-11-25_cot_speed_probe/README.md
  - ../paper_review_20261118.md
  - 2026-11-19-moe-policies-distillation.md
  - ../approaches_summary_20261124.md
created_by: /research
---

# Speed with stability: what limits us, what the papers say, what to try next

**The question.** How do we make agile_v1 model_150 (our current best) faster while it stays stable, keeps its stance, starts and stops calmly, and uses less energy? The wish is 7-8 m/s.

**How this was made.**
- New measurements on four of our checkpoints, 2026-11-25, CPU only: `analysis/experiments/2026-11-25_cot_speed_probe/`.
- A paper search in three streams (top speed, energy and smooth motion and stance, fine-tuning without drift). About 57 sources were opened. The claims we lean on from nine papers were checked a second time against the source page. All held; one held only in part and one could be confirmed only from a summary (both marked below).
- The full notes of the three streams, with every source and what could not be found, are in `2026-11-25-detail-a-top-speed.md`, `2026-11-25-detail-b-energy-smooth-stance.md` and `2026-11-25-detail-c-fine-tuning.md`.
- The 80 papers already in `docs/` were not searched again. Where they matter they are cited by their number in `../paper_review_20261118.md`.

**How to read the evidence tags.**
- **Measured** = our own measurement on our robot model (one seed per checkpoint).
- **Paper, checked** = read in the source and confirmed in a second pass.
- **Paper** = read once through a tool that summarises the page; not confirmed a second time.
- **Our estimate** = arithmetic on measured numbers. Not tested.

---

## 1. Bottom line

1. **7 m/s without payload on flat ground is within reach of our fastest gait; 7-8 m/s with stability and a kept stance is not supported by anything we measured or read.** Under the official motor curve, speed above about 5 m/s has only ever been bought by keeping each wheel on the ground for less than a fifth of the time, with never two wheels down together. That is the opposite of a kept stance.
2. **A realistic aim is 6 m/s with 10 kg (6.8 without) at today's safety numbers.** It needs a 30% longer stroke and a slightly faster cadence while a diagonal pair of wheels is still on the ground part of the time. This is our estimate, not a result.
3. **The fast and the stable checkpoints make the same stroke at the same cadence.** They differ only in how long each wheel stays down. So the next training changes should lengthen the stroke and raise the rim speed and the cadence, not shorten the ground time further.
4. **Cost of transport at 3 m/s cannot be improved.** It is fixed by the wheel's own losses. At sprint speed the knees are the largest leg consumer, and the lever is how high the wheels are lifted.
5. **Our realistic evaluation has been blind to speed.** Its ground is a heightfield, and a cylinder wheel on a heightfield loses 0.6-1.4 m/s in the simulator even when the ground is flat. Its fall counts are still a valid stress test. Judge speed on flat top speed until the ground is changed.
6. **The measured leg motors give the fast gaits 0.5-0.7 m/s more with 10 kg, with no retraining.** The hardware dash is 60% of the marks, so the measured curve belongs in the evaluation now and in training next.
7. **To stop a fine-tuned policy from drifting, the best-supported change is a pull toward a frozen copy of the starting policy**, with the critic trained alone for the first iterations. Both are small additions to our PPO code.

---

## 2. What we measured on 2026-11-25

Details and files: `analysis/experiments/2026-11-25_cot_speed_probe/README.md`. All flat-ground numbers are with the official motor curve unless noted.

### 2.1 Where the speed comes from

Over a wheel on the ground:

> speed = rim speed + leg sweep (+ 0.2-0.5 m/s of wheel skid)
>
> leg sweep = stroke length x strides per second / share of time the wheel is on the ground

| 10 kg, 8 m/s request | Speed | Rim | Sweep | Ground-time share | Strides /s | Stroke | Swing lift | Flight | Two wheels down |
|---|---|---|---|---|---|---|---|---|---|
| agile_v1 model_150 | 4.79 | 2.96 | 1.67 | 0.32 | 4.3 | 0.122 m | 5 cm | 14% | 40% |
| polish_dr_check model_75 | 5.16 | 2.78 | 1.92 | 0.22 | 4.4 | 0.098 m | 7 cm | 18% | 7% |
| sprint_v2 model_1998 | 5.63 | 2.60 | 2.51 | 0.19 | 4.2 | 0.113 m | 8 cm | 25% | 0% |
| stride_v1 model_150 | 6.05 | 2.81 | 2.76 | 0.18 | 4.2 | 0.119 m | 8 cm | 28% | 0% |

- **Same stroke, same cadence.** All four take 4.2-4.4 strides per second with a 0.10-0.12 m stroke. *(Measured.)*
- **The difference is the ground time.** agile_v1 model_150 keeps each wheel down 32% of the time and has a diagonal pair down 40% of the time. The two fastest keep each wheel down 18-19% of the time, run on one wheel at a time, and are in the air 25-28% of the time. *(Measured.)*
- **Without payload, agile_v1 model_150 switches to the one-wheel gait by itself** (5.37 m/s, ground-time share 0.18, two wheels down 0%). So it has not lost the fast gait; with 10 kg it chooses the supported one. *(Measured.)*
- **Rim speed on the ground is 2.6-3.0 m/s in every gait.** A wheel that carries more load turns slower on its motor curve, so a shorter ground time lowers the rim speed while it raises the sweep. The fast gaits also skid: the wheel lands turning slower than the ground moves under it. *(Measured.)*
- **No checkpoint lands two front wheels or two rear wheels together.** When two wheels are down, it is always a diagonal pair. *(Measured.)*

### 2.2 Where the energy goes

| 10 kg | Cost of transport | Power | Wheels | Knees | Thighs | Hips |
|---|---|---|---|---|---|---|
| agile_v1 model_150, rolling at 3.0 m/s | 0.35 | 339 W | 99% | under 1% | under 1% | 0% |
| agile_v1 model_150, sprinting at 4.79 m/s | 0.49 | 756 W | 45% | 34% | 20% | 1% |
| stride_v1 model_150, sprinting at 6.05 m/s | 0.55 | 1079 W | 34% | 33% | 30% | 3% |

- **Rolling.** Of the 0.35 at 3 m/s, 0.22 is the wheel joints' own friction and damping and 0.12 is rolling friction of the loaded wheels. That floor of 0.34 depends only on the robot model. No policy can go below it while rolling at that speed. *(Measured.)*
- **Sprinting.** The legs take 55% of the power, the knees more than the thighs. A quarter of the total is braking work of the legs. *(Measured.)*
- **At the same speed (about 4.6 m/s) agile_v1 model_150 uses 8-16% less power than the other three checkpoints.** It lifts its wheels 5 cm in the swing; the others lift 7-8 cm. *(Measured.)*
- **Energy is almost unpriced at sprint speed in our rewards.** The power charge is worth about -0.06 to -0.15 per second there, against +1.6 per second for one more m/s (`2026-11-17_speed_barrier`). *(Our estimate from the reward weights.)*

### 2.3 The realistic evaluation and the ground under it

The realistic 100 m dash was run at a 6 m/s request, as it is and with one effect switched off at a time (cruise speed between 30 m and 95 m, four test days).

| | agile_v1 model_150 | stride_v1 model_150 |
|---|---|---|
| Realistic evaluation as it is | 4.02 m/s | 4.21 m/s |
| Soft turf off | +0.55 | +0.18 |
| Battery sag, motor scatter, gain error off (each) | +0.06 to +0.09 | -0.03 to +0.14 |
| Wheel drag, leg friction, pitch relief, grip changes off (each) | 0.02 or less | 0.07 or less |
| Off-centre payload off | 0.01 | 0.00 |
| Command latency off | -0.17 | -0.24 |
| Everything off, flat heightfield with the evaluator's contact values, 0.1 m grid | 4.27 m/s | 4.39 m/s |
| The same with a 1.0 m grid | 4.75 m/s | 5.38 m/s |
| The same on a plane (the official flat scene) | 4.83 m/s | 5.78 m/s |

- **The heightfield itself costs 0.56 and 1.39 m/s**, and the loss changes with the grid size of a perfectly flat surface. That cannot be turf physics. *(Measured; the last three rows use one test day's world, the rows above are four-day means.)*
- The official scene builder already warns about this: its rough-ground scene uses half-buried spheres on a plane "not a heightfield", because wheel-on-heightfield contact "jitters across the triangulation even on flat patches" (`scripts/_scene_builder.py`, the docstring of the uneven terrain). Our realistic evaluation was built on a heightfield anyway.
- **The faster the gait, the more it loses.** That is why every checkpoint ended at 26-27.5 s over 100 m. Our earlier reading ("turf drag and motor strength set that time") was wrong.
- **Soft turf is the largest real effect**, 0.2-0.55 m/s. How soft the real pitch is, we do not know.
- **Latency.** Our checkpoints were trained with 5-25 ms of leg latency in every episode and are 0.17-0.24 m/s slower with none. The official evaluator has none. *(Measured, four days.)*

### 2.4 The measured leg motors

The bench curve of 2026-11-21 gives the legs 2-6 times the official torque at the speeds our fast gaits use. With it, and no retraining:

| 8 m/s request, flat | 10 kg | No payload |
|---|---|---|
| agile_v1 model_150 | 4.79 → 4.82 m/s | 5.37 → 5.61 m/s |
| sprint_v2 model_1998 | 5.63 → 6.33 m/s | 6.39 → 5.93 m/s |
| stride_v1 model_150 | 6.05 → 6.58 m/s | 6.62 → 6.18 m/s |

- The sprint-family gaits gain 0.5-0.7 m/s with the payload and use 34-35% more power. Without payload they lose 0.4-0.5 m/s: they were tuned to the weak curve. *(Measured.)*
- On the realistic dash, leg torque saturation of agile_v1 model_150 falls from 13% to 5% of the time. *(Measured.)*
- The bench curve is a no-load, motoring-side median. Whether the real robot holds it under load is not known.

### 2.5 What this allows

These are our estimates from the formula in 2.1 and the joint-speed table of `2026-11-17_speed_barrier`. None is tested.

| Change, from agile_v1 model_150 with 10 kg | Worth about |
|---|---|
| Rim speed 2.96 → 3.2 m/s (wheels allowed to 43 rad/s; +0.24 m/s was measured on another checkpoint) | +0.2 to +0.3 m/s |
| Stroke 0.122 → 0.16 m at the same cadence and ground time | +0.5 m/s |
| Cadence 4.3 → 5.0 strides per second | +0.3 m/s |
| Ground-time share 0.32 → 0.25 (less pair support, slower rim) | +0.3 m/s |

- **All four together give about 6 m/s with 10 kg**, with a diagonal pair still down part of the time. A 0.16-0.20 m stroke at a 3 m/s sweep needs the thigh at 0.54 and the knee at 0.58 of their no-load speed, which the official curve allows; the knee torque at the ends of the stroke is near its limit.
- **7 m/s with 10 kg needs a sweep of about 3.7 m/s.** With our strokes that means a ground-time share under 0.19, which is the one-wheel flight gait. A 4 m/s sweep puts the thigh at 0.72 and the knee at 0.78 of no-load speed, where the official curve leaves 11 and 18 N·m. The measured curve leaves 31 and 56 N·m there.
- **8 m/s needs a sweep near 4.7 m/s.** Nothing we measured supports it under the official curve.
- The public leaderboard's 8+ m/s entries cannot be compared with ours: the leaderboard reads each team's motor values from its own `deploy.yaml`.

---

## 3. What the papers say

Freshness adds nothing here: every source is older than a month. Confidence rests on how the source was read, on agreement between sources, and on how close the robot is to ours. **No paper found is on a robot like ours at these speeds.**

### 3.1 Top speed

**Finding: every learned high-speed gait that states its gait has a flight phase, and no published wheeled-legged robot goes faster than its wheel rim speed by adding leg strokes.** Confidence: medium-high for the first half (four sources agree with our own measurement), medium for the second (a search can miss things).

- **Cassie 100 m dash** ([2508.03070](https://arxiv.org/abs/2508.03070), *paper, checked*): running with an aerial phase from about 2 m/s. On hardware a 4 m/s command gave 3.65-4.10 m/s. 5 m/s holds in simulation and is "not possible on hardware with the present controller". The authors' limit: hip motors at maximum torque above about 3 m/s.
- **S-Cheetah** ([2605.27909](https://arxiv.org/abs/2605.27909), *paper, checked*): a quadruped with an active spine gallops at 6.9 m/s in one simulator and 6.0 m/s in another. **Simulation only**, no hardware and no stability result at top speed.
- **A1 bounding and galloping** ([2103.06484](https://arxiv.org/abs/2103.06484), *abstract only, checked*): over 4 m/s unloaded and 3.5 m/s with a 10 kg load in simulation. A payload of 83% of body mass cost about 0.5 m/s.
- **Spot at 5.2 m/s** ([IEEE Spectrum, 2025-02-21](https://spectrum.ieee.org/ai-institute), *news page*; the paper is [20] in our review): a trot with a flight phase. The authors name battery power as the limit.
- **Hound, 6.5 m/s** ([13] in our review): a diagonal trot, with a reward for diagonal pairs worth 0.5 m/s in one best run per variant. Still the nearest template for a paired gait at speed.
- **Wheeled-legged robots:** the fastest published ones drive on their wheels: 4 m/s for a wheeled ANYmal ([1809.03557](https://arxiv.org/abs/1809.03557), *paper*) and about 5.6 m/s for the ETH robot (*news page*). One 2010 robot bounded with driven wheels ([IJRR 29(4)](https://doi.org/10.1177/0278364909336807), *abstract only*); no speeds were read. **Our 5-6 m/s is already at the top of what is published, and the sweep gait has no template.**

### 3.2 Energy

**Finding: an energy reward that is divided by the commanded speed shapes gaits without a gait clock, but too much of it stops the robot from following fast commands, and nobody has tested it above 2.5 m/s.** Confidence: medium.

- **Liang et al.** ([2403.20001](https://arxiv.org/abs/2403.20001), *paper, checked*): reward = exp(-(sum of |torque| x |joint speed|) / (1000 |v_x| + 500 |ω_z|)), weight 1.0. Walk, trot and flying trot appear with no gait reward. With weight 1.5 the speed "drops to zero" for commands above 1.9 m/s. Tested to 2.5 m/s.
- **Fu et al.** ([2111.01674](https://arxiv.org/abs/2111.01674), *paper*): a plain power charge, weight 0.04, gave 2-3 times less energy per metre than a model-based controller at walk and trot.
- Papers that need a gait clock as a policy input ([2104.04644](https://arxiv.org/abs/2104.04644), [2610.10297](https://arxiv.org/abs/2610.10297), [2601.10723](https://arxiv.org/abs/2601.10723)) cannot be used as they are: our 360 inputs are fixed.
- **Not found:** an energy weight tested at 5-6 m/s, and a measured comparison of rolling against stepping on one robot at 3 m/s or above.

### 3.3 Calm acceleration and braking

**Finding: papers limit how fast the command may change during training; nobody reports how much that helps, and nobody reports a braking distance from 3 m/s or more.** Confidence: low-medium.

- **Command clamp** (S-Cheetah, *paper, checked*): the command moves toward its target by at most a_max x dt per step. No value of a_max and no ablation are given. Hound limits command steps to 2 m/s ([13]). Our smoothed command for the rewards is the same idea applied to the rewards only, because the evaluator sends raw steps.
- **Smooth-action penalties.** The gradient penalty of [2410.11825](https://arxiv.org/abs/2410.11825) (*paper*, weight 0.002) cut action jitter from 42 to 3 and energy by 40%, for 10% less task reward; at weight 0.01 the reward fell 45%. All results are below 1 m/s on humanoids. A newer variant on a quadruped ([2606.13169](https://arxiv.org/abs/2606.13169), *paper*) kept tracking and stayed upright in a test where the plain policy fell; results are in figures only.
- **Printed weights for body rocking:** roll and pitch rate squared at -0.05 with tilt at -20 ([2401.17583](https://arxiv.org/abs/2401.17583), *paper*); body acceleration 0.1 ([2310.15583](https://arxiv.org/abs/2310.15583), *paper*), with the comfort charges ramped up from zero during training.
- **For us:** our roll and pitch rate charge is also -0.05. At sprint speed, where the body rocks at up to 40-100 degrees per second, it is worth only about -0.01 to -0.04 per second *(our estimate)*. It is nearly free.

### 3.4 Keeping the stance

**Finding: the published foot-placement reward needs a gait clock we cannot add; the usable idea is a stance term that only acts when the body is tilted or fast, and no paper gives its numbers.** Confidence: low.

- The Raibert foot-placement reward ([2212.03238](https://arxiv.org/abs/2212.03238), *paper*, weight -0.2) needs the commanded gait phase as a policy input. Not usable.
- A stance-width reward gated on tilt or speed ([2603.14554](https://arxiv.org/abs/2603.14554), *paper, checked*): the form is given, the thresholds and weight are not, and there is no ablation.
- **Our `wheel_placement` term is already this idea**, with our own measured effect (track width 0.28 → 0.37 m). The papers add nothing to it.

### 3.5 Fine-tuning without drift

**Finding: plain PPO continued on new conditions forgets, on our exact setup; a pull toward the frozen starting policy keeps the old behaviour; the critic should be trained first.** Confidence: medium (several sources agree, none on a legged robot at speed).

- **The problem is real and documented.** PPO on a quadruped with 4096 robots and a 512-256-128 network, trained on terrains one after another, "exhibits forgetting in both scenarios" ([2311.06828](https://arxiv.org/abs/2311.06828), *paper, checked*). PPO loses feature rank and can collapse in long runs, faster with more update epochs per rollout ([2405.00662](https://arxiv.org/abs/2405.00662), *paper, checked*).
- **Pull toward the starting policy.** A PPO fine-tune with an extra term 0.02 x KL(new policy ‖ frozen starting policy), actor learning rate 1e-5 falling to 1e-7, kept an old skill; "removing the KL term leads to substantial degradation" ([2509.14992](https://arxiv.org/abs/2509.14992), *paper, checked*; an excavator, not a legged robot). Its critic was prepared on the old policy's rollouts first; whether that happened before any actor update could not be confirmed. A comparison of such methods found copying the old policy better than weight-anchoring ([2402.02868](https://arxiv.org/abs/2402.02868), *paper*; not locomotion).
- **How fast to fade the pull is disputed.** One source says fade it quickly ([1803.03835](https://arxiv.org/abs/1803.03835), *paper*); two keep it fixed (the two above).
- **Train the critic first.** A humanoid paper trains only the critic for 5000 iterations before the policy moves, because an unprepared critic "can rapidly erode" the starting behaviour ([2610.10489](https://arxiv.org/abs/2610.10489), *paper*; the second check could confirm this only from a summary). It also keeps half of the robots on the old task while fine-tuning (*checked*). On 15 standard tasks, preparing the critic cut the steps needed by 31% against preparing the actor only, with no gain on 3 of the 15 ([2602.23804](https://arxiv.org/abs/2602.23804), *paper*). One locomotion test found a critic-only warm start slower on one task ([2510.12363](https://arxiv.org/abs/2510.12363), *paper*).
- **Not found:** any test of averaging PPO checkpoints on locomotion, any paper on picking a checkpoint with an independent test, and any study of the action noise growing during training.

### 3.6 Where sources disagree

- **Fade the pull or keep it:** see 3.5. Test both.
- **Critic first:** three sources for, one found it slower on one task. It is cheap, so test it as a pair.
- **Smooth-action penalties:** one paper says the older method (CAPS) halves the reward on standard tasks ([2202.07152](https://arxiv.org/abs/2202.07152), *paper*); its own authors report small losses ([2012.06644](https://arxiv.org/abs/2012.06644), *paper*). None was tested above 1 m/s.

---

## 4. What to aim for

All on flat ground with the official motor curve, at agile_v1 model_150's safety numbers: 0-2 realistic falls of 105, clean gate box, sideways 0.4 m/s or more at a 0.5 m/s request, turn on the spot 0.7 rad/s or more at 1.0 rad/s.

| Target | With 10 kg | No payload | How likely |
|---|---|---|---|
| **A. Win back the donor's speed** | 5.2-5.5 m/s | 6.0 m/s | Likely. The donor runs 5.16 without the agile stage's terms, and one of them holds the speed down. |
| **B. Fast supported gait** | 6.0 m/s | 6.8 m/s | Possible. Needs a 30% longer stroke with a pair still down part of the time. Our estimate, untested. |
| **C. Leaderboard speed** | 6.5 m/s | 7.0-7.3 m/s | Needs the one-wheel flight gait. We reached 7.00 once, with 81 falls in 105 trials. Making that gait safe is unproven. |
| **D. 7 m/s with 10 kg, or 8 m/s at all** | — | — | Not supported by any measurement under the official motor curve. |

**Stance, starts and stops, to hold at every target** (today's values of agile_v1 model_150):
- track width at 4-8 m/s 0.34 m or more (today 0.34 front, 0.39 rear);
- tilt 8° or less on a step from rest to 3 m/s and 11° or less to 6 m/s (today 7.8° and 10.9°);
- a diagonal pair on the ground at least 25% of the time at top speed with 10 kg (today 40%) for targets A and B;
- stop from the realistic dash within 7 m (today 6.0-7.3 m).

**Energy:** cost of transport at 4.6 m/s with 10 kg 0.45 or less (today 0.48). The 3 m/s number stays at 0.35.

---

## 5. The plan, in order

**Status, 2026-11-25 evening.** The code for steps 0, 2 and 3 is written and tested, and 19 run folders exist under `analysis/experiments/` (`2026-11-25_spd_*` for steps 1, 2, 3c, 4 and 5; `2026-11-25_keep_*` for steps 3a and 3b). Nothing is trained yet. Two things differ from the text below:
- Step 0 is an opt-in (`eval_realworld.py --ground plane`), so the old ground and its numbers stay. A first look with it shows weak braking from full speed: the stable checkpoint needs 12-19 m to stop on a plane (see `2026-11-25_speed_steps_launch_check`).
- Step 3b runs at two weights, 0.02 (the paper's) and 0.5 (ours, because our learning rate is larger), and continues agile_v1 model_150 instead of starting from the donor.

Each training step is a 150-iteration run from polish_dr_check model_75 on the agile recipe, 1024 robots, seed 41, checkpoints every 25. The control is agile_stroke_turn_check (same code). Every run is scored as before, plus `cot_probe.py` for the speed split and the energy at 5 m/s.

### Step 0. Fix the judge (no training)

- **Give the realistic dash a plane ground** and call it a new suite version, so the 100 m time means something again. The pitch relief can come back as half-buried spheres on a plane, as the official rough scene does. Old and new numbers must not be mixed. *This changes our main ranking number, so it needs our decision.*
- **Add the measured leg motor curve to the realistic evaluation** as a second set of test days. The limit is written (`bench_motor.py` in the probe folder).
- Until then: judge speed on flat top speed with 10 kg, safety on the realistic falls.

### Step 1. Find which term keeps the wheels down (flags only)

With 10 kg the agile policy chose the supported gait and the donor did not. One of the stage's terms decides that. Five twins, one flag each:

| Run | Flag | What it tests |
|---|---|---|
| 1a | `--reward_weight torque_headroom=0` | The charge for torque near the motor's limit. Sweeping fast under load is exactly what it charges. Earlier result: +0.3 m/s and self-collisions, before the stance terms existed. |
| 1b | `--reward_weight flat_orientation=-2.5` | The tilt charge back to the donor's value. A short ground time rocks the body more. |
| 1c | `--reward_weight wheel_placement=0` | The wheel-placement charge. |
| 1d | `--reward_weight hip_speed=0` | The hip-speed charge. |
| 1e | `--omni_lane_fraction 0` | No sideways and turning episodes. |

Read each run with the formula of 2.1: which of rim, stroke, cadence and ground time moved. **Keep** a change that adds 0.3 m/s or more with 10 kg and holds every safety and stance line of section 4.

### Step 2. Add speed without giving up the ground (small code changes)

In order of evidence:

- **2a. Let the wheels turn to 43 rad/s inside the agile stage.** One parameter of an existing charge. *Measured* on another checkpoint: +0.24 m/s. It also reduces the wheel skid. Expect +0.2 to +0.3 m/s.
- **2b. Charge the swing lift above about 5 cm at sprint requests.** The knees take 34% of the power, and the knee's speed goes into lifting the wheel. The efficient checkpoint lifts 5 cm, the others 7-8 cm. Less lift frees knee speed for a longer stroke or a faster cadence, and lowers the cost of transport. *Our measurement; no paper tests it.* Keep at least 4 cm for rough ground.
- **2c. Pay for a diagonal pair on the ground at sprint requests.** No fast checkpoint of ours ever has two wheels down; Hound's reward for diagonal pairs was worth 0.5 m/s ([13], one run per variant). It keeps the stance while the stroke grows. Judge it on the pair share and the realistic falls, not only on speed.
- **2d. Let the sprint lane's air-time pay peak earlier.** Today `sprint_lift` pays most for a wheel that was 0.2 s in the air. At 4.3 strides per second that asks for a ground-time share of 0.14. Moving the peak to 0.12 s fits a share of 0.3-0.4 at 5 strides per second. *Our reading of the reward; untested.*

### Step 3. Keep the fine-tune from drifting (small PPO addition)

- **3a. Flags only, first:** `--num_learning_epochs 3` (fewer updates per rollout; paper evidence in 3.5).
- **3b. Pull toward a frozen agile_v1 model_150:** add 0.02 x KL(new ‖ frozen) to the PPO loss. Run it fixed, and once faded to zero over the run. About 15 lines in our PPO subclass, with a unit test.
- **3c. Critic first:** train only the critic for the first 10-20 iterations of a warm start. About 5 lines. Run it as a pair with 3b, because the papers disagree.
- **Pass:** the checkpoint at iteration 300 is no worse than the one at 150 on realistic falls and top speed. Today it always is.

### Step 4. Calm the body (flags only)

- `--reward_weight ang_vel_xy=-0.5`: ten times the charge on roll and pitch rate, which is nearly free today (3.3). Judge on tilt in a speed step, peak pitch rate at 5 m/s, and top speed.
- `--max_delay 5`: latency from 0 to 25 ms instead of 5 to 25 ms, so the policy also meets the official evaluator's zero latency. Expect up to +0.2 m/s on the official scenes (2.3).

### Step 5. Energy (flags only)

- `--reward_weight mechanical_power=-6e-4`: three times the power charge. Judge on cost of transport at 4.6 m/s and on top speed. The papers warn that too much energy charge stops fast commands (3.2), so stop if top speed falls by more than 0.2 m/s.
- Step 2b is the larger energy lever.

### Step 6. One longer run, then the hardware side

- Combine what passed. Run 300 iterations with 4096 robots, checkpoints every 25, with 3b on. Score every checkpoint. A second seed for the final pick.
- **Train on both motor curves:** half of the robots on the official curve, half on the measured one. The official curve stays untouched in `deploy.yaml` and in the final evaluation. This is a larger change (a second motor model in training).
- **When the robot is available:** measure how soft the turf is (the largest real effect we found), rolling resistance, latency, and the motor curve under load.

**Time.** Steps 1, 4 and 5 are eight short runs: about a day on the laptop with scoring. Steps 2 and 3 need about a day of code and tests, then eight to ten short runs.

---

## 6. Not worth doing now

- **Training this stage longer.** The best checkpoint was at iteration 150 of 1000.
- **Shortening the ground time further for speed.** It works (6.05 m/s) and it is what falls.
- **Chasing cost of transport at 3 m/s.** It is at its floor.
- **Skating or sideways push strokes.** Passive-wheel skating papers need a wheel that is turned outward ([2603.18408](https://arxiv.org/abs/2603.18408), *paper*); our wheels are in line, and our own skating runs failed.
- **A gait clock, a foot-placement reward that needs one, or a recurrent policy.** The 360 inputs are fixed.
- **A bounding gait (front pair, then rear pair).** No checkpoint of ours shows it, one simulation-only paper gallops with a spine we do not have, and it would have to be learned from nothing in the weeks left.

---

## 7. Confidence and limits

- **Overall: 0.60.**
- **High:** the measurements of section 2 as measurements. They are one seed per checkpoint on flat ground, so differences of 0.1 m/s mean nothing.
- **Medium:** that a pull toward the starting policy reduces drift (several papers, none on a fast legged robot); that every fast learned gait flies (four papers and our own data).
- **Low:** every speed estimate in 2.5 and every "expect" in section 5. None is tested. The estimates assume the stroke can grow without the knee torque saturating.
- **Limits of the paper search:**
  - Most papers were read through a tool that summarises the page. Numbers tagged *paper* were not confirmed a second time.
  - Several sources could not be opened (two journal papers, one skating paper, the full text of two older papers).
  - A search cannot prove that no wheeled-legged robot exceeds its rim speed. It found none.
- **Limits of the measurements:**
  - Why the simulator loses speed on a heightfield was not traced inside the simulator. The grid-size test and the official scene builder's own warning both point to the contact between a cylinder and the heightfield's triangles.
  - The measured motor curve has no braking-side data and was taken without load.

## 8. Further research

- Whether the hidden evaluation uses any heightfield ground. If it does, the wheel loss applies there too.
- Whether the training simulator shows the same loss on its heightfield terrains (rough patches, slopes, potholes).
- How soft and how rough a real football pitch is for an 8.6 cm wheel.

## 9. Sources

Opened on 2026-11-25. "Checked" = confirmed in a second pass against the page.

| Source | Used for | How read |
|---|---|---|
| [arXiv 2508.03070](https://arxiv.org/abs/2508.03070), Cassie 100 m dash | top speed, sim against hardware | full page, checked |
| [arXiv 2605.27909](https://arxiv.org/abs/2605.27909), S-Cheetah | gallop in simulation, command clamp | full page, checked |
| [arXiv 2103.06484](https://arxiv.org/abs/2103.06484), A1 high-speed running | payload cost | abstract, checked |
| [IEEE Spectrum, 2025-02-21](https://spectrum.ieee.org/ai-institute) | Spot 5.2 m/s, battery limit | news page |
| [arXiv 1809.03557](https://arxiv.org/abs/1809.03557), wheeled ANYmal | 4 m/s on wheels | PDF |
| [IJRR 29(4), 2010](https://doi.org/10.1177/0278364909336807), bounding with active wheels | nearest wheeled running gait | abstract |
| [arXiv 2603.18408](https://arxiv.org/abs/2603.18408), quadruped skating | wheel angle needed for push strokes | full page |
| [arXiv 2403.20001](https://arxiv.org/abs/2403.20001), adaptive energy regularisation | energy reward, its speed cost | full page, checked |
| [arXiv 2111.01674](https://arxiv.org/abs/2111.01674), energy and gaits | plain power charge | full page |
| [arXiv 2104.04644](https://arxiv.org/abs/2104.04644), [2610.10297](https://arxiv.org/abs/2610.10297), [2601.10723](https://arxiv.org/abs/2601.10723) | energy methods that need a gait clock | full pages |
| [arXiv 2410.11825](https://arxiv.org/abs/2410.11825), [2606.13169](https://arxiv.org/abs/2606.13169), [2202.07152](https://arxiv.org/abs/2202.07152), [2012.06644](https://arxiv.org/abs/2012.06644) | smooth-action penalties and their cost | full pages |
| [arXiv 2401.17583](https://arxiv.org/abs/2401.17583), [2310.15583](https://arxiv.org/abs/2310.15583) | printed weights for body rocking | full pages (first one partly) |
| [arXiv 2212.03238](https://arxiv.org/abs/2212.03238) | foot-placement reward needs a clock | full page |
| [arXiv 2603.14554](https://arxiv.org/abs/2603.14554) | stance term gated on tilt or speed | full page, checked |
| [arXiv 2311.06828](https://arxiv.org/abs/2311.06828) | PPO forgets on a quadruped | full page, checked |
| [arXiv 2405.00662](https://arxiv.org/abs/2405.00662) | PPO collapse, update epochs | part of the page, checked |
| [arXiv 2509.14992](https://arxiv.org/abs/2509.14992) | pull toward the starting policy, 0.02 | full page, checked |
| [arXiv 2402.02868](https://arxiv.org/abs/2402.02868), [1803.03835](https://arxiv.org/abs/1803.03835), [2011.11827](https://arxiv.org/abs/2011.11827) | copying the old policy; fading schedules | full pages (first one partly) |
| [arXiv 2610.10489](https://arxiv.org/abs/2610.10489) | critic first; half the robots on the old task | part of the page; the second point checked |
| [arXiv 2602.23804](https://arxiv.org/abs/2602.23804), [2510.12363](https://arxiv.org/abs/2510.12363) | preparing the critic, for and against | PDF; part of the page |
| [arXiv 2405.19153](https://arxiv.org/abs/2405.19153), [2306.13812](https://arxiv.org/abs/2306.13812) | plasticity loss in PPO (leads only) | full page; appendices |

Papers [13] and [20] are rows of the table in `../paper_review_20261118.md`.

## 10. Discovered entities

No new code repository, tool or dataset came out of this search that we would use. The one reusable piece is our own: `analysis/experiments/2026-11-25_cot_speed_probe/` (`cot_probe.py`, `turf_speed_probe.py`, `ground_model_check.py`, `bench_motor.py`).
