<!-- Experiment record: non-training probe that measures eight reported policy defects and traces each to its cause in the training setup. -->
# Check: policy_defects_probe (non-training)

Created 2026-11-22.

## Goal
Eight defects were reported from watching the policies (2026-11-22). Measure each one, and find what in the training setup causes it:

1. No sideways motion; poor on mixed commands.
2. A bad stance that makes self-collision easy.
3. The hip joints are used too much.
4. A command is not held; a stand request still moves.
5. The hips turn inward while moving.
6. The front and rear wheels do not keep a base that survives a push.
7. The standing stance is not a good start for moving.
8. Erratic movement while accelerating.

## How we judge it
A defect counts as confirmed when a number shows it on at least two of three checkpoints. A cause counts as found when a setting in the training code explains that number.

## What was run
- `defects_probe.py`: 33 rollouts per checkpoint and payload (10 kg and 0 kg), flat evaluator scene, noise-free policy. Checkpoints: stride_v1 model_150 (the leaderboard submission), polish_dr_check model_75 (most robust), sprint_v2 model_1998.
  - Forward requests 0.5-8 m/s; sideways ±0.3, ±0.5, ±1.0 m/s; turn on the spot ±0.5, ±1.0, ±1.5 rad/s; 9 mixed requests.
  - Stand; stop from 3 m/s; steps from rest to 3 and 6 m/s.
  - Each rollout logs tracking, hip angles and speeds, and where the four axles sit under the body, read every physics step. Output: `defects.csv` (198 rows).
- `analysis/experiments/2026-11-17_speed_barrier/reward_at_speed.py` on model_75 in the polish_dr stage: every reward term at 0.5, 1, 2, 3 and 5 m/s.
- The extended scorecard (`scripts/scorecard_dhav1w.py`, sideways and yaw speed and mixed requests added today) on the same three checkpoints: `scorecard.csv`.

## Results
All numbers are with 10 kg unless noted. No rollout fell or self-collided.

Default stance, for reference: track width 0.395 m; front axles 0.229 m ahead of the base origin and rear axles 0.308 m behind; same-side axles 0.537 m apart (wheels touch at 0.172 m).

| # | Measured | stride_v1 m150 | polish_dr m75 | sprint_v2 m1998 |
|---|---|---|---|---|
| 1 | Sideways speed at a ±0.5 m/s request | 0.00 | 0.00 | 0.00 |
| 1 | Sideways speed at a ±1.0 m/s request | 0.08-0.15 | 0.00 | 0.00 |
| 1 | Turn on the spot at ±1.0 rad/s | 0.00 | 0.00 | 0.00 |
| 1 | Yaw at 2 m/s with a 1.0 rad/s request | 0.50 | 0.55 | 0.49 |
| 1 | Yaw at 4 m/s with a 0.6 rad/s request | 0.31 | 0.18 | 0.25 |
| 4 | Speed at a 3 / 4 / 5 m/s request | 2.68 / 3.68 / 4.55 | 2.81 / 3.69 / 4.71 | 2.66 / 3.61 / 4.56 |
| 4 | Stand request, 10 kg: speed | 0.00 | 0.00 | 0.00 |
| 4 | Stand request, no payload: speed | **0.16** | **0.10** | 0.00 |
| 2, 5 | Track width at 4-8 m/s, front / rear | 0.28-0.29 / 0.25-0.28 | 0.24-0.27 / 0.30-0.31 | 0.26-0.29 / 0.26-0.29 |
| 2, 5 | Track width at 3 m/s, front / rear | 0.19 / 0.23 | 0.26 / 0.25 | 0.22 / 0.26 |
| 5 | Mean hip angle at 4-8 m/s, turned inward (0 = default) | 0.13-0.19 rad | 0.12-0.22 | 0.14-0.20 |
| 5 | Largest mean hip angle at 0.5-3 m/s, inward | 0.47 rad | 0.31 | 0.40 |
| 3 | Hip joint speed (RMS) at 4-8 m/s | 0.8-1.5 rad/s | 0.7-1.5 | 0.8-1.4 |
| 6 | Front axle behind its default place at 0.5, 1 and 3 m/s | 0.15-0.24 m | 0.10-0.20 m | 0.20-0.24 m |
| 6 | Body pitch at 0.5-1 m/s (nose up) | 14-16° | 10-11° | 14-16° |
| 7 | Track width standing after a stop from 3 m/s | 0.24 / 0.28 | 0.32 / 0.35 | 0.29 / 0.32 |
| 8 | Step 0 → 3 m/s: peak tilt | 28.4° | 17.6° | 24.9° |
| 8 | Step 0 → 3 m/s: how far the front axle sweeps | 0.30 m | 0.24 m | 0.30 m |

Reward terms, model_75 in its own training stage (per second; the total is 9-10):

| Term | 0.5 m/s | 3 m/s | 5 m/s |
|---|---|---|---|
| `joint_pos_penalty` (leg pose) | -0.66 | -0.29 | -0.06 |
| `joint_deviation_hip` | -0.07 | -0.05 | -0.02 |
| `flat_orientation` | -0.10 | -0.02 | -0.01 |
| Sideways and yaw tracking, paid while vy = 0 and wz is small | +3.9 | +3.5 | +2.8 |

## Conclusions
- **What happened:** seven of the eight defects show in the numbers, and they come from two causes.
  - **Cause A, commands (defects 1 and part of 4).** A pure sideways or turn-on-the-spot request is answered by standing still.
    - The command box is sampled uniformly, with forward speed between -2 m/s and the cap, so a request with no forward part is almost never drawn. In the polish and sprint stages 60-65% of episodes are sprint or dash lanes with no sideways request and at most 0.25 rad/s of yaw.
    - The sideways and yaw tracking rewards pay 2.8-3.9 per second whenever vy = 0 is asked, which is nearly always, so the terms look solved.
    - Wheels on fixed axles cannot roll sideways, so sideways motion needs side steps. The first 0.1 m/s of sideways speed earns about 0.25 per second (0.05 of it from the linear term), and the steps that make it are charged for wheel lift, hip pose and action change. That the charges outweigh the pay is our reading; it was not measured.
  - **Cause B, stance is nearly free (defects 2, 3, 5, 6, 7, 8).** Nothing in the rewards prices where the wheels are.
    - The only stance terms are the leg-pose and hip charges. Together they are worth 7% of the reward at 0.5 m/s and under 1% at 5 m/s, because they fade to 10-30% above 3.4 m/s requests.
    - So the policies run with the track 0.10-0.20 m narrower than the default and the hips turned in. At 0.5, 1 and 3 m/s they roll with the wheels up to 0.24 m behind their default place and the nose up 5-16°.
    - On a speed step they throw the body forward by sweeping the legs back 0.24-0.30 m, which tilts the body 18-28°. That is the erratic start.
    - After a stop they stand in the narrow stance they arrived in, because grounded wheels cannot slide sideways back to the default.
  - **Defect 4, standing.** With 10 kg all three stand still. Unloaded, two of three creep forward at 0.10-0.16 m/s. No episode has been unloaded since 11 Nov (`empty_frac` 0.0 in all three runs' `env.yaml`).
  - **Defect 4, holding a speed.** At 3-5 m/s requests all three run 0.2-0.45 m/s slow. Around 3 m/s the wheels alone are near their torque limit (an estimate: about 2.2 N·m needed of 3.1 available per wheel) and the leg stroke has not started. Not fixed by today's changes.
  - **Defect 7, the default stance itself.** It is not the cause. It is the organizers' stance, the joints sit at 50-73% of their ranges, the centre of mass is 1-2 cm ahead of the wheelbase centre, and the fast gait's mean pose is within 0.15-0.2 rad of it. The policies leave it because leaving is free.
- **What it means:** the fixes belong in the training setup, not in the default pose. Changing the default joint positions would also invalidate every checkpoint, because actions and observations are measured from it.
- **Next step:** the `agile` training stage (omni command lane, wheel placement charge, hip speed charge, stronger sideways and yaw pay, a pay per side step, twice the orientation charge) and one unloaded episode in four. First test: `2026-11-22_agile_check` against `2026-11-22_agile_control_check`.

## Addendum, 2026-11-23: smallest gaps between wheels, legs and body
`clearance_min.py` reads the surface-to-surface gap between collision shapes every 5th physics step over 24 rollouts per checkpoint: forward at 1-8 m/s, a start to 6 m/s, a stop, sideways, turning on the spot, mixed requests, and the task's 250 N × 0.1 s side push at 2 and 4 m/s. Output: `clearance.csv`. All with 10 kg except one unloaded 8 m/s run.

Smallest gap over all 24 rollouts [m]. In the default stance the gaps are 0.341, 0.365, 0.227 and 0.042 for the first, second, third and fifth row.

| Gap | Donor model_75 | agile_control_check m149 | stride_v1 m150 | agile_stroke_turn_check m125 | m149 |
|---|---|---|---|---|---|
| Left wheel to right wheel | 0.046 | 0.096 | 0.068 | 0.165 | 0.156 |
| Front wheel to rear wheel, same side | 0.171 | 0.185 | 0.112 | 0.161 | 0.181 |
| Wheel to trunk | 0.060 | 0.070 | 0.060 | 0.067 | 0.080 |
| Wheel to another leg | 0.082 | 0.099 | 0.045 | 0.151 | 0.143 |
| Thigh or calf to trunk | 0.019 | 0.021 | 0.014 | 0.024 | 0.025 |

No rollout fell or had a self-contact, for any of the five checkpoints.

- **What happened:** the agile stage more than triples the smallest left-right wheel gap (0.046 to 0.16 m) and nearly doubles the gap between a wheel and another leg (0.082 to 0.15 m). The same-side wheel gap, the wheel-to-trunk gap and the thigh-to-trunk gap are unchanged.
- **What it means:** `wheel_placement` holds the track width, so it separates left from right. Nothing in the stage prices the distance from a wheel or a leg to the trunk, or between the two wheels of one side beyond the stroke allowance. The thigh runs 2-2.5 cm from the trunk in every checkpoint (4.2 cm in the default stance).
- **Measurement note:** `mj_geomDistance` returned a bogus 0 on about 3% of calls (rarely a negative), mostly for box pairs. Its positive readings change by millimetres per step. Only positive readings are kept; real touching is counted from the contact list.
- **Next step:** if wider margins to the trunk and between same-side wheels are wanted, they need their own charge.
