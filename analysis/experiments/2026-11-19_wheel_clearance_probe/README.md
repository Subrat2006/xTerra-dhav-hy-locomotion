<!-- Experiment record: non-training check of how close the same-side wheels get, and which bodies collide. -->
# Check: wheel_clearance_probe (non-training)

Created 2026-11-19.

## Goal
Which body pairs hit each other in the realistic self-collision falls, and how close do the same-side front and rear axles get in normal running? Sets the start distance of a clearance charge.

## How we judge it
A charge is safe to add if normal running keeps the colliding pair clearly outside its start distance, so it costs no speed.

## What was run
- `scripts/eval_realworld.py` now writes the two bodies of the first self-collision to a `collision_pair` column (no verdict changes). Rerun on sprint_dr_noheadroom_std075_check model_100 and model_149, days 101-115.
- `clearance_probe.py`: same-side axle distance every physics step, flat evaluator scene, 10 kg, no noise, 7 commands (3, 5, 8 m/s straight; 4 m/s with ±0.5 rad/s; 2 m/s with ±1 rad/s), on model_1998, sprint_dr_anneal_check model_100, sprint_dr_noheadroom_check model_125 and its std 0.75 twin model_125. Output: `clearance.txt`.

## Results
Colliding pairs, 28 self-collision falls (2 checkpoints x 105 rollouts):

| Pair | Falls |
|---|---|
| FR_wheel + RR_wheel | 12 (8 in the joystick course) |
| FL_wheel + RL_wheel | 4 |
| front calf + same-side rear wheel | 4 |
| FL_wheel + FR_wheel | 4 |
| FL_thigh + base | 3 |
| FR_calf + FR_hip | 1 |

Normal running: the smallest same-side axle distance is 0.30-0.32 m at 5-8 m/s and when turning at 4 m/s (0.297 m at worst), 0.36-0.47 m at 3 m/s; medians 0.45-0.57 m. Two in-plane wheels touch at 0.172 m. No rollout fell.

## Conclusions
- **What happened:** 20 of 28 self-collision falls are the same-side front and rear legs meeting (wheel on wheel, or front calf on rear wheel), three times as often on the right side. In normal flat running those axles stay 0.13 m or more from contact.
- **What it means:** the collisions are rare excursions under realistic conditions (weak motors, latency, turf, steering), not part of the gait. A clearance charge starting at 0.25 m stays at 0 in normal running, so it should cost no speed. The right-side excess is unexplained (the mirror augmentation is on). The front-wheel pair (4) and thigh-on-base (3) are not covered.
- **Next step:** `axle_clearance` reward (`mdp/rewards.py`, 0.25 m to 0.172 m, squared) added at weight 0 to the field and sprint stages; two twins switch it on at -10 (sprint_dr_clearance_check, sprint_dr_clearance_std075_check).
