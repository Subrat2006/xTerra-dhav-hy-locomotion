Run folder: `logs/him_rsl_rl/mjlab/highspeed/phase1/2026-11-17_18-10-09_stride_check_20261117_180959`. Analysed 2026-11-17 18:36.

### Scorecard (flat ground, fixed tests)

| model | payload | top_speed | top_speed_empty | cruise_err | cot | accel_s | brake_s | peak_accel | peak_brake | step_tilt_deg | yaw_err | lat_err | push_ok | terrain_ok | falls | vel_viol_pct | pos_viol_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_final | 10.00 | 1.32 | nan | 0.06 | 0.36 | 1.74 | 0.64 | 3.86 | 6.04 | 7.51 | 0.49 | 0.50 | 4/4 | 2/2 | 1.00 | 0.00 | 0.00 |
| model_50 | 10.00 | 5.61 | 6.49 | 0.36 | 0.33 | 2.26 | 0.92 | 4.13 | 3.37 | 31.80 | 0.49 | 0.50 | 2/4 | 2/2 | 2.00 | 0.57 | 6.63 |
| model_100 | 10.00 | 5.64 | 6.75 | 0.37 | 0.33 | 8.00 | 1.26 | 3.47 | 3.23 | 29.72 | 0.61 | 0.50 | 4/4 | 2/2 | 0.00 | 0.11 | 3.43 |
| model_149 | 10.00 | 5.87 | 6.78 | 0.35 | 0.33 | 8.00 | 0.92 | 3.92 | 3.11 | 27.97 | 0.58 | 0.50 | 4/4 | 2/2 | 0.00 | 0.48 | 3.54 |

Lower is better except top_speed, top_speed_empty (no payload, 8 m/s request) and push_ok/terrain_ok. peak_accel/peak_brake/step_tilt_deg measure the 0->3->0 m/s step.

### Field validation (10 kg load, CPU MuJoCo, seeds 7301 7302)

| model | 100 m dashes finished | short trials finished | outcomes |
|---|---|---|---|
| baseline_final | 0/24 | 6/6 | left_lane 12, self_collision 9, finished 6, tilt 2, trunk_contact 1 |
| model_50 | 8/24 | 0/6 | left_lane 13, finished 8, self_collision 5, trunk_contact 4 |
| model_100 | 5/24 | 3/6 | left_lane 19, finished 8, trunk_contact 2, self_collision 1 |
| model_149 | 6/24 | 3/6 | left_lane 18, finished 9, trunk_contact 3 |

Per 100 m dash (finish time, or failure and distance, per seed):

| trial@request | baseline_final | model_50 | model_100 | model_149 |
|---|---|---|---|---|
| grass_dash@3 | self_collision 15m / self_collision 13m | left_lane 25m / left_lane 21m | left_lane 21m / left_lane 22m | left_lane 58m / left_lane 54m |
| grass_dash@4 | left_lane 19m / left_lane 21m | 28.3s / 28.3s | 28.6s / left_lane 63m | 27.9s / left_lane 80m |
| grass_dash@5 | self_collision 2m / self_collision 2m | 22.5s / 22.4s | 22.4s / left_lane 98m | 22.7s / left_lane 89m |
| grass_dash_damp@3 | self_collision 7m / left_lane 17m | left_lane 28m / left_lane 27m | left_lane 34m / left_lane 31m | 36.9s / left_lane 98m |
| grass_dash_damp@4 | left_lane 21m / left_lane 22m | 28.6s / 29.0s | 29.2s / 29.3s | left_lane 91m / left_lane 53m |
| grass_dash_damp@5 | self_collision 2m / self_collision 2m | 22.6s / 22.6s | 22.6s / left_lane 54m | left_lane 82m / 23.1s |
| marble_dash@3 | left_lane 22m / left_lane 19m | self_collision 9m / self_collision 10m | left_lane 15m / left_lane 16m | left_lane 17m / left_lane 21m |
| marble_dash@4 | left_lane 24m / left_lane 27m | left_lane 58m / left_lane 56m | left_lane 51m / left_lane 55m | left_lane 73m / left_lane 69m |
| marble_dash@5 | self_collision 1m / self_collision 1m | left_lane 65m / left_lane 67m | left_lane 58m / left_lane 65m | 22.6s / 22.6s |
| marble_low_battery@3 | left_lane 18m / left_lane 17m | left_lane 28m / left_lane 29m | left_lane 20m / left_lane 23m | left_lane 29m / left_lane 32m |
| marble_low_battery@4 | left_lane 12m / trunk_contact 4m | trunk_contact 5m / trunk_contact 6m | left_lane 43m / left_lane 41m | trunk_contact 10m / trunk_contact 10m |
| marble_low_battery@5 | tilt 6m / tilt 6m | left_lane 92m / trunk_contact 7m | left_lane 37m / left_lane 35m | trunk_contact 13m / left_lane 22m |

### Training curves (mean of the 50 iterations up to each checkpoint)

| iteration | speed_cap | cap_survival | at_cap_rmse | terrain_level | reward | episode_steps | value_loss | falls | trunk_hits | self_contacts | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 4.2 | 0.2408 | 0.0701 | 0.8637 | 72.4084 | 722.6022 | 0.8721 | 0.0271 | 0.0036 | 0.1586 | 1.409 |
| 100 | 4.2 | 0.8566 | 0.2785 | 2.6147 | 87.467 | 898.535 | 0.979 | 0.0449 | 0.01 | 0.174 | 1.3705 |
| 149 | 4.2 | 0.8486 | 0.3066 | 4.2894 | 81.23 | 906.024 | 0.9626 | 0.034 | 0.0255 | 0.1361 | 1.4074 |
