<!-- Experiment record: hardware-plausibility check of final.pt and the field_v1 / capcheck policies (non-training). -->
# Experiment: hardware_plausibility

Created 2026-11-10. Non-training check. Script: `check_hardware.py`; results: `hardware.csv`.

## Goal
Would our policies' gaits be plausible on the real DHAV-1W, not just score well in sim?

## What we are testing and why
- The organizers stated (2026-11-10 Q&A):
  - The final evaluation uses their own actuator characterisation (`dhav1w_constants.py`), not our deploy.yaml.
  - Policies are expected to be robust to that.
  - The real robot is what counts (60% of the score is the hardware dash).
  - On manual inspection, they would fail a team's sim policy even though it scored well.
- field_v1 got its speed above the wheel limit with a leg-assisted gait. Before training further on top of it, we measure what that gait asks of the hardware.

## How we judge it
Rollouts on flat ground in the evaluator model (0.5 ms RK4), 10 kg at z = 0.14, commands of 3.0 and 4.5 m/s held for 10 s, measured over the last 5 s. Red flags for hardware:
- leg joints near motor no-load speed (`leg_speed_max` ≥ 0.85), where real motors have almost no torque left
- frequent wheel landings (impacts on the wheel modules)
- large target changes per 20 ms tick (`action_rate`) or a high share of action power above 5 Hz (`action_hf_share`, jitter)
- torque saturation, and impact peaks in body weights (`impact_peak_bw`)

## Results
| policy | cmd | vx | lift % | diag % | landings/s | leg speed max (×no-load) | leg torque sat % | action rate (rad/tick) | action >5 Hz share | impact peak (×BW) |
|---|---|---|---|---|---|---|---|---|---|---|
| final.pt | 3.0 | 2.95 | 0 | 0 | 0 | 0.05 | 0 | 0.004 | 0.16 | 1.56 |
| final.pt | 4.5 | 3.06 | 49 | 0 | 4.0 | 0.57 | 2.2 | 0.074 | 0.01 | 1.28 |
| field_v1 m1000 | 3.0 | 2.86 | 0 | 0 | 0 | 0.03 | 0 | 0.003 | 0.45 | 0.47 |
| field_v1 m1000 | 4.5 | 3.61 | 41 | 35 | 8.9 | **0.90** | 0 | **0.299** | 0.08 | 1.37 |
| field_v1 m1300 | 3.0 | 2.84 | 0 | 0 | 0 | 0.02 | 0 | 0.003 | 0.56 | 0.47 |
| field_v1 m1300 | 4.5 | 3.78 | 56 | 47 | **13.9** | **0.82** | 0 | **0.355** | 0.06 | 1.25 |
| capcheck m149 | 3.0 | 2.93 | 0 | 0 | 0 | 0.02 | 0 | 0.003 | 0.40 | 0.50 |
| capcheck m149 | 4.5 | 3.10 | 0 | 0 | 0 | 0.02 | 0 | 0.002 | 0.16 | 0.60 |

No policy fell.

## Conclusions
### What happened
- **At 3 m/s every policy just rolls:** no lifts, legs nearly still, no saturation.
  - The field policies add a tiny high-frequency dither (more than half of the leg action power is above 5 Hz), but at very small amplitude (0.003 rad per tick).
- **The field_v1 speed above the wheel limit is a fast diagonal hop-trot:**
  - Leg targets change by 0.30-0.36 rad every 20 ms, about 100× more than when cruising.
  - Leg joints reach 82-90% of motor no-load speed.
  - Wheels land 9-14 times per second.
  - Impacts stay moderate (1.25-1.37 body weights) and no torque saturates.
- **final.pt at 4.5 m/s holds one wheel up** (49% lift, 0% diagonal, 4 landings/s). It's not a gait, and it gains nothing (3.06 m/s).
- **capcheck m149 lost the hop entirely:** it trained at a 2.6-2.7 cap, and at 4.5 m/s it just rolls at 3.10.

### What it means
- **On hardware, the field_v1 gait is a sim-to-real risk.**
  - It depends on leg motors running close to no-load speed, where the real torque-speed curve leaves almost no torque.
  - It needs a precise 3-4 Hz per-wheel stride with large, fast target swings, which real latency, battery sag and the official characterisation will disturb.
  - Its speed gain (3.06 → 3.78 m/s at a 4.5 request) is real in sim. Whether it transfers is **unverified**. This is the kind of behaviour an organizer could reject on manual inspection.
- The cruise dither at 3 m/s is small, but it is the kind of thing that shows up as motor buzz on a real robot.
- Our deploy contract is clean against the organizers' rules: gains, effort limits, action setup, default pose, 50 Hz and observations all equal the original. Only the informational `twist_command` range differs.

### Next step
- Judge every future checkpoint with this check as well as the scorecard and field validation.
- Add actuator domain randomisation (motor strength / torque-speed, Kp/Kd within the organizers' range with wheel kd ≤ 1.5, latency) so the policy is robust to the official characterisation.
- Decide how much hop-trot speed is acceptable before chasing a higher cap.
