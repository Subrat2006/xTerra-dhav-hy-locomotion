# xTerra

## What we tried

| Step | What we did | Outcome |
|---|---|---|
| 1. High-speed task | Mixed terrain, an adaptive speed cap, a physical payload, rewards, a NaN guard; 5099 iterations from scratch (about 5.1 h over 3 segments) | `submission/final.pt`: tracks well up to 3 m/s, peaks at about 3.1 m/s, ignores lateral and yaw commands. As the cap rose 2.2 → 3.2 m/s, survival fell 0.93 → 0.82. |
| 2. Audit and stability fixes | Contact matched to the evaluator, cap demotion fixed, settled-RMSE promotion, a jerk-limited reference for rewards (the actor still sees the raw command) | Peak acceleration on a step down from 6.50 to 1.75 m/s², joint work −13%, slip 0.135 → 0.113 |
| 3. Skating | Skate lane and rewards; `hs_skate` (536 iterations) and `hs_stroke` (6000 iterations, 6.1 h) | **Slower than final.pt:** 1.8–2.6 vs 2.94 m/s; 0.76 m/s on a 4.5 m/s step with 10 kg. Never lifted a wheel. Removed: in-line wheels give almost no push traction. |
| 4. Research tricks | impratio 100, 48-step rollouts, dash lane, mirror symmetry | Applied |
| 5. Field stage | Mostly football turf, damp grip, battery sag, a 9–11 kg payload, an end to self-contact, a drift penalty | First real run: `field_v1` |
| 6. Sprint stage | Joystick-like 3.5–5.5 m/s requests, leg sweep and lift rewards | Built, not trained yet |

## Key results:
10 kg, CPU MuJoCo, 24 field dashes over 2 seeds.

| | final.pt | model_1000 | model_1300 |
|---|---|---|---|
| Top speed (flat) | 3.00 m/s | 3.80 m/s | **3.96 m/s** |
| 100 m dashes finished | 0 / 24 | **9 / 24** | 8 / 24 |
| Average distance | 12.6 m | **78.3 m** | 73.0 m |
| Best 100 m time | — | 29.5 s | **25.3 s** |
| Self-collision failures | 9 | 0 | 0 |
| Peak accel / brake on a step | 3.95 / 6.14 m/s² | 2.64 / 2.47 | 2.41 / 2.30 |
| Pushes survived | 4/4 | 4/4 | 4/4 |
| CoT, marble at 3 m/s | 0.27 | — | **0.22** |

## Other results
- **The organisers' example policy:** tracks only up to about 1 m/s and doesn't climb stairs.
- **final.pt on turf:**
  - At 3–4 m/s it leaves the lane or hits its own wheels by 13–22 m.
  - At 5–6 m/s it hits its own wheels within 3 m, in all 12 runs.
  - With the old grass model it was slower (2.6–2.7 m/s) and cost more (CoT about 0.5).
- **final.pt's energy cost:** CoT doubles from 1 to 3 m/s (0.25 → 0.44).
- **final.pt on a 4.5 m/s step with 10 kg:** it pitches 18° and its trunk sinks to 0.25 m, so it is near its limit.
- **field_v1 training signals:**
  - Robots running off the terrain grid: 0.21 → 1.02 per iteration.
  - Drift penalty: −0.02 → −0.15 per episode.
  - The lifting gait appeared even though wheel air time is penalised.
- **The RunPod speed test crashed at start-up** with an EGL rendering error. The sprint stage has only ever run 2–16 iterations.
- **Checks passed:** 28 unit tests, smoke tests for all 5 stages, and the terrain audit (spawn heights within 0.01 mm on field tiles).

## What it means
- **The wheel speed limit is not a hard wall.** The policy goes past the 3.44 m/s rim speed, apparently by using fast diagonal wheel lifts. This is inferred from gait statistics and hasn't been watched in the viewer yet.
- **Leaving the lane is now the main failure** (14 of 24 dashes).
- **Things that got worse or are still open:**
  - Braking is slower (0.64 → 1.36 s).
  - It cruises 0.16 m/s under the requested speed.
  - Lateral commands are still ignored.
  - On a low battery at 5 m/s, the trunk hits the ground.
  - The wheels run near 45 rad/s. Nobody has checked this against the organisers' limits.
- The run stopped at iteration 1300 of 3000. The speed cap stayed at 3.2 m/s throughout.

## Next steps
1. Watch model_1000 and model_1300 in the viewer to confirm the gait.
2. Validate with more seeds.
3. Reduce drift: a stronger drift penalty or a heading term.
4. Resume field_v1 to 3000 iterations.
5. Train the sprint stage, warm-started from the best field checkpoint.
6. Check the 40 vs 45 rad/s wheel speed against the organisers' consumer.
7. Fix lateral tracking.
8. Update `submission/` and `MODEL_CARD.md` only after steps 1, 2 and 6.
