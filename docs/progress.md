# xTerra 

## Step 1: High-speed training

We started by training the robot from scratch to run at high speeds on mixed terrain while carrying a physical weight. After about 5 hours of training, the resulting model (`final.pt`) tracked well and reached speeds up to 3.1 m/s. However, as we pushed the speed higher, the robot fell over more often, and it ignored commands to turn or move sideways.

**Results**
- **Training:** 5099 iterations in 3 segments (about 5.1 h). The speed cap rose from 0.5 to 3.2 m/s.
  - Once the cap passed 2.2 m/s, survival dropped from 0.93 to 0.82 and falls per iteration rose from 0.06 to 0.45.
- **Speed, flat ground (no payload, 44 tests, 0 falls):**
  - It tracks accurately up to 3 m/s (2.97 m/s measured).
  - Max vx is **3.10 m/s**, at a 3.44 m/s command.
  - Asking for more makes it slower: 3.08 m/s at a 4 m/s command and **2.49 m/s** at 5. It reverses accurately at −2 m/s (−2.01 measured).
- **CoT, flat ground:** it rises steadily with speed, so going fast costs a lot more energy.

  | speed | 0.5 m/s | 1 | 1.5 | 2 | 2.5 | 3 | 3.44 |
  |---|---|---|---|---|---|---|---|
  | CoT | 0.21 | 0.25 | 0.30 | 0.35 | 0.40 | 0.44 | 0.45 |

  Mean CoT over all 44 tests was 0.34, at an average power of 45 W.
- **Scorecard with 10 kg:**
  - Top speed 3.00 m/s; cruise error 0.06 m/s at 3 m/s; CoT 0.36.
  - Survived 4/4 pushes and 2/2 terrain tests.
  - Braking from 3 m/s settled in 0.64 s.
- **Turning and sideways:** yaw commands up to ±2 rad/s produced only 0.003–0.026 rad/s; sideways commands produced no movement.
- **Near its limit:** on a sudden 4.5 m/s request with 10 kg, it pitched 18° and its body sank from 0.44 m to 0.25 m.
- **For comparison, the organisers' example policy:**
  - It only reaches 1 m/s (0.98 measured).
  - CoT is 0.26 on flat ground and 0.35 on uneven ground.
  - It cannot climb stairs: 0.06 m/s at a 0.5 m/s command, CoT 8.3.

## Step 2: Stability fixes

Next, we tweaked the system to make the robot's movements smoother and more stable. We fixed how the speed limit updates and changed the rewards so the robot learns to change speed gradually. This worked well: it reduced jerky accelerations, lowered the work done by the joints by 13%, and reduced wheel slip.

These numbers come from the same `final.pt` weights on a 0→3→0 m/s test; only the command handling changed.

**Results**

| Metric | Before | After |
|---|---|---|
| Peak acceleration | 6.50 m/s² | **1.75 m/s²** |
| Maximum tilt | 6.0° | 4.9° |
| Total joint work | 2825 J | **2460 J** (−13%) |
| Wheel slip | 0.135 | **0.113** |
| Cruise speed | 2.969 m/s | 2.971 m/s (unchanged) |

All 28 unit tests and the smoke tests for every training stage passed.

## Step 3: The skating experiment

We tried teaching the robot to skate, with a special lane of commands and rewards for skating motions. Two runs were trained: 536 iterations (0.7 h) and 6000 iterations (6.1 h). The approach failed. The robot moved slower than before and never lifted its wheels. Published research also found that in-line wheels give almost no forward push from a skating stroke, so we dropped the idea.

**Results** (no payload, 4.5 m/s request, unless noted)

| Model | Top speed (m/s) | CoT | Cruise error at 3 m/s | Wheel lift |
|---|---|---|---|---|
| final.pt (for comparison) | **2.94** | 0.45 | **0.03** | 0% |
| skate, 500 iterations | 2.61 | 0.42 | 0.33 | 0% |
| stroke, 1000 iterations | 2.29 | 0.42 | 0.39 | 0% |
| stroke, 2000 iterations | 1.78 | 0.39 | 0.49 | 1% |
| stroke, 3000 iterations | 2.11 | 0.43 | 0.29 | 0% |
| stroke, 4000 iterations | 2.30 | 0.41 | 0.42 | 0% |
| stroke, 5000 iterations | 2.39 | 0.43 | 0.29 | 0% |
| stroke, 5999 iterations | 2.38 | 0.43 | 0.33 | 0% |

- **With 10 kg:**
  - The final stroke model cruised at only 2.62 m/s at a 3 m/s command.
  - On a 4.5 m/s request it collapsed to **0.76 m/s**.
- **The one improvement was turning:** yaw error 0.06, against 0.47 for `final.pt`.
- **The skating rewards stayed tiny:** the largest was 0.019 per episode, against about 0.65 for speed tracking. The robot never had a real incentive to learn the stroke.

## Step 4: Training improvements from research

We applied four techniques from open-source wheeled-legged robot projects:
- **Mirroring:** each training example is also used mirrored left-to-right, so both sides learn equally.
- **Dash lane:** 10% of episodes are straight dashes from standing.
- **Training batches:** longer rollouts per update (48 steps per environment).
- **Grip matching:** training wheel grip matches the evaluator (impratio 100).

**Results**
- We measured the wheels-only top speed first: about **3.1 m/s**, with the wheels at 36 of their 40 rad/s. We concluded at the time that wheels alone had only about 0.1–0.3 m/s left to give.
- A 30-iteration check with these settings ran cleanly at 6.2 GB of GPU memory and 5.9 s per iteration.
- These techniques have no separate result of their own; they are part of the field_v1 run below.

## Step 5: Field preparation

We then made the simulation closer to the real event:
- damp and dry football turf, plus marble for rain;
- battery voltage drop;
- an always-present 9–11 kg payload;
- ending an episode when the robot's wheels hit each other;
- a penalty for drifting off a straight line.

This produced our first field-trained model, `field_v1`. Training ran on a RunPod GPU at 4096 environments for 1300 of a planned 3000 iterations (3.9 h).

**Results before training: final.pt on the field tests**
- **On the older grass model:**
  - It reached 2.57–2.71 m/s on grass, at a CoT of 0.46–0.52, and left the lane at 29–39 m.
  - On marble it reached 2.88–2.93 m/s at a CoT of 0.27.
- **On the new turf model:**
  - CoT dropped to 0.34–0.36.
  - But the wheels hit each other at 7–15 m.
- **At 5–6 m/s requests:** its wheels hit each other within 3 m in all 12 runs. Peak speed was only 2.3–2.55 m/s.

**Results after training: field_v1**

| Model | Top speed, flat (m/s) | Peak in field (m/s) | Best average over a dash (m/s) | CoT, flat | CoT, field average | CoT, marble at 3 m/s | CoT, grass | 100 m finished | Best time |
|---|---|---|---|---|---|---|---|---|---|
| final.pt | 3.00 | 3.49 | 3.08 | 0.36 | 0.38 | 0.27 | 0.41 | 0 / 24 | — |
| 500 iterations | 3.32 | 3.67 | 3.33 | 0.34 | 0.29 | 0.23 | 0.33 | 6 / 24 | 30.0 s |
| 800 iterations | 3.57 | 3.86 | 3.54 | 0.35 | 0.30 | 0.23 | 0.33 | 5 / 24 | 28.3 s |
| 1000 iterations | 3.80 | 4.17 | 3.88 | 0.34 | 0.31 | 0.22 | 0.34 | **9 / 24** | 29.5 s |
| 1300 iterations | **3.96** | **4.22** | **3.96** | **0.33** | 0.31 | **0.22** | 0.34 | 8 / 24 | **25.3 s** |

- **Faster and more efficient at the same time:** top speed rose by about 1 m/s, from 3.00 to 3.96 m/s, while CoT fell.
  - The new models also beat 3.44 m/s, the speed the wheels give at their 40 rad/s rating.
  - The likely cause is a fast diagonal wheel-lift gait, with about 16 landings per second. This hasn't been checked in the viewer yet.
- **Average distance per dash:** 12.6 m for `final.pt`, 73–78 m for the new models.
- **Wheels hitting each other:** 9 dashes for `final.pt`, 0 for the new models.
- **Smoother changes of speed:** peak acceleration 3.95 → 2.41 m/s², peak braking 6.14 → 2.30 m/s², tilt 7.4° → 4.0°.
- **Fastest run:** marble at a 5 m/s request, 100 m in 25.3 s, an average of 3.95 m/s from standing.
- **Still failing or worse:**
  - **Drifting out of the ±4 m lane** ends 14 of 24 dashes.
  - **Braking is slower:** 0.64 s → 1.36 s.
  - **It cruises slow:** about 0.16 m/s under a 3 m/s command.
  - **Sideways commands are still ignored.**
  - **Low battery at 5 m/s:** the body hits the ground at 7 m.
  - **Wheel speed:** reaches about 45 rad/s, above the 40 rad/s rating.
- **During training:**
  - Survival 0.89.
  - Robots running off the terrain grid rose from 0.21 to 1.02 per iteration.
  - The drift penalty grew from −0.02 to −0.15 per episode.
  - The speed cap stayed at 3.2 m/s throughout.

## Summary: speed and energy for every model

| Model | Top speed (m/s) | CoT | Notes |
|---|---|---|---|
| Organisers' example | 0.98 (tested to 1 m/s only) | 0.26 flat | no stairs |
| final.pt | 3.10 flat no load; 3.00 with 10 kg | 0.34–0.36 | 0 / 24 dashes |
| Stroke, 5999 iterations | 2.38 (no load); 0.76 at 4.5 m/s with 10 kg | 0.43 | slower |
| field_v1, 1000 iterations | 3.80 (peak 4.17) | 0.34 | **9 / 24 dashes** |
| field_v1, 1300 iterations | **3.96 (peak 4.22)** | **0.33** | 8 / 24 dashes, best 25.3 s |
| Organisers' hidden baseline | 5.54 | unknown | the target |
